/* ref_gdp.cpp -- the gated DeltaProduct: NemoChonk's linear-attention recurrence, `n` Householder
 * steps a token (the release has n = 3), in its recurrent form (gdp_update: decode, verify and a
 * sequential prefill) and its chunked form (gdp_chunk: prefill).
 *
 * ============================== The algorithm ==============================
 *
 * Per token t, per head, with the state S shaped [head_v, head_k] (Mistral's vLLM fork,
 * ML5/gdp.py:122-147; NemoChonk spec gdp.md §4 and the sequential reference in §6):
 *
 *     g    = -exp(A_log) . softplus(a + dt_bias)          (softplus: identity above 20)
 *     S   *= e^g                                          ONCE, before the first step
 *     for j = 0 .. n-1, in order:
 *         k^   = k_j . rsqrt(|k_j|^2 + l2_eps)            beta_j = sigmoid(b_j)
 *         S   += beta_j . (v_j - S k^) k^T                 step j reads step j-1's S
 *     o    = S . (q . rsqrt(|q|^2 + l2_eps) . scale)      ONCE, after the last step
 *
 * Only the first Householder step carries the decay; the others have log-decay 0 (gdp.md §4:
 * ML5/gdp.py:132-140). The query is read once a token, after all n steps. There is no output
 * gate or norm here: NemoChonk's o_norm (gate before the norm, groups of head_v) is three
 * conventional ops behind this one (arch/mistrallarge5/rad_block_gdp.h).
 *
 * The chunked form expands each token into n consecutive steps of a plain gated delta rule --
 * step s = n t + j has key k^_{t,j}, value v_{t,j}, beta_{t,j}, log-decay g_t on j = 0 and 0
 * otherwise, and a query only on j = n-1 -- and runs the WY form of FLA's chunk_gated_delta_rule
 * over `chunk` steps (gdp.md §7). Chunks are counted in steps from the sequence's first step, so a
 * chunk edge can fall inside a token; that is exact. Within a chunk entering with state H0:
 *
 *     G_i  = sum of g over the chunk's steps up to and including i
 *     u_i  = beta_i (v_i - e^{G_i} H0 k^_i) - sum_{j<i} beta_i (k^_i . k^_j) e^{G_i - G_j} u_j
 *     o_i  = e^{G_i} H0 q_i + sum_{j<=i} (q_i . k^_j) e^{G_i - G_j} u_j
 *     H    = e^{G_last} H0 + sum_i e^{G_last - G_i} u_i k^_i^T
 *
 * The second line is (I + A) U = beta (V - e^G K H0^T) solved by forward substitution, which is
 * FLA's T = (I + A)^-1 applied to the right-hand side without forming T. Everything here is fp32
 * (G accumulates in double, so a strongly decaying head's span of thousands of nats loses nothing
 * to cancellation), where FLA rounds k^, T and the chunk states to the input dtype (gdp.md §7);
 * the reference loop is fp32 throughout and this follows it.
 *
 * Invariant, as in ref_gdn.cpp: every decay factor formed is e^{x} with x <= 0. A strongly decaying
 * head (layer 0's head 5 has A_log 7.84 and dt_bias 3.5: g = -8900 a token) underflows to 0, which
 * is the sequential loop's answer too.
 *
 * ============================== The layouts ==============================
 *
 *     q   [T, heads, head_k]              o   [T, heads, head_v]
 *     k   [T, heads, n, head_k]           v   [T, heads, n, head_v]
 *     a   [T, heads]                      b   [T, heads, n]
 *     A_log, dt_bias  [heads]             state [n_slots, heads, head_v, head_k] f32
 *     state_idx [N, width] i32            cu  [N+1] i32 (absolute row offsets)
 *
 * Head-major within a row (gdp.md §2: row r of wk is head r / (n head_k), step (r / head_k) % n),
 * so every token operand may be a rank-2 view [T, width] of a wider row -- the convolution's
 * [q|k|v] output, or a fused [decay|beta] projection -- with its own row stride. Inside a row the
 * elements must be dense at the last stride.
 *
 * The state contract is kda_update's and ssd_update's, by `state_form`. per_candidate (the
 * default): `prefill` reads and writes column 0 of state_idx, committing only the sequence's final
 * state; gdp_update's `verify` reads column num_accepted - 1 and writes every candidate token's
 * state to its own column. anchor (abi/rad_gdp_anchor.h): column 0 is the one committed state and
 * column width / 2 a scratch slot of replay records; `verify` replays the first num_accepted
 * records of the last window onto the anchor, publishes it at column 0, then runs its rows from
 * there, writing each row's record and the count instead of a state; a prefill (either op)
 * commits column 0 and clears the count. A negative read slot gives zero output and writes
 * nothing; `has_init` 0 starts from zero.
 */
#include "ref_common.h"
#include "ref_ops.h"
#include "rad_pexp.h"
#include "rad_gdp_anchor.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ref;

namespace {

enum { GDP_MAX_DIM = 128, GDP_MAX_N = 4 };

/* A token operand read as [T, width]: row stride off dim 0, elements dense at the last stride. */
struct Rows {
    const RadTensor* t = nullptr;
    int64_t rs = 0, es = 1;
    int64_t at(int64_t row, int64_t col) const { return row * rs + col * es; }
};

bool rows_of_width(const RadTensor& t, int64_t T, int64_t width, Rows* out) {
    if (!t.data || t.rank < 1 || t.shape[0] != T) return false;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t.rank; ++i) inner *= t.shape[i];
    if (t.rank == 1) inner = 1;
    if (inner != width) return false;
    const int64_t es = laststride(&t);
    int64_t span = es;
    for (int i = (int)t.rank - 1; i >= 1; --i) {
        if (t.shape[i] != 1 && t.stride[i] != span) return false;
        span *= t.shape[i];
    }
    *out = Rows{ &t, t.rank >= 2 ? t.stride[0] : width * es, es };
    return true;
}

/* What both ops read, checked once. */
struct Gdp {
    int64_t H = 0, K = 0, V = 0, n = 0, T = 0, N = 0, width = 0, slots = 0;
    bool anchor = false;
    /* The anchor form's record layout (abi/rad_gdp_anchor.h). */
    int64_t groups = 0, gstr = 0, fstr = 0, tmax = 0;
    float scale = 1, eps = 1e-6f, lower = -INFINITY;
    Rows q, k, v, a, b, o;
    const RadTensor *alog = nullptr, *dtb = nullptr, *state = nullptr, *idx = nullptr,
                    *cu = nullptr, *accepted = nullptr, *init = nullptr;

    int64_t begin(int64_t s) const { return ld_int(cu->dtype, cu->data, s * cu->stride[0]); }
    int64_t end(int64_t s) const { return ld_int(cu->dtype, cu->data, (s + 1) * cu->stride[0]); }
    int64_t slot(int64_t s, int64_t col) const {
        return ld_int(idx->dtype, idx->data, s * idx->stride[0] + col * idx->stride[1]);
    }
    int64_t na(int64_t s) const {
        return accepted ? ld_int(accepted->dtype, accepted->data, offlin(accepted, s)) : 1;
    }
    bool warm(int64_t s) const {
        return !init || ld_int(init->dtype, init->data, offlin(init, s)) != 0;
    }
    int64_t soff(int64_t slot, int64_t h, int64_t e, int64_t d) const {
        return slot * state->stride[0] + h * state->stride[1] + e * state->stride[2] +
               d * state->stride[3];
    }
    /* The token's log decay (fp32, as ML5/gdp.py:672-681 computes it) and its betas. */
    float decay(int64_t t, int64_t h) const {
        const float x = ldt(a.t, a.at(t, h)) + ldt(dtb, h * laststride(dtb));
        return std::max(-ref_exp(ldt(alog, h * laststride(alog))) * act_softplus(x, 20.0f), lower);
    }
    float beta(int64_t t, int64_t h, int64_t j) const {
        return act_sigmoid(ldt(b.t, b.at(t, h * n + j)));
    }
    /* q^ . scale and k^_j, normalised in fp32 with eps inside the root (gdp.md §4). */
    void load_q(int64_t t, int64_t h, float* dst) const {
        float ss = 0;
        for (int64_t d = 0; d < K; ++d) {
            dst[d] = ldt(q.t, q.at(t, h * K + d));
            ss += dst[d] * dst[d];
        }
        const float r = scale / std::sqrt(ss + eps);
        for (int64_t d = 0; d < K; ++d) dst[d] *= r;
    }
    void load_k(int64_t t, int64_t h, int64_t j, float* dst) const {
        float ss = 0;
        for (int64_t d = 0; d < K; ++d) {
            dst[d] = ldt(k.t, k.at(t, (h * n + j) * K + d));
            ss += dst[d] * dst[d];
        }
        const float r = 1.0f / std::sqrt(ss + eps);
        for (int64_t d = 0; d < K; ++d) dst[d] *= r;
    }
    void load_v(int64_t t, int64_t h, int64_t j, float* dst) const {
        for (int64_t e = 0; e < V; ++e) dst[e] = ldt(v.t, v.at(t, (h * n + j) * V + e));
    }
    /* Under `anchor`: the scratch slot (column width / 2) and element i of head h's block in it. */
    int64_t scratch(int64_t s) const { return slot(s, width / 2); }
    int64_t fat(int64_t scr, int64_t h, int64_t i) const { return soff(scr, h, i / K, i % K); }
};

/* Operands: q k v a b A_log dt_bias state state_idx cu [num_accepted] [has_init] o. The chunked
 * op has no num_accepted, so its has_init and o sit one earlier: `acc_at` < 0 says so. */
int gdp_parse(const RadArgs* a, int acc_at, bool verify, Gdp* g) {
    const int n_opd = acc_at < 0 ? 12 : 13;
    if (!a || a->n_t < n_opd) return RAD_E_INVAL;
    for (int i = 0; i < 10; ++i)
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    const int init_at = acc_at < 0 ? 10 : 11, out_at = n_opd - 1;
    if (!a->t[out_at].data) return RAD_E_INVAL;
    g->H = p_int(a, "heads", 0);
    g->K = p_int(a, "head_k", 0);
    g->V = p_int(a, "head_v", 0);
    g->n = p_int(a, "householder", 0);
    g->scale = p_f32(a, "scale", 1.0f);
    g->eps = p_f32(a, "l2_eps", 1e-6f);
    g->lower = p_f32(a, "lower_bound", -INFINITY);
    if (g->H < 1 || g->K < 1 || g->K > GDP_MAX_DIM || g->V < 1 || g->V > GDP_MAX_DIM ||
        g->n < 1 || g->n > GDP_MAX_N || !std::isfinite(g->scale) || !std::isfinite(g->eps) ||
        g->eps <= 0 || std::isnan(g->lower) || g->lower > 0.0f)
        return RAD_E_SHAPE;
    const RadTensor& cu = a->t[9];
    if (cu.rank != 1 || cu.dtype != RAD_I32 || cu.shape[0] < 2) return RAD_E_SHAPE;
    g->T = a->t[0].rank >= 1 ? a->t[0].shape[0] : 0;
    g->N = cu.shape[0] - 1;
    if (g->T < 1) return RAD_E_SHAPE;
    const int64_t H = g->H, K = g->K, V = g->V, n = g->n, T = g->T;
    if (!rows_of_width(a->t[0], T, H * K, &g->q) || !rows_of_width(a->t[1], T, H * n * K, &g->k) ||
        !rows_of_width(a->t[2], T, H * n * V, &g->v) || !rows_of_width(a->t[3], T, H, &g->a) ||
        !rows_of_width(a->t[4], T, H * n, &g->b) ||
        !rows_of_width(a->t[out_at], T, H * V, &g->o))
        return RAD_E_SHAPE;
    g->alog = &a->t[5];
    g->dtb = &a->t[6];
    g->state = &a->t[7];
    g->idx = &a->t[8];
    g->cu = &cu;
    g->accepted = acc_at < 0 ? nullptr : rad_arg_in(a, acc_at);
    g->init = rad_arg_in(a, init_at);
    const RadTensor &st = *g->state, &idx = *g->idx;
    if (numel(g->alog) != H || numel(g->dtb) != H) return RAD_E_SHAPE;
    /* The release's state is f32 (ML5/gdp.py:890-902); a narrower cache is not offered. */
    if (st.rank != 4 || st.shape[1] != H || st.shape[2] != V || st.shape[3] != K)
        return RAD_E_SHAPE;
    if (st.dtype != RAD_F32) return RAD_E_UNSUPPORTED;
    if (idx.dtype != RAD_I32 || idx.rank != 2 || idx.shape[0] < g->N || idx.shape[1] < 1 ||
        (g->accepted && (g->accepted->dtype != RAD_I32 || numel(g->accepted) < g->N)) ||
        (g->init && (g->init->dtype != RAD_I32 || numel(g->init) < g->N)))
        return RAD_E_SHAPE;
    g->width = idx.shape[1];
    g->slots = st.shape[0];
    const char* form = p_str(a, "state_form", "per_candidate");
    g->anchor = !std::strcmp(form, "anchor");
    if (!g->anchor && std::strcmp(form, "per_candidate")) return RAD_E_INVAL;
    if (g->anchor) {
        g->groups = rad_gdp_anchor_groups(V);
        g->gstr = rad_gdp_anchor_gstr(K, n);
        g->fstr = rad_gdp_anchor_fstr(K, V, n);
        g->tmax = rad_gdp_anchor_tmax(K, V, n);
        if (g->tmax < 1 || g->width < 2) return RAD_E_SHAPE;
    }
    /* Every address before any write, so a malformed batch leaves no half-committed state. */
    const int64_t most = g->anchor ? g->tmax : g->width;
    for (int64_t s = 0; s < g->N; ++s) {
        const int64_t b0 = g->begin(s), e0 = g->end(s), na = g->na(s);
        if (b0 < 0 || e0 < b0 || e0 > T || na < 1 || na > most || (verify && e0 - b0 > most))
            return RAD_E_SHAPE;
        for (int64_t j = 0; j < g->width; ++j)
            if (g->slot(s, j) >= g->slots) return RAD_E_SHAPE;
        if (!g->anchor) continue;
        const int64_t read = g->slot(s, 0), scr = g->scratch(s);
        if (read >= 0 && (scr < 0 || scr == read)) return RAD_E_SHAPE;
        /* A verify replays the last window's accepted prefix: each group's count must be a whole
         * number of records the block holds, and cover num_accepted when it is not zero. */
        if (verify && read >= 0 && g->warm(s))
            for (int64_t h = 0; h < H; ++h)
                for (int64_t gi = 0; gi < g->groups; ++gi) {
                    const float c = ldt(g->state, g->fat(scr, h, gi));
                    if (!std::isfinite(c) || c < 0 || c > (float)g->tmax || c != std::floor(c) ||
                        (c > 0 && na > c))
                        return RAD_E_SHAPE;
                }
    }
    return RAD_OK;
}

/* Under `anchor`, head h's record count in the scratch slot, every group's copy. */
void set_count(const Gdp& g, int64_t scr, int64_t h, float c) {
    if (scr < 0) return;
    for (int64_t gi = 0; gi < g.groups; ++gi) stt(g.state, g.fat(scr, h, gi), c);
}

void zero_rows(const Gdp& g, int64_t h, int64_t b0, int64_t e0) {
    for (int64_t t = b0; t < e0; ++t)
        for (int64_t e = 0; e < g.V; ++e) stt(g.o.t, g.o.at(t, h * g.V + e), 0.0f);
}

}  // namespace

int ref_gdp_update(const RadArgs* a, RadStream) {
    const char* mode = p_str(a, "mode", "");
    const bool verify = !std::strcmp(mode, "verify");
    if (!verify && std::strcmp(mode, "prefill")) return RAD_E_INVAL;
    Gdp g;
    const int rc = gdp_parse(a, 10, verify, &g);
    if (rc != RAD_OK) return rc;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
#pragma omp parallel for schedule(static)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t read = g.slot(s, verify && !g.anchor ? g.na(s) - 1 : 0);
        if (read < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        float* S = ws_get((size_t)(V * K + 2 * K + V));
        float *qn = S + V * K, *kn = qn + K, *vv = kn + K;
        const bool warm = g.warm(s);
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d)
                S[e * K + d] = warm ? ldt(g.state, g.soff(read, h, e, d)) : 0.0f;
        /* One Householder step over the rows [e_lo, e_hi): S += beta (v - S k^) k^T. Shared by
         * the token loop and the anchor replay, so a replayed token is the step that ran it. */
        auto delta = [&](const float* key, float bt, const float* val, int64_t e_lo, int64_t e_hi) {
            for (int64_t e = e_lo; e < e_hi; ++e) {
                float* row = S + e * K;
                float pred = 0;
                for (int64_t d = 0; d < K; ++d) pred += row[d] * key[d];
                const float u = bt * (val[e] - pred);
                for (int64_t d = 0; d < K; ++d) row[d] += u * key[d];
            }
        };
        const int64_t scr = g.anchor ? g.scratch(s) : -1;
        if (g.anchor && verify) {
            /* The last window's accepted prefix onto the committed state, each 32-row group from
             * its own copy of the record (abi/rad_gdp_anchor.h), then published at column 0. */
            const int64_t replay = warm ? (int64_t)ldt(g.state, g.fat(scr, h, 0)) : 0;
            for (int64_t r = 0; r < (replay ? g.na(s) : 0); ++r) {
                const int64_t f = RAD_GDP_ANCHOR_REC0 + r * g.fstr;
                for (int64_t gi = 0; gi < g.groups; ++gi) {
                    const int64_t gb = f + gi * g.gstr, e_lo = 32 * gi;
                    const int64_t e_hi = std::min<int64_t>(V, e_lo + 32);
                    const float alpha = ldt(g.state, g.fat(scr, h, gb));
                    for (int64_t i = e_lo * K; i < e_hi * K; ++i) S[i] *= alpha;
                    for (int64_t j = 0; j < n; ++j) {
                        for (int64_t d = 0; d < K; ++d)
                            kn[d] = ldt(g.state, g.fat(scr, h, gb + RAD_GDP_ANCHOR_HDR + j * K + d));
                        for (int64_t e = e_lo; e < e_hi; ++e)
                            vv[e] = ldt(g.state, g.fat(scr, h, f + g.groups * g.gstr + j * V + e));
                        delta(kn, ldt(g.state, g.fat(scr, h, gb + 1 + j)), vv, e_lo, e_hi);
                    }
                }
            }
            for (int64_t e = 0; e < V; ++e)
                for (int64_t d = 0; d < K; ++d) stt(g.state, g.soff(read, h, e, d), S[e * K + d]);
        }
        for (int64_t t = b0; t < e0; ++t) {
            const float alpha = ref_exp(g.decay(t, h));
            for (int64_t i = 0; i < V * K; ++i) S[i] *= alpha;
            const int64_t f = RAD_GDP_ANCHOR_REC0 + (t - b0) * g.fstr;
            const bool record = g.anchor && verify;
            if (record)
                for (int64_t gi = 0; gi < g.groups; ++gi)
                    stt(g.state, g.fat(scr, h, f + gi * g.gstr), alpha);
            for (int64_t j = 0; j < n; ++j) {
                g.load_k(t, h, j, kn);
                g.load_v(t, h, j, vv);
                const float bt = g.beta(t, h, j);
                if (record) {
                    for (int64_t gi = 0; gi < g.groups; ++gi) {
                        const int64_t gb = f + gi * g.gstr;
                        stt(g.state, g.fat(scr, h, gb + 1 + j), bt);
                        for (int64_t d = 0; d < K; ++d)
                            stt(g.state, g.fat(scr, h, gb + RAD_GDP_ANCHOR_HDR + j * K + d), kn[d]);
                    }
                    for (int64_t e = 0; e < V; ++e)
                        stt(g.state, g.fat(scr, h, f + g.groups * g.gstr + j * V + e), vv[e]);
                }
                delta(kn, bt, vv, 0, V);
            }
            g.load_q(t, h, qn);
            for (int64_t e = 0; e < V; ++e) {
                const float* row = S + e * K;
                float acc = 0;
                for (int64_t d = 0; d < K; ++d) acc += row[d] * qn[d];
                stt(g.o.t, g.o.at(t, h * V + e), acc);
            }
            if ((verify && !g.anchor) || (!verify && t + 1 == e0)) {
                const int64_t write = g.slot(s, verify ? t - b0 : 0);
                if (write >= 0)
                    for (int64_t e = 0; e < V; ++e)
                        for (int64_t d = 0; d < K; ++d)
                            stt(g.state, g.soff(write, h, e, d), S[e * K + d]);
            }
        }
        if (g.anchor) set_count(g, scr, h, verify ? (float)(e0 - b0) : 0.0f);
    }
    return RAD_OK;
}

int ref_gdp_chunk(const RadArgs* a, RadStream) {
    Gdp g;
    const int rc = gdp_parse(a, -1, false, &g);
    if (rc != RAD_OK) return rc;
    const int64_t L = p_int(a, "chunk", 64);
    if (L < 1 || L > 1024) return RAD_E_SHAPE;
    const int64_t H = g.H, K = g.K, V = g.V, n = g.n;
#pragma omp parallel for schedule(static)
    for (int64_t sh = 0; sh < g.N * H; ++sh) {
        const int64_t s = sh / H, h = sh % H;
        const int64_t b0 = g.begin(s), e0 = g.end(s);
        if (b0 == e0) continue;
        const int64_t slot = g.slot(s, 0);
        if (slot < 0) {
            zero_rows(g, h, b0, e0);
            continue;
        }
        /* One request, carved: the state, the chunk's keys, values (then u), queries (rows only
         * on a token's last step), betas, a query flag and the decay cumsum in double. */
        const size_t want = (size_t)(V * K + L * K + L * V + L * K + L + V) + 2 * (size_t)L + 4;
        float* S = ws_get(want);
        float *Kc = S + V * K, *U = Kc + L * K, *Qc = U + L * V, *B = Qc + L * K, *tmp = B + L;
        double* G = reinterpret_cast<double*>(((uintptr_t)(tmp + V) + 7) & ~(uintptr_t)7);
        const bool warm = g.warm(s);
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d)
                S[e * K + d] = warm ? ldt(g.state, g.soff(slot, h, e, d)) : 0.0f;
        const int64_t steps = (e0 - b0) * n;
        for (int64_t c0 = 0; c0 < steps; c0 += L) {
            const int64_t Lc = steps - c0 < L ? steps - c0 : L;
            double acc = 0;
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n, j = st % n;
                if (j == 0) acc += (double)g.decay(t, h);
                G[i] = acc;
                g.load_k(t, h, j, Kc + i * K);
                B[i] = g.beta(t, h, j);
                if (j == n - 1) g.load_q(t, h, Qc + i * K);
                /* The right-hand side beta (v - e^G H0 k^). */
                float* u = U + i * V;
                g.load_v(t, h, j, u);
                const float eg = (float)std::exp(G[i]);
                for (int64_t e = 0; e < V; ++e) {
                    float hk = 0;
                    for (int64_t d = 0; d < K; ++d) hk += S[e * K + d] * Kc[i * K + d];
                    u[e] = B[i] * (u[e] - eg * hk);
                }
                /* Forward substitution against the earlier steps of this chunk. */
                for (int64_t jj = 0; jj < i; ++jj) {
                    float kk = 0;
                    for (int64_t d = 0; d < K; ++d) kk += Kc[i * K + d] * Kc[jj * K + d];
                    const float aij = B[i] * kk * (float)std::exp(G[i] - G[jj]);
                    if (aij == 0.0f) continue;
                    for (int64_t e = 0; e < V; ++e) u[e] -= aij * U[jj * V + e];
                }
            }
            /* Outputs at each token's last step, from the entering state and this chunk's u. */
            for (int64_t i = 0; i < Lc; ++i) {
                const int64_t st = c0 + i, t = b0 + st / n;
                if (st % n != n - 1) continue;
                const float* qi = Qc + i * K;
                const float eg = (float)std::exp(G[i]);
                for (int64_t e = 0; e < V; ++e) {
                    float hq = 0;
                    for (int64_t d = 0; d < K; ++d) hq += S[e * K + d] * qi[d];
                    tmp[e] = eg * hq;
                }
                for (int64_t jj = 0; jj <= i; ++jj) {
                    float qk = 0;
                    for (int64_t d = 0; d < K; ++d) qk += qi[d] * Kc[jj * K + d];
                    const float w = qk * (float)std::exp(G[i] - G[jj]);
                    for (int64_t e = 0; e < V; ++e) tmp[e] += w * U[jj * V + e];
                }
                for (int64_t e = 0; e < V; ++e) stt(g.o.t, g.o.at(t, h * V + e), tmp[e]);
            }
            /* The state the next chunk enters with. */
            const double gl = G[Lc - 1];
            const float el = (float)std::exp(gl);
            for (int64_t i = 0; i < V * K; ++i) S[i] *= el;
            for (int64_t i = 0; i < Lc; ++i) {
                const float w = (float)std::exp(gl - G[i]);
                if (w == 0.0f) continue;
                for (int64_t e = 0; e < V; ++e) {
                    const float ue = w * U[i * V + e];
                    for (int64_t d = 0; d < K; ++d) S[e * K + d] += ue * Kc[i * K + d];
                }
            }
        }
        for (int64_t e = 0; e < V; ++e)
            for (int64_t d = 0; d < K; ++d) stt(g.state, g.soff(slot, h, e, d), S[e * K + d]);
        if (g.anchor) set_count(g, g.scratch(s), h, 0.0f);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gdp_o_norm */
/* The GDP mixer's output gate (spec gdp.md §5; Mistral's RMSNormGated over groups of head_v with
 * norm_before_gate False, the mamba_ssm rmsnorm_fn it calls): per row t and head h, in f32 from the
 * bf16 inputs,
 *
 *     x_i = o[t, h, i] * silu(z[t, h, i])          silu(z) = z * sigmoid(z)
 *     y_i = round( x_i * (1 / sqrt(mean_i x_i^2 + eps)) * w[h * head_v + i] )
 *
 * one rounding to y's dtype, where the act_mul -> rmsnorm -> mul_weight chain it replaces rounds
 * four times. The gain is per element across all heads ([heads * head_v], used raw). z may be a
 * column slice of a wider row (the gate part of the fused input GEMM's output). */
/* gdp_o_norm's arithmetic, shared with libavx and libr4d to the bit (docs/OPS.md):
 *   x_i  = o_i * silu(z_i), silu on rad_pexpf (abi/rad_pexp.h), not the double exp, so the card
 *          computes it at f32 rate and still agrees on every bit
 *   ss   = sum x_i^2 over the head in a lane order: chunk c = columns 8c .. 8c + 7 (cut at V) is
 *          lane c, summed in column order from 0; the P lanes (P the power of two covering the
 *          chunks) then combine as an xor butterfly, offsets P / 2 down to 1, whose lane 0 is ss
 *   y_i  = round((x_i * s) * w_i), s = 1 / sqrt(ss / V + eps) */
static float gdp_o_ss(const float* x, int64_t V) {
    enum { kLanes = 128 };   /* V <= 1024 */
    float p[kLanes];
    const int64_t chunks = (V + 7) / 8;
    int64_t P = 1;
    while (P < chunks) P *= 2;
    for (int64_t c = 0; c < P; ++c) {
        float acc = 0.0f;
        for (int64_t i = 8 * c; i < 8 * c + 8 && i < V; ++i) {
            const float sq = x[i] * x[i];
            acc = acc + sq;
        }
        p[c] = acc;
    }
    for (int64_t off = P / 2; off >= 1; off /= 2) {
        float q[kLanes];
        for (int64_t j = 0; j < P; ++j) q[j] = p[j] + p[j ^ off];
        for (int64_t j = 0; j < P; ++j) p[j] = q[j];
    }
    return p[0];
}

int ref_gdp_o_norm(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *z = &a->t[0], *o = &a->t[1], *w = &a->t[2], *y = &a->t[3];
    const int64_t H = p_int(a, "heads", 0), V = p_int(a, "head_v", 0), n = H * V;
    const float eps = p_f32(a, "eps", 1e-5f);
    enum { kMaxV = 1024 };   /* a head's row lives in a stack frame */
    if (H <= 0 || V <= 0) return RAD_E_SHAPE;
    if (V > kMaxV) return RAD_E_UNSUPPORTED;
    const int64_t M = band_rows(numel(y) / n, p_int(a, "M", 0));
    if (M <= 0 || numel(o) < M * n || numel(z) < M * n || numel(w) < n) return RAD_E_SHAPE;
    const int64_t zs = laststride(z), os = laststride(o), ys = laststride(y), ws = laststride(w);

    REF_PAR_FOR(M * n)
    for (int64_t rh = 0; rh < M * H; ++rh) {
        const int64_t r = rh / H, h = rh % H;
        const int64_t zb = rowoff(z, r, n) + h * V * zs, ob = rowoff(o, r, n) + h * V * os;
        const int64_t yb = rowoff(y, r, n) + h * V * ys;
        float x[kMaxV];
        for (int64_t i = 0; i < V; ++i) x[i] = ldt(o, ob + i * os) * rad_psilu(ldt(z, zb + i * zs));
        const float sc = 1.0f / std::sqrt(gdp_o_ss(x, V) / (float)V + eps);
        for (int64_t i = 0; i < V; ++i)
            stt(y, yb + i * ys, x[i] * sc * ldt(w, (h * V + i) * ws));
    }
    return RAD_OK;
}
