/* NemoChonk's gated DeltaProduct mixer on the card: libr4d's gdp_update and gdp_chunk rows
 * (libr4d/r4d_gdp.hip) against libref's launches of the same ops, and the rows that serve the rest
 * of the mixer (arch/mistrallarge5/rad_block_gdp.h; libr4d/r4d_gdp_mixer.hip: ple_conv_w4, the
 * short convolution, and gdp_o_norm, the output gate) against libref at the mixer's shapes. With
 * --perf, the timings include the mixer's conv and gate against the libgeneric chain they replaced
 * (ple_conv_bf16, act_mul, the gainless rmsnorm, mul_weight).
 *
 * Every token operand is laid out as the block issues it: q, k and v are column slices of the
 * convolution's [T, q|k|v] rows, a and b of the [T, a|b] projection's, each read at the fused
 * row's pitch. Inputs draw a release-like spread of decays (one head at layer 0's A_log 7.84,
 * dt_bias 3.5, whose state is wiped every token), a few zero keys (the L2 eps alone in the root),
 * decay logits past softplus's threshold and saturated betas. Both plugins are dlopen'd and rows
 * found by name, so the device answer is the one the engine would reach.
 *
 * Usage: gdp_device_test libr4d.so libref.so [--perf]. Exits 77 when no gfx12 card is visible.
 * --perf adds the timing table at NemoChonk's shapes (24 heads, TP1; 12, TP2; 40, Flash) and
 * libr4d's gdn_chunk_scan at the equivalent expanded-step count for comparison. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"
#include "rad_gdp_anchor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using Fn = int (*)(const RadArgs*, RadStream);

constexpr int K = 128;

std::mt19937 rng(20261217);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
uint16_t bf(float x) { return rad_f32_to_bf16(x); }
float fb(uint16_t h) { return rad_bf16_to_f32(h); }

RadTensor tensor(const void* p, uint32_t dt, std::vector<int64_t> shape,
                 std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = strides.empty() ? st : strides[i];
        st *= shape[i];
    }
    return t;
}

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void f(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

double rel_l2_bf(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, double* norm) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = fb(ref[i]), g = fb(got[i]);
        se += (g - r) * (g - r);
        sr += r * r;
    }
    if (norm) *norm = std::sqrt(sr);
    return std::sqrt(se / std::max(sr, 1e-30));
}
double rel_l2_f(const std::vector<float>& ref, const std::vector<float>& got, double* maxabs) {
    double se = 0, sr = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        ma = std::max(ma, std::fabs(d));
        if (std::isnan(got[i]) != std::isnan(ref[i])) ma = INFINITY;
    }
    if (maxabs) *maxabs = ma;
    return std::sqrt(se / std::max(sr, 1e-30));
}

/* ================================================================== the gated DeltaProduct */

struct Case {
    const char* name;
    bool chunk;
    std::vector<int> len;       /* tokens a sequence */
    int H = 24, V = 64, n = 3;
    int width = 1;              /* state_idx columns (verify: candidates a row) */
    std::vector<int> accepted;  /* verify: num_accepted a sequence (empty: all 1) */
    std::vector<int> init;      /* has_init a sequence (empty: all 1) */
    int dead = -1;              /* a sequence whose slot is -1 */
    bool edges = true;          /* zero keys, softplus past 20, saturated betas */
    int chunk_param = 64;
    bool perf = false;          /* a timing row, not a correctness one */
    const char* form = nullptr; /* state_form, when stated */
    double lower_bound = 0.0;   /* < 0: Flash step-0 log-decay clamp */
};

struct Data {
    int T = 0, N = 0, cw = 0, abw = 0, slots = 0;
    std::vector<uint16_t> qkv, ab, o;
    std::vector<float> alog, dtb, state;
    std::vector<int32_t> idx, cu, acc, init;
};

Data make(const Case& c) {
    Data d;
    d.N = (int)c.len.size();
    d.cu.assign(d.N + 1, 0);
    for (int s = 0; s < d.N; ++s) d.cu[s + 1] = d.cu[s] + c.len[s];
    d.T = d.cu[d.N];
    const int H = c.H, V = c.V, n = c.n;
    /* The fused rows, each a little wider than its parts so the views carry a real pitch. */
    d.cw = H * K + H * n * K + H * n * V + 16;
    d.abw = H + H * n + 8;
    d.qkv.resize((size_t)d.T * d.cw);
    for (auto& x : d.qkv) x = bf(nrm());
    d.ab.resize((size_t)d.T * d.abw);
    for (int t = 0; t < d.T; ++t) {
        for (int h = 0; h < H; ++h) d.ab[(size_t)t * d.abw + h] = bf(1.5f * nrm());
        for (int j = 0; j < H * n; ++j) d.ab[(size_t)t * d.abw + H + j] = bf(1.5f * nrm());
        for (int j = H + H * n; j < d.abw; ++j) d.ab[(size_t)t * d.abw + j] = bf(9.f);
    }
    if (c.edges) {
        for (int t = 0; t < d.T; t += 7) {
            const int h = t % H, j = t % n;
            uint16_t* kp = &d.qkv[(size_t)t * d.cw + H * K + (size_t)(h * n + j) * K];
            std::fill(kp, kp + K, (uint16_t)0);                             /* a zero key */
        }
        for (int t = 3; t < d.T; t += 11) d.ab[(size_t)t * d.abw + (t % H)] = bf(30.f);
        for (int t = 5; t < d.T; t += 13) {
            d.ab[(size_t)t * d.abw + H + (t % (H * n))] = bf(t % 2 ? 25.f : -25.f);
        }
        for (int t = 2; t < d.T; t += 17) d.ab[(size_t)t * d.abw + ((t + 1) % H)] = bf(-30.f);
    }
    d.alog.resize(H);
    d.dtb.resize(H);
    for (int h = 0; h < H; ++h) { d.alog[h] = uni(-4.f, 1.5f); d.dtb[h] = uni(-5.f, 1.f); }
    d.alog[0] = 7.84f; d.dtb[0] = 3.5f;           /* layer 0's head 5: g = -8900 a token */
    if (H > 2) { d.alog[1] = -8.f; d.dtb[1] = -6.f; }   /* almost no decay */
    /* Slots: width a sequence, shuffled, and two the batch never names. */
    d.slots = d.N * c.width + 2;
    std::vector<int32_t> perm(d.slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    d.idx.resize((size_t)d.N * c.width);
    for (int s = 0; s < d.N; ++s)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + j];
    if (c.dead >= 0)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)c.dead * c.width + j] = -1;
    d.state.resize((size_t)d.slots * H * V * K);
    for (auto& x : d.state) x = 0.3f * nrm();
    d.acc = c.accepted.empty() ? std::vector<int32_t>(d.N, 1) : c.accepted;
    d.init = c.init.empty() ? std::vector<int32_t>(d.N, 1) : c.init;
    d.o.assign((size_t)d.T * H * V, bf(7.f));
    return d;
}

struct Bufs { const void *qkv, *ab, *alog, *dtb, *idx, *cu, *acc, *init; void *state, *o; };

int launch_gdp(const Case& c, const Data& d, const Bufs& b, Fn fn, RadStream stream = nullptr,
               void* scratch = nullptr, int64_t scratch_bytes = 0, bool chain = false) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    std::vector<RadTensor> t;
    t.push_back(tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }));
    t.push_back(tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }));
    t.push_back(tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }));
    t.push_back(tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }));
    t.push_back(tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }));
    t.push_back(tensor(b.alog, RAD_F32, { H }));
    t.push_back(tensor(b.dtb, RAD_F32, { H }));
    t.push_back(tensor(b.state, RAD_F32, { d.slots, H, V, K }));
    t.push_back(tensor(b.idx, RAD_I32, { d.N, c.width }));
    t.push_back(tensor(b.cu, RAD_I32, { d.N + 1 }));
    if (!c.chunk) t.push_back(tensor(b.acc, RAD_I32, { d.N }));
    t.push_back(tensor(b.init, RAD_I32, { d.N }));
    t.push_back(tensor(b.o, RAD_BF16, { T, H, V }));
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    if (c.chunk) P.i("chunk", c.chunk_param);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (c.lower_bound < 0.0) P.f("lower_bound", c.lower_bound);
    if (!c.chunk) P.s("mode", "verify");
    P.s("dtype", "bf16");
    if (c.form) P.s("state_form", c.form);
    if (chain) P.i("chain", 1);
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, stream);
}

/* gdp_chunk's scratch at this case's M, from the row's own hook (0: the row asks for none). */
int64_t chunk_scratch_bytes(const Case& c, const Data& d, const RadKernelInfo* k) {
    if (!k->scratch) return 0;
    Params P;
    P.i("M", d.T); P.i("heads", c.H); P.i("head_k", K); P.i("head_v", c.V); P.i("householder", c.n);
    P.i("chunk", c.chunk_param); P.s("dtype", "bf16");
    RadArgs a{};
    a.p = P.p.data(); a.n_p = (int)P.p.size();
    return k->scratch(&a);
}

/* A device scratch buffer, poisoned so a read of anything the preamble did not write shows. */
struct Scratch {
    void* p = nullptr;
    int64_t bytes = 0;
    explicit Scratch(int64_t b) : bytes(b) {
        if (b > 0) {
            hipcheck(hipMalloc(&p, (size_t)b), "scratch");
            hipcheck(hipMemset(p, 0xff, (size_t)b), "scratch poison");
        }
    }
    ~Scratch() { if (p) (void)hipFree(p); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

/* gdp_update in prefill mode: the same operands, mode "prefill". */
int launch_gdp_prefill(const Case& c, const Data& d, const Bufs& b, Fn fn, const char* form = nullptr) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    RadTensor t[13] = {
        tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }),
        tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }),
        tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }),
        tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }),
        tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }),
        tensor(b.alog, RAD_F32, { H }), tensor(b.dtb, RAD_F32, { H }),
        tensor(b.state, RAD_F32, { d.slots, H, V, K }),
        tensor(b.idx, RAD_I32, { d.N, c.width }), tensor(b.cu, RAD_I32, { d.N + 1 }),
        RadTensor{}, tensor(b.init, RAD_I32, { d.N }), tensor(b.o, RAD_BF16, { T, H, V }) };
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (c.lower_bound < 0.0) P.f("lower_bound", c.lower_bound);
    P.s("mode", "prefill"); P.s("dtype", "bf16");
    if (form) P.s("state_form", form);
    RadArgs a{};
    a.t = t; a.n_t = 13; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

int g_fail = 0;

struct DevData {
    Device<uint16_t> qkv, ab, o;
    Device<float> alog, dtb, state;
    Device<int32_t> idx, cu, acc, init;
    explicit DevData(const Data& d)
        : qkv(d.qkv), ab(d.ab), o(d.o), alog(d.alog), dtb(d.dtb), state(d.state), idx(d.idx),
          cu(d.cu), acc(d.acc), init(d.init) {}
    Bufs bufs() const {
        return { qkv.p, ab.p, alog.p, dtb.p, idx.p, cu.p, acc.p, init.p, state.p, o.p };
    }
};

/* Bounds: libref is f32 throughout and so are these kernels' state products, so the gap is
 * summation order plus bf16 output rounding. The kbench tolerance of the gdn rows is 2e-2; these
 * hold the device ten to a hundred times tighter. */
constexpr double kOutTol = 2e-3, kStateTol = 2e-4;

void check_case(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref, bool prefill_mode) {
    const Data d = make(c);
    const char* ref_name = c.chunk ? "ref_gdp_chunk" : "ref_gdp_update";
    const char* dev_name = c.chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16";
    const RadKernelInfo* rk = ref.row(ref_name);
    const RadKernelInfo* dk = r4d.row(dev_name);
    if (!rk || !dk) { std::printf("  missing row %s or %s\n", ref_name, dev_name); ++g_fail; return; }
    std::vector<uint16_t> ro = d.o;
    std::vector<float> rs = d.state;
    Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
             d.acc.data(), d.init.data(), rs.data(), ro.data() };
    const int rrc = prefill_mode ? launch_gdp_prefill(c, d, hb, rk->launch) : launch_gdp(c, d, hb, rk->launch);
    /* gdp_chunk twice: the fused kernel (no scratch) and the split prep + scan (the row's
     * scratch); gdp_update twice in verify mode: plain, then with `chain` 1 as the engine resolves
     * a chainable row (the chained kernel; without the engine's record its wait and done return
     * at once, so this checks its arithmetic). */
    const int forms = c.chunk || !prefill_mode ? 2 : 1;
    for (int f = 0; f < forms; ++f) {
        DevData dd(d);
        Scratch scr(c.chunk && f == 1 ? chunk_scratch_bytes(c, d, dk) : 0);
        if (c.chunk && f == 1 && !scr.p) {
            std::printf("  %-70s the row asks for no scratch  FAIL\n", c.name);
            ++g_fail;
            continue;
        }
        const bool chain = !c.chunk && f == 1;
        const int drc = prefill_mode ? launch_gdp_prefill(c, d, dd.bufs(), dk->launch)
                                     : launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes,
                                                  chain);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::string name = std::string(c.name) +
                                 (!c.chunk ? (chain ? " [chained]" : "") : f ? " [split]" : " [fused]");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s ref rc %d, card rc %d  FAIL\n", name.c_str(), rrc, drc);
            ++g_fail;
            continue;
        }
        double onorm = 0, sma = 0;
        const double eo = rel_l2_bf(ro, dd.o.get(), &onorm);
        const double es = rel_l2_f(rs, dd.state.get(), &sma);
        /* Untouched slots and a dead sequence's rows must match exactly; rel_l2 covers both, and a
         * zero reference must still be a real answer. */
        const bool ok = eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
        std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e (max abs %.1e)  %s\n", name.c_str(), eo, es,
                    sma, ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* The chunk must agree with the sequential recurrence on the same inputs (gdp_update prefill). */
void check_chunk_vs_update(const Case& c, const KernelPlugin& r4d) {
    const Data d = make(c);
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    DevData a(d), b(d);
    Case cc = c; cc.chunk = true;
    Scratch scr(chunk_scratch_bytes(cc, d, ck));
    const int r1 = launch_gdp(cc, d, a.bufs(), ck->launch, nullptr, scr.p, scr.bytes);
    const int r2 = launch_gdp_prefill(c, d, b.bufs(), uk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double sma = 0;
    const double eo = rel_l2_bf(b.o.get(), a.o.get(), nullptr);
    const double es = rel_l2_f(b.state.get(), a.state.get(), &sma);
    const bool ok = r1 == RAD_OK && r2 == RAD_OK && eo < kOutTol && es < kStateTol;
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c.name) + ": chunk [split] vs update prefill").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}


/* ================================================================== the anchor state form
 *
 * A speculating deployment keeps one committed state a sequence (state_idx column 0) and a
 * scratch slot of replay records (column width / 2 = 3 of six), abi/rad_gdp_anchor.h. A chain of
 * verify steps, each a window of fresh rows and the previous window's num_accepted, runs three
 * ways on the same inputs:
 *
 *   anchor, libr4d     the row under test
 *   anchor, libref     the oracle's arithmetic: o and every slot (the committed state and the
 *                      records) within the device bounds above
 *   one token a launch libr4d's gdp_update at M = 1 from the committed state, a row at a time,
 *                      the accepted row's state becoming the next committed one: the plain decode
 *                      a speculating serve must reproduce. The anchor row's o and its published
 *                      state must equal it TO THE BIT: a replayed record is the same arithmetic
 *                      as the step that wrote it.
 */
struct AnchorSeq {
    std::vector<float> committed;   /* the plain decode's state, H * V * K */
    std::vector<std::vector<float>> cand;   /* its state after each row of the last window */
    bool cold = false, dead = false;
};

void check_anchor_chain(const KernelPlugin& r4d, const KernelPlugin& ref, const char* name, int H,
                        int V, int n, const std::vector<std::vector<int>>& windows,
                        const std::vector<std::vector<int>>& accepted, std::vector<int> cold = {},
                        int dead = -1) {
    const RadKernelInfo* rk = ref.row("ref_gdp_update");
    const RadKernelInfo* dk = r4d.row("gdp_update_k128_bf16");
    if (!rk || !dk) { std::printf("  missing gdp_update rows\n"); ++g_fail; return; }
    const int N = (int)windows[0].size(), W = 6;
    const int64_t blk = (int64_t)H * V * K;
    /* Two slots a sequence (anchor, scratch), shuffled, and two the batch never names. */
    const int slots = 2 * N + 2;
    std::vector<int32_t> perm(slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> idx((size_t)N * W);
    for (int s = 0; s < N; ++s)
        for (int j = 0; j < W; ++j) idx[(size_t)s * W + j] = s == dead ? -1 : perm[2 * s + (j >= W / 2)];
    std::vector<float> st0((size_t)slots * blk);
    for (auto& x : st0) x = 0.3f * nrm();
    /* Every scratch block starts as a prefill leaves it: count 0, garbage records behind it. */
    const int groups = (int)rad_gdp_anchor_groups(V);
    for (int s = 0; s < N; ++s)
        if (s != dead)
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < groups; ++gi) st0[(size_t)idx[(size_t)s * W + 3] * blk + (size_t)h * V * K + gi] = 0.f;
    std::vector<AnchorSeq> seq(N);
    for (int s = 0; s < N; ++s) {
        seq[s].dead = s == dead;
        seq[s].cold = std::find(cold.begin(), cold.end(), s) != cold.end();
        if (seq[s].dead) continue;
        const float* a0 = st0.data() + (size_t)idx[(size_t)s * W] * blk;
        seq[s].committed.assign(a0, a0 + blk);
        if (seq[s].cold) std::fill(seq[s].committed.begin(), seq[s].committed.end(), 0.f);
    }
    std::vector<float> rs = st0;                   /* libref's cache */
    Device<float> dst(st0);                        /* libr4d's */
    const RadKernelInfo* one = dk;
    double worst_o = 0, worst_s = 0;
    long exact_o = 0, exact_s = 0, total_o = 0;
    bool ok = true;
    for (size_t k = 0; k < windows.size(); ++k) {
        Case c{ name, false, windows[k] };
        c.H = H; c.V = V; c.n = n; c.width = W; c.form = "anchor";
        c.accepted = accepted[k];
        c.init.assign(N, 1);
        if (k == 0)
            for (int s = 0; s < N; ++s) c.init[s] = seq[s].cold ? 0 : 1;
        Data d = make(c);
        d.slots = slots;
        d.idx = idx;
        /* The plain decode's committed state for this step: the previous window's accepted row. */
        for (int s = 0; s < N; ++s)
            if (!seq[s].dead && k > 0) seq[s].committed = seq[s].cand[(size_t)c.accepted[s] - 1];
        /* libref, then libr4d, on the same operands and their own caches. */
        std::vector<uint16_t> ro = d.o;
        Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
                 d.acc.data(), d.init.data(), rs.data(), ro.data() };
        const int rrc = launch_gdp(c, d, hb, rk->launch);
        Device<uint16_t> dq(d.qkv), dab(d.ab), dout(d.o);
        Device<float> dal(d.alog), ddt(d.dtb);
        Device<int32_t> di(d.idx), dcu(d.cu), dacc(d.acc), dini(d.init);
        Bufs db{ dq.p, dab.p, dal.p, ddt.p, di.p, dcu.p, dacc.p, dini.p, dst.p, dout.p };
        /* Odd steps with `chain` 1, as the engine resolves the row at decode heights: the chained
         * kernel (its wait and done return at once outside the engine) on the cache the plain
         * one left, and the plain one after it. */
        const int drc = launch_gdp(c, d, db, dk->launch, nullptr, nullptr, 0, k % 2 == 1);
        hipcheck(hipDeviceSynchronize(), "sync");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s step %zu: ref rc %d, card rc %d  FAIL\n", name, k, rrc, drc);
            ++g_fail;
            return;
        }
        const std::vector<uint16_t> go = dout.get();
        const std::vector<float> gs = dst.get();
        worst_o = std::max(worst_o, rel_l2_bf(ro, go, nullptr));
        worst_s = std::max(worst_s, rel_l2_f(rs, gs, nullptr));
        /* The plain decode, a row a launch, from each sequence's committed state. */
        for (int s = 0; s < N; ++s) {
            const int b0 = d.cu[s], e0 = d.cu[s + 1];
            if (seq[s].dead) {
                for (int t = b0; t < e0; ++t)
                    for (int x = 0; x < H * V; ++x)
                        if (go[(size_t)t * H * V + x] != 0) ok = false;
                continue;
            }
            /* The published anchor is the committed state, to the bit. */
            const float* pub = gs.data() + (size_t)idx[(size_t)s * W] * blk;
            for (int64_t i = 0; i < blk; ++i) {
                ++exact_s;
                if (std::memcmp(&pub[i], &seq[s].committed[(size_t)i], 4)) { ok = false; --exact_s; }
            }
            std::vector<float> cur = seq[s].committed;
            seq[s].cand.clear();
            for (int t = b0; t < e0; ++t) {
                Case oc{ "one", false, { 1 } };
                oc.H = H; oc.V = V; oc.n = n; oc.width = 1;
                Data od;
                od.T = 1; od.N = 1; od.cw = d.cw; od.abw = d.abw; od.slots = 1;
                od.qkv.assign(d.qkv.begin() + (size_t)t * d.cw, d.qkv.begin() + (size_t)(t + 1) * d.cw);
                od.ab.assign(d.ab.begin() + (size_t)t * d.abw, d.ab.begin() + (size_t)(t + 1) * d.abw);
                od.alog = d.alog; od.dtb = d.dtb; od.state = cur;
                od.idx = { 0 }; od.cu = { 0, 1 }; od.acc = { 1 }; od.init = { 1 };
                od.o.assign((size_t)H * V, 0);
                DevData dd(od);
                if (launch_gdp(oc, od, dd.bufs(), one->launch) != RAD_OK) ok = false;
                hipcheck(hipDeviceSynchronize(), "sync");
                cur = dd.state.get();
                seq[s].cand.push_back(cur);
                const std::vector<uint16_t> oo = dd.o.get();
                for (int x = 0; x < H * V; ++x) {
                    ++total_o;
                    if (oo[(size_t)x] == go[(size_t)t * H * V + x]) ++exact_o;
                }
            }
        }
    }
    const bool pass = ok && exact_o == total_o && worst_o < kOutTol && worst_s < kStateTol;
    std::printf("  %-70s o vs one-token decode %ld/%ld exact, anchor bit-exact %s; vs ref o %.2e "
                "state %.2e  %s\n", name, exact_o, total_o, ok ? "yes" : "NO", worst_o, worst_s,
                pass ? "PASS" : "FAIL");
    if (!pass) ++g_fail;
}

/* A prefill under the anchor form commits column 0 and clears the scratch slot's count, so the
 * verify after it replays nothing whatever its num_accepted: gdp_chunk's and gdp_update's prefill
 * mode, each followed by a verify with num_accepted 3 over a scratch block that held 4 records. */
void check_anchor_prefill(const KernelPlugin& r4d, const KernelPlugin& ref) {
    for (int via_chunk = 1; via_chunk >= 0; --via_chunk) {
        const int H = 12, V = 64, n = 3, W = 6;
        Case c{ via_chunk ? "anchor: gdp_chunk prefill clears the count, then a verify"
                          : "anchor: gdp_update prefill mode clears the count, then a verify",
                (bool)via_chunk, { 70, 33 } };
        c.H = H; c.V = V; c.n = n; c.width = W; c.form = "anchor";
        c.edges = true;
        Data d = make(c);
        /* Sequence s: anchor slot 2s, scratch 2s + 1, each scratch claiming 4 records. */
        d.slots = 4;
        d.idx = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3 };
        const int64_t blk = (int64_t)H * V * K;
        d.state.assign((size_t)d.slots * blk, 0.f);
        for (auto& x : d.state) x = 0.3f * nrm();
        for (int sc : { 1, 3 })
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < 2; ++gi) d.state[(size_t)sc * blk + (size_t)h * V * K + gi] = 4.f;
        std::vector<float> rs = d.state;
        std::vector<uint16_t> ro = d.o;
        Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
                 d.acc.data(), d.init.data(), rs.data(), ro.data() };
        const RadKernelInfo* rk = ref.row(via_chunk ? "ref_gdp_chunk" : "ref_gdp_update");
        const RadKernelInfo* dk = r4d.row(via_chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16");
        const int r1 = via_chunk ? launch_gdp(c, d, hb, rk->launch) : launch_gdp_prefill(c, d, hb, rk->launch, "anchor");
        DevData dd(d);
        Scratch scr(via_chunk ? chunk_scratch_bytes(c, d, dk) : 0);
        const int g1 = via_chunk ? launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes)
                                 : launch_gdp_prefill(c, d, dd.bufs(), dk->launch, "anchor");
        hipcheck(hipDeviceSynchronize(), "sync");
        std::vector<float> gs = dd.state.get();
        bool cleared = true;
        for (int sc : { 1, 3 })
            for (int h = 0; h < H; ++h)
                for (int gi = 0; gi < 2; ++gi)
                    cleared = cleared && rs[(size_t)sc * blk + (size_t)h * V * K + gi] == 0.f &&
                              gs[(size_t)sc * blk + (size_t)h * V * K + gi] == 0.f;
        const double ep = rel_l2_f(rs, gs, nullptr);
        /* The verify: one row a sequence, num_accepted 3, from the committed state alone. */
        Case v{ "verify", false, { 1, 1 } };
        v.H = H; v.V = V; v.n = n; v.width = W; v.form = "anchor"; v.accepted = { 3, 3 };
        Data vd = make(v);
        vd.slots = d.slots; vd.idx = d.idx; vd.state = gs;
        Device<float> vs(gs);
        DevData vdd(vd);
        const int g2 = launch_gdp(v, vd, vdd.bufs(), r4d.row("gdp_update_k128_bf16")->launch);
        hipcheck(hipDeviceSynchronize(), "sync");
        /* The plain decode from the committed state (column 0's slot) for each sequence. */
        const std::vector<uint16_t> vo = vdd.o.get();
        long same = 0;
        for (int s = 0; s < 2; ++s) {
            Case oc{ "one", false, { 1 } };
            oc.H = H; oc.V = V; oc.n = n; oc.width = 1;
            Data od;
            od.T = 1; od.N = 1; od.cw = vd.cw; od.abw = vd.abw; od.slots = 1;
            od.qkv.assign(vd.qkv.begin() + (size_t)s * vd.cw, vd.qkv.begin() + (size_t)(s + 1) * vd.cw);
            od.ab.assign(vd.ab.begin() + (size_t)s * vd.abw, vd.ab.begin() + (size_t)(s + 1) * vd.abw);
            od.alog = vd.alog; od.dtb = vd.dtb;
            od.state.assign(gs.begin() + (size_t)(2 * s) * blk, gs.begin() + (size_t)(2 * s + 1) * blk);
            od.idx = { 0 }; od.cu = { 0, 1 }; od.acc = { 1 }; od.init = { 1 };
            od.o.assign((size_t)H * V, 0);
            DevData odd(od);
            (void)launch_gdp(oc, od, odd.bufs(), r4d.row("gdp_update_k128_bf16")->launch);
            hipcheck(hipDeviceSynchronize(), "sync");
            const std::vector<uint16_t> oo = odd.o.get();
            for (int x = 0; x < H * V; ++x) same += oo[(size_t)x] == vo[(size_t)s * H * V + x];
        }
        const bool pass = r1 == RAD_OK && g1 == RAD_OK && g2 == RAD_OK && cleared && ep < kStateTol &&
                          same == 2L * H * V;
        std::printf("  %-70s count cleared %s, state vs ref %.2e, next verify = plain decode %ld/%d  %s\n",
                    c.name, cleared ? "yes" : "NO", ep, same, 2 * H * V, pass ? "PASS" : "FAIL");
        if (!pass) ++g_fail;
    }
}

/* ================================================================== the rest of the mixer */

/* bf16 outputs against the oracle's: how many differ, the worst distance in representable steps
 * (bf16 patterns on a monotone integer line), and NaN agreement. */
struct UlpCmp {
    long diff = 0, worst = 0, n = 0;
    void add(uint16_t got, uint16_t want) {
        auto ord = [](uint16_t h) { return (h & 0x8000u) ? -(long)(h & 0x7fffu) : (long)h; };
        const long d = std::labs(ord(got) - ord(want));
        ++n;
        if (d) { ++diff; worst = std::max(worst, d); }
    }
};

/* The mixer's conv operands: x the [q|k|v] slice of the gdp_in row (pitch inw), resid optional. */
struct ConvCase {
    const char* name;
    std::vector<int> len;   /* rows a sequence */
    int mode;               /* 0 prefill (has_init), 1 decode/verify (num_accepted) */
    std::vector<int> acc;   /* num_accepted a sequence (mode 1) */
    bool resid = false;
};

int run_conv(Fn fn, const ConvCase& cc, int T, int N, int conv, int inw, int slots, int SL,
             void* x, void* wv, void* st, void* c, void* rs, void* ci, void* hi, void* na, void* y) {
    RadTensor t[9] = {
        tensor(x, RAD_BF16, { T, conv }, { inw, 1 }), tensor(wv, RAD_BF16, { conv, 4 }),
        tensor(st, RAD_BF16, { slots, conv, SL }), tensor(c, RAD_I32, { N + 1 }),
        cc.resid ? tensor(rs, RAD_BF16, { T, conv }) : RadTensor{},
        tensor(ci, RAD_I32, { N }), cc.mode == 0 ? tensor(hi, RAD_I32, { N }) : RadTensor{},
        cc.mode == 1 ? tensor(na, RAD_I32, { N }) : RadTensor{}, tensor(y, RAD_BF16, { T, conv }) };
    Params P;
    P.i("M", T); P.i("n", conv); P.i("width", 4); P.i("dilation", 1); P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t; a.n_t = 9; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

int run_o_norm(Fn fn, int T, int H, int V, int inw, void* z, void* o, void* g, void* y) {
    const int zd = H * V;
    RadTensor t[4] = { tensor(z, RAD_BF16, { T, zd }, { inw, 1 }), tensor(o, RAD_BF16, { T, zd }),
                       tensor(g, RAD_F32, { zd }), tensor(y, RAD_BF16, { T, zd }) };
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_v", V); P.f("eps", 1e-5); P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t; a.n_t = 4; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

/* ple_conv (libr4d's ple_conv_w4_bf16) over the block's [q|k|v] slice of the gdp_in row, against
 * libref: prefill with cold and warm windows, a decode step, verify windows of 1..4 rows with every
 * num_accepted, and the residual form. Output and window bit-identical. Then gdp_o_norm against
 * libref, bit-identical too (head_v 48 takes the one-wave-a-head form), and the act_mul -> rmsnorm
 * -> mul_weight chain it replaces measured against libref: its four roundings, which the fused op
 * removes. */
void check_mixer_ops(const KernelPlugin& r4d, const KernelPlugin& ref, int H, int V = 64) {
    const int n = 3;
    const int conv = H * K + H * n * K + H * n * V, zd = H * V, inw = conv + zd;
    const ConvCase cases[] = {
        { "prefill 3 seqs (300, 212, 2), cold+warm", { 300, 212, 2 }, 0, {} },
        { "decode 4 sequences, one row each", { 1, 1, 1, 1 }, 1, { 1, 1, 1, 1 } },
        { "verify windows 4,3,4,2 accepted 1,2,4,3", { 4, 3, 4, 2 }, 1, { 1, 2, 4, 3 } },
        { "verify 4-row windows, accepted 4,1,3,2", { 4, 4, 4, 4 }, 1, { 4, 1, 3, 2 } },
        { "prefill 2 seqs (65, 33) with a residual", { 65, 33 }, 0, {}, true },
        { "decode 2 seqs with a residual", { 1, 1 }, 1, { 1, 1 }, true },
    };
    const RadKernelInfo* rk = ref.row("ref_ple_conv");
    const RadKernelInfo* gk = r4d.row("ple_conv_w4_bf16");
    if (!rk || !gk) { std::printf("  ple_conv_w4_bf16 or ref_ple_conv absent  FAIL\n"); ++g_fail; return; }
    for (const ConvCase& cc : cases) {
        const int N = (int)cc.len.size();
        std::vector<int32_t> cu(N + 1, 0);
        for (int s = 0; s < N; ++s) cu[s + 1] = cu[s] + cc.len[s];
        const int T = cu[N];
        std::vector<uint16_t> in((size_t)T * inw), w((size_t)conv * 4), rs((size_t)T * conv);
        for (auto& x : in) x = bf(nrm());
        for (auto& x : w) x = bf(0.5f * nrm());
        for (auto& x : rs) x = bf(nrm());
        const int slots = N + 3, SL = 6;   /* hist 3 + three drafts */
        std::vector<uint16_t> cst((size_t)slots * conv * SL);
        for (auto& x : cst) x = bf(nrm());
        std::vector<int32_t> cidx(N), hinit(N), nacc(N, 1);
        for (int s = 0; s < N; ++s) {
            cidx[s] = slots - 1 - s;
            hinit[s] = s % 2;
            if (cc.mode == 1) nacc[s] = cc.acc[s];
        }
        std::vector<uint16_t> ry((size_t)T * conv, 0), rst = cst;
        const int rrc = run_conv(rk->launch, cc, T, N, conv, inw, slots, SL, in.data(), w.data(),
                                 rst.data(), cu.data(), rs.data(), cidx.data(), hinit.data(),
                                 nacc.data(), ry.data());
        Device<uint16_t> din(in), dw(w), dst(cst), drs(rs), dy(std::vector<uint16_t>((size_t)T * conv, 0));
        Device<int32_t> dcu(cu), dci(cidx), dhi(hinit), dna(nacc);
        const int grc = run_conv(gk->launch, cc, T, N, conv, inw, slots, SL, din.p, dw.p, dst.p,
                                 dcu.p, drs.p, dci.p, dhi.p, dna.p, dy.p);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::vector<uint16_t> gy = dy.get(), gs = dst.get();
        long ydiff = 0, sdiff = 0;
        for (size_t i = 0; i < gy.size(); ++i) ydiff += gy[i] != ry[i];
        for (size_t i = 0; i < gs.size(); ++i) sdiff += gs[i] != rst[i];
        const bool ok = rrc == RAD_OK && grc == RAD_OK && ydiff == 0 && sdiff == 0;
        std::printf("  ple_conv_w4_bf16, n %5d, %-44s y %ld/%zu differ, window %ld/%zu  %s\n", conv,
                    cc.name, ydiff, gy.size(), sdiff, gs.size(), ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }

    /* gdp_o_norm against libref and against the three-op chain. */
    const RadKernelInfo* ok_ = r4d.row("gdp_o_norm_bf16");
    const RadKernelInfo* ro = ref.row("ref_gdp_o_norm");
    if (!ok_ || !ro) { std::printf("  gdp_o_norm_bf16 or ref_gdp_o_norm absent  FAIL\n"); ++g_fail; return; }
    for (int T : { 1, 4, 37, 512 }) {
        std::vector<uint16_t> in((size_t)T * inw), core((size_t)T * zd);
        for (auto& x : in) x = bf(2.0f * nrm());
        for (auto& x : core) x = bf(nrm());
        /* Specials in the first row: a zero head, huge and tiny gates. */
        for (int i = 0; i < V; ++i) core[(size_t)i] = 0;
        in[(size_t)conv + V] = bf(80.0f);
        in[(size_t)conv + V + 1] = bf(-80.0f);
        in[(size_t)conv + V + 2] = bf(1e-30f);
        std::vector<float> gain(zd);
        for (auto& x : gain) x = uni(0.5f, 1.5f);
        std::vector<uint16_t> ry((size_t)T * zd, 0);
        const int rrc = run_o_norm(ro->launch, T, H, V, inw, in.data() + conv, core.data(),
                                   gain.data(), ry.data());
        Device<uint16_t> din(in), dc(core), dy(std::vector<uint16_t>((size_t)T * zd, 0x1234));
        Device<float> dg(gain);
        const int grc = run_o_norm(ok_->launch, T, H, V, inw, din.p + conv, dc.p, dg.p, dy.p);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::vector<uint16_t> gy = dy.get();
        UlpCmp c;
        for (size_t i = 0; i < gy.size(); ++i) c.add(gy[i], ry[i]);
        /* The chain it replaces, on libref: act_mul, the gainless rmsnorm over head_v rows,
         * mul_weight. Its four roundings against the fused op's one. */
        std::vector<uint16_t> chain((size_t)T * zd, 0);
        {
            RadTensor t[3] = { tensor(in.data() + conv, RAD_BF16, { T, zd }, { inw, 1 }),
                               tensor(core.data(), RAD_BF16, { T, zd }),
                               tensor(chain.data(), RAD_BF16, { T, zd }) };
            Params P;
            P.i("M", T); P.i("n", zd); P.s("act", "silu"); P.s("dtype", "bf16");
            RadArgs a{};
            a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
            (void)ref.row("ref_act_mul")->launch(&a, nullptr);
            RadTensor tn[3] = { tensor(chain.data(), RAD_BF16, { (int64_t)T * H, V }), RadTensor{},
                                tensor(chain.data(), RAD_BF16, { (int64_t)T * H, V }) };
            Params Pn;
            Pn.i("M", (int64_t)T * H); Pn.i("n", V); Pn.f("eps", 1e-5); Pn.s("dtype", "bf16");
            RadArgs an{};
            an.t = tn; an.n_t = 3; an.p = Pn.p.data(); an.n_p = (int)Pn.p.size();
            (void)ref.row("ref_rmsnorm")->launch(&an, nullptr);
            RadTensor tg[3] = { tensor(chain.data(), RAD_BF16, { T, zd }), tensor(gain.data(), RAD_F32, { zd }),
                                tensor(chain.data(), RAD_BF16, { T, zd }) };
            Params Pg;
            Pg.i("M", T); Pg.i("n", zd); Pg.s("dtype", "bf16");
            RadArgs ag{};
            ag.t = tg; ag.n_t = 3; ag.p = Pg.p.data(); ag.n_p = (int)Pg.p.size();
            (void)ref.row("ref_mul_weight")->launch(&ag, nullptr);
        }
        const double ech = rel_l2_bf(ry, chain, nullptr);
        const bool ok = rrc == RAD_OK && grc == RAD_OK && c.diff == 0;
        std::printf("  gdp_o_norm_bf16, %2d heads x %3d, M=%3d: vs libref %ld/%ld differ (worst %ld ulp);"
                    " the 3-op chain sits %.1e from libref  %s\n", H, V, T, c.diff, c.n, c.worst, ech,
                    ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* ================================================================== timing */

/* The clocks first: after some 30 ms idle (a case's host setup is that long) the card drops its
 * clocks, and a launch of a few microseconds stays at the low ones for a burst of 20, which
 * doubled the latency-bound verify rows' times at random (13 -> 28 us, gdp_update at any head
 * count). So the launch runs for kWarmMs of device time before the timed window, as
 * r4d_selftest's st_warm_clock does. */
constexpr float kWarmMs = 30.0f;
float time_ms(const std::function<void()>& f, int iters) {
    hipEvent_t a, b;
    hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b));
    hipcheck(hipEventRecord(a, nullptr));
    for (float wms = 0.0f; wms < kWarmMs;) {
        for (int i = 0; i < 16; ++i) f();
        hipcheck(hipEventRecord(b, nullptr));
        hipcheck(hipEventSynchronize(b));
        hipcheck(hipEventElapsedTime(&wms, a, b));
    }
    hipcheck(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    hipcheck(hipEventRecord(b, nullptr));
    hipcheck(hipEventSynchronize(b));
    float ms = 0;
    hipcheck(hipEventElapsedTime(&ms, a, b));
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    return ms / iters;
}

void perf(const KernelPlugin& r4d) {
    std::printf("\ntiming (us a launch, mean of 20 after 30 ms of warm launches):\n");
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    /* 24 heads at TP1, 12 at TP2, 8 at TP3, 6 at TP4; 40 a wider model. */
    for (int H : { 24, 12, 8, 6, 40 }) {
        for (int M : { 512, 2048 }) {
            Case c{ "perf", true, { M } };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            Scratch scr(chunk_scratch_bytes(c, d, ck));
            const float uf = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), ck->launch); }, 20);
            const float us = 1e3f * time_ms([&] {
                (void)launch_gdp(c, d, dd.bufs(), ck->launch, nullptr, scr.p, scr.bytes); }, 20);
            std::printf("  gdp_chunk   heads %2d  prefill M=%4d (one sequence)  fused %9.1f us  split %9.1f us"
                        "  (%.2f us a token, scratch %.1f MB)\n", H, M, uf, us, us / M, scr.bytes / 1e6);
        }
        for (int N : { 1, 8, 32 }) {
            Case c{ "perf", false, std::vector<int>(N, 1) };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            const float us = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), uk->launch); }, 20);
            std::printf("  gdp_update  heads %2d  decode M=1 x %2d sequences (verify)   %9.1f us\n", H, N, us);
        }
        /* A speculative verify: four rows a sequence (MTP depth 3). */
        for (int N : { 1, 2 }) {
            Case c{ "perf", false, std::vector<int>(N, 4) };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            const float us = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), uk->launch); }, 20);
            std::printf("  gdp_update  heads %2d  verify M=4 x %2d sequences            %9.1f us\n", H, N, us);
        }
    }
    /* The rest of the mixer: the conv and the output gate, against the libgeneric rows that
     * served them before (ple_conv_bf16; act_mul_bf16 -> rmsnorm_bf16 -> mul_weight_bf16). */
    const RadKernelInfo* cv_new = r4d.row("ple_conv_w4_bf16");
    const RadKernelInfo* cv_old = r4d.row("ple_conv_bf16");
    const RadKernelInfo* on_new = r4d.row("gdp_o_norm_bf16");
    const RadKernelInfo* am = r4d.row("act_mul_bf16");
    const RadKernelInfo* rn = r4d.row("rmsnorm_bf16");
    const RadKernelInfo* mw = r4d.row("mul_weight_bf16");
    if (cv_new && cv_old && on_new && am && rn && mw) {
        std::printf("  the mixer's conv and output gate: libgeneric (before) -> libr4d (after)\n");
        for (int H : { 24, 12, 6 }) {
            const int n = 3, V = 64;
            const int conv = H * K + H * n * K + H * n * V, zd = H * V, inw = conv + zd;
            struct P { const char* what; std::vector<int> len; int mode; };
            const P shapes[] = { { "decode 1 seq", { 1 }, 1 }, { "decode 2 seqs", { 1, 1 }, 1 },
                                 { "verify 1 x 4 rows", { 4 }, 1 }, { "verify 2 x 4 rows", { 4, 4 }, 1 }, { "prefill 512", { 512 }, 0 },
                                 { "prefill 2048", { 2048 }, 0 } };
            for (const P& sh : shapes) {
                ConvCase cc{ sh.what, sh.len, sh.mode, std::vector<int>(sh.len.size(), 1) };
                const int N = (int)sh.len.size();
                std::vector<int32_t> cu(N + 1, 0);
                for (int s = 0; s < N; ++s) cu[s + 1] = cu[s] + sh.len[s];
                const int T = cu[N], slots = N, SL = 6;
                std::vector<uint16_t> in((size_t)T * inw), core((size_t)T * zd);
                for (auto& x : in) x = bf(nrm());
                for (auto& x : core) x = bf(nrm());
                std::vector<int32_t> cidx(N), hinit(N, 1), nacc(N, 1);
                for (int s = 0; s < N; ++s) cidx[s] = s;
                std::vector<float> gain(zd, 1.0f);
                Device<uint16_t> din(in), dw(std::vector<uint16_t>((size_t)conv * 4, bf(0.25f))),
                    dst(std::vector<uint16_t>((size_t)slots * conv * SL, 0)),
                    dy(std::vector<uint16_t>((size_t)T * conv, 0)), dc(core),
                    dz(std::vector<uint16_t>((size_t)T * zd, 0));
                Device<int32_t> dcu(cu), dci(cidx), dhi(hinit), dna(nacc);
                Device<float> dg(gain);
                auto conv_us = [&](const RadKernelInfo* k) {
                    return 1e3f * time_ms([&] {
                        (void)run_conv(k->launch, cc, T, N, conv, inw, slots, SL, din.p, dw.p, dst.p,
                                       dcu.p, nullptr, dci.p, dhi.p, dna.p, dy.p); }, 50);
                };
                const float c_old = conv_us(cv_old), c_new = conv_us(cv_new);
                const float g_new = 1e3f * time_ms([&] {
                    (void)run_o_norm(on_new->launch, T, H, V, inw, din.p + conv, dc.p, dg.p, dz.p); }, 50);
                /* The chain: act_mul into dz, the gainless norm over head_v rows in place, the gain. */
                RadTensor t1[3] = { tensor(din.p + conv, RAD_BF16, { T, zd }, { inw, 1 }),
                                    tensor(dc.p, RAD_BF16, { T, zd }), tensor(dz.p, RAD_BF16, { T, zd }) };
                Params P1; P1.i("M", T); P1.i("n", zd); P1.s("act", "silu"); P1.s("dtype", "bf16");
                RadArgs a1{}; a1.t = t1; a1.n_t = 3; a1.p = P1.p.data(); a1.n_p = (int)P1.p.size();
                RadTensor t2[3] = { tensor(dz.p, RAD_BF16, { (int64_t)T * H, V }), RadTensor{},
                                    tensor(dz.p, RAD_BF16, { (int64_t)T * H, V }) };
                Params P2; P2.i("M", (int64_t)T * H); P2.i("n", V); P2.f("eps", 1e-5); P2.s("dtype", "bf16");
                RadArgs a2{}; a2.t = t2; a2.n_t = 3; a2.p = P2.p.data(); a2.n_p = (int)P2.p.size();
                RadTensor t3[3] = { tensor(dz.p, RAD_BF16, { T, zd }), tensor(dg.p, RAD_F32, { zd }),
                                    tensor(dz.p, RAD_BF16, { T, zd }) };
                Params P3; P3.i("M", T); P3.i("n", zd); P3.s("dtype", "bf16");
                RadArgs a3{}; a3.t = t3; a3.n_t = 3; a3.p = P3.p.data(); a3.n_p = (int)P3.p.size();
                const float g_old = 1e3f * time_ms([&] {
                    (void)am->launch(&a1, nullptr); (void)rn->launch(&a2, nullptr);
                    (void)mw->launch(&a3, nullptr); }, 50);
                std::printf("    heads %2d %-18s conv %7.1f -> %7.1f us   gate (3 ops) %7.1f -> %7.1f us"
                            "   mixer total %7.1f -> %7.1f us\n", H, sh.what, c_old, c_new, g_old,
                            g_new, c_old + g_old, c_new + g_new);
            }
        }
    }
    /* libr4d's gated delta net chunk scan over the same expanded-step count (3 x M steps), for
     * scale: its value head is 128 wide where GDP's is 64, and it takes A from gdn_kkt_solve. */
    const RadKernelInfo* gk = r4d.row("gdn_chunk_scan_k128_v128_c64_bf16");
    if (gk) {
        for (int M : { 512, 2048 }) {
            const int T = 3 * M, H = 24;
            std::vector<uint16_t> q((size_t)T * H * K), A((size_t)T * H * 64, bf(0.01f)), vv((size_t)T * H * 128);
            for (auto& x : q) x = bf(0.1f * nrm());
            for (auto& x : vv) x = bf(nrm());
            std::vector<float> g((size_t)T * H, -0.01f), be((size_t)T * H, 0.5f), st((size_t)H * 128 * K, 0.f);
            std::vector<int32_t> cu = { 0, T }, sidx = { 0 };
            Device<uint16_t> dq(q), dA(A), dv(vv), dout(std::vector<uint16_t>((size_t)T * H * 128));
            Device<float> dg(g), db(be), dst(st);
            Device<int32_t> dcu(cu), dsi(sidx);
            RadTensor t[11] = {
                tensor(dq.p, RAD_BF16, { T, H, K }), tensor(dq.p, RAD_BF16, { T, H, K }),
                tensor(dv.p, RAD_BF16, { T, H, 128 }), tensor(dA.p, RAD_BF16, { T, H, 64 }),
                tensor(dg.p, RAD_F32, { T, H }), tensor(db.p, RAD_F32, { T, H }),
                tensor(dst.p, RAD_F32, { 1, H, 128, K }), tensor(dcu.p, RAD_I32, { 2 }),
                tensor(dout.p, RAD_BF16, { T, H, 128 }), tensor(dst.p, RAD_F32, { 1, H, 128, K }),
                tensor(dsi.p, RAD_I32, { 1, 1 }) };
            Params P;
            P.i("M", T); P.i("head_k", K); P.i("head_v", 128); P.i("chunk", 64); P.f("scale", 0.088);
            RadArgs a{};
            a.t = t; a.n_t = 11; a.p = P.p.data(); a.n_p = (int)P.p.size();
            const float us = 1e3f * time_ms([&] { (void)gk->launch(&a, nullptr); }, 20);
            std::printf("  gdn_chunk_scan (reference) heads 24, V 128, %5d steps (= 3 x %4d)  %9.1f us\n",
                        T, M, us);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr4d.so libref.so [--perf]\n", argv[0]);
        return 2;
    }
    const bool want_perf = argc > 3 && !std::strcmp(argv[3], "--perf");
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;

    std::printf("gdp_chunk / gdp_update against libref (o: bf16 output, state: f32 slots):\n");
    std::vector<Case> cases;
    /* prefill (gdp_chunk) */
    cases.push_back({ "chunk: one sequence of 512 tokens, 24 heads", true, { 512 } });
    cases.push_back({ "chunk: one sequence of 2048 tokens, 24 heads", true, { 2048 } });
    {
        Case c{ "chunk: ragged 1, 21, 22, 300, 7 tokens; cold, dead and warm", true, { 1, 21, 22, 300, 7 } };
        c.init = { 1, 0, 1, 1, 0 };
        c.dead = 3;
        cases.push_back(c);
    }
    { Case c{ "chunk: 12 heads (TP2), 3 sequences of 100, 64 and 333", true, { 100, 64, 333 } }; c.H = 12; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash), 200 tokens", true, { 200 } }; c.H = 40; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash, lower_bound -20), 200 tokens", true, { 200 } }; c.H = 40; c.lower_bound = -20.0; cases.push_back(c); }
    { Case c{ "chunk: householder 2, head_v 32, 4 heads, 257 tokens", true, { 257 } }; c.H = 4; c.V = 32; c.n = 2; cases.push_back(c); }
    { Case c{ "chunk: householder 4, head_v 128, 3 heads, 130 tokens", true, { 130 } }; c.H = 3; c.V = 128; c.n = 4; cases.push_back(c); }
    { Case c{ "chunk: `chunk` 16 requested (blocks of 64 served), 150 tokens", true, { 150 } }; c.chunk_param = 16; cases.push_back(c); }
    { Case c{ "chunk: no edge inputs, 24 heads, 1000 tokens", true, { 1000 } }; c.edges = false; cases.push_back(c); }
    /* decode and verify (gdp_update) */
    cases.push_back({ "update: decode, 1 sequence, 24 heads", false, { 1 } });
    { Case c{ "update: decode, 32 sequences, 24 heads, one cold, one dead", false, std::vector<int>(32, 1) };
      c.init = std::vector<int>(32, 1); c.init[5] = 0; c.dead = 9; cases.push_back(c); }
    { Case c{ "update: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 3, 4, 2 } };
      c.H = 12; c.width = 4; c.accepted = { 1, 2, 4, 3 }; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash), decode 8 sequences", false, std::vector<int>(8, 1) }; c.H = 40; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash, lower_bound -20), verify 4 candidates", false, { 4, 3 } };
      c.H = 40; c.width = 4; c.accepted = { 2, 1 }; c.lower_bound = -20.0; cases.push_back(c); }
    { Case c{ "update: householder 1, head_v 128, 2 heads", false, { 1, 1 } }; c.H = 2; c.V = 128; c.n = 1; cases.push_back(c); }
    for (const Case& c : cases) check_case(c, r4d, ref, false);
    /* gdp_update's prefill mode: a sequential run of tokens, column 0 read and written once. */
    { Case c{ "update: prefill mode, 2 sequences of 37 and 90 tokens", false, { 37, 90 } };
      check_case(c, r4d, ref, true); }
    { Case c{ "chunk vs update, 24 heads, 700 tokens", false, { 700 } }; check_chunk_vs_update(c, r4d); }
    { Case c{ "chunk vs update, 40 heads (Flash, lower_bound -20), 257 tokens", false, { 257 } };
      c.H = 40; c.lower_bound = -20.0; check_chunk_vs_update(c, r4d); }

    std::printf("\ngdp_update state_form anchor (verify chains; libr4d vs libref, and vs a one-token decode):\n");
    /* One sequence, depth-3 windows (4 rows), every num_accepted 1..4, runs of rejections and of
     * full acceptances. */
    check_anchor_chain(r4d, ref, "anchor: 1 seq, 4-row windows, accepted 1,2,3,4,4,1,1,3", 24, 64, 3,
                       { { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 }, { 4 } },
                       { { 1 }, { 1 }, { 2 }, { 3 }, { 4 }, { 4 }, { 1 }, { 1 } });
    /* Ragged: every sequence its own window and acceptance a step; a cold start and a dead one. */
    check_anchor_chain(r4d, ref, "anchor: 5 ragged seqs (TP2 heads), cold + dead, 6 steps", 12, 64, 3,
                       { { 4, 1, 3, 2, 4 }, { 2, 4, 1, 4, 3 }, { 4, 2, 4, 1, 1 }, { 1, 1, 2, 4, 4 },
                         { 3, 4, 4, 2, 1 }, { 4, 3, 1, 1, 2 } },
                       { { 1, 1, 1, 1, 1 }, { 4, 1, 3, 2, 4 }, { 1, 4, 1, 3, 2 }, { 3, 2, 4, 1, 1 },
                         { 1, 1, 2, 4, 3 }, { 3, 4, 1, 2, 1 } },
                       { 1 }, 3);
    /* TP4's six heads; the widest window the layout holds (8 rows at householder 3). */
    check_anchor_chain(r4d, ref, "anchor: TP4 6 heads, windows up to 8 rows (tmax)", 6, 64, 3,
                       { { 8, 5 }, { 8, 8 }, { 2, 8 }, { 8, 1 } },
                       { { 1, 1 }, { 8, 2 }, { 5, 8 }, { 2, 1 } });
    /* Other geometries the row serves: householder 2 at head_v 32 (one group), 4 at head_v 128. */
    check_anchor_chain(r4d, ref, "anchor: householder 2, head_v 32, 4 heads", 4, 32, 2,
                       { { 4, 3 }, { 4, 4 }, { 4, 2 } }, { { 1, 1 }, { 2, 3 }, { 4, 1 } });
    check_anchor_chain(r4d, ref, "anchor: householder 4, head_v 128, 3 heads", 3, 128, 4,
                       { { 4 }, { 4 }, { 4 }, { 4 } }, { { 1 }, { 3 }, { 1 }, { 4 } });
    check_anchor_prefill(r4d, ref);

    std::printf("\nthe rest of the mixer (libr4d's ple_conv_w4 and gdp_o_norm) against libref:\n");
    check_mixer_ops(r4d, ref, 24);
    check_mixer_ops(r4d, ref, 12);
    check_mixer_ops(r4d, ref, 4, 32);
    check_mixer_ops(r4d, ref, 2, 128);
    check_mixer_ops(r4d, ref, 3, 48);

    if (want_perf) perf(r4d);
    std::printf("\ngdp device test: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
