/* rad_block_wide_resid.h -- NemoChonk's wide ("shortcut") residual: three copies of the hidden
 * state in one packed row, read through learned per-stream gains and written back with retention
 * (nemochonk-ref spec/skeleton.md §3; vLLM's mistral_large5 wide_residual.py is the reference).
 *
 *   state    S = [S_0 | S_1 | S_2]               [T, 3 n], stream k at columns [k n, (k+1) n),
 *                                                bf16 (the release sets no residual_in_fp32)
 *   enter    S_k = e                             the embedding copied into every stream (hc_enter)
 *   read     x = RMSNorm(sum_k sigmoid(r_k) S_k; g)        wres_read, then the port's norm
 *   write    S_k = (1 - m sigmoid(-rho_k)) S_k + 2 sigmoid(w_k) U      wres_write, in place
 *   readout  h = RMSNorm(sum_k sigmoid(r_out,k) S_k; norm)  the final read port and norm
 *
 * The read gains are independent sigmoids (not a softmax, not normalised). Every coefficient is a
 * constant of the layer, so the ops take the logits as weights and compute the gains themselves
 * (libref/ref_wres.cpp holds the rounding rules). m is `max_forget` (0.1); U is the branch output,
 * the same for every stream.
 *
 * A port's norm reads the read's bf16-rounded output, as in the reference (the read rounds once,
 * then the norm reads it). On the bf16 trunk a junction -- the write closing one block and the
 * reads opening the next -- is one fused op (WideJunction); on an int8 trunk the norms are
 * NormQuant ops, which also write the codes the next linear reads. Every rank holds the whole
 * stream and runs the ports redundantly. The branch outputs a write takes are summed over the ranks
 * before it, so the streams stay identical across ranks: by the block that made them, or, where
 * the write names the branch it must sum (WideWrite::red), by the junction, as one fused kernel
 * with the write and the reads where a device library serves ar_wres_write_read_rmsnorm (two
 * ranks), else as an all_reduce in front.
 *
 * Who reads where (skeleton.md §3.5): a mixer reads through `attention_connection.reader` and
 * `attention_norm` and writes through `attention_connection.writer`; a dense FFN or the shortcut
 * MoE's shared expert reads through `ffn_connection.reader` and `ffn_norm` after the mixer's write;
 * the shortcut MoE's routed arm reads the BLOCK INPUT (before the mixer writes) through
 * `shortcut_moe_reader` and `shortcut_moe_pre_norm`, which has no write port of its own: the
 * routed and shared outputs are summed (in bf16) and written once through `ffn_connection.writer`
 * (wres_write's optional `u2`).
 *
 * Rounding against the reference's torch path: the norm here is Radiance's `rmsnorm` (one rounding
 * of x * rsqrt * g) where torch's RMSNorm rounds x * rsqrt to bf16 before the gain; a one-ulp class
 * difference. The ops follow the torch path elsewhere (ref_wres.cpp). */
#ifndef RAD_NEMOCHONK_WIDE_RESID_H
#define RAD_NEMOCHONK_WIDE_RESID_H

#include <arch/rad_linear.h>

#include <cmath>
#include <vector>

namespace rad {
namespace arch {

struct WideResid {
    struct Config {
        int64_t streams    = 3;     /* residual.wide_residual.num_residuals */
        double  max_forget = 0.1;   /* residual.wide_residual.retention.max_forget */
    };
    static bool config_ok(const Config& c) {
        return c.streams >= 1 && c.streams <= 8 && std::isfinite(c.max_forget) &&
               c.max_forget >= 0.0 && c.max_forget <= 1.0;
    }
};

/* The stream's first value: `streams` copies of the embedding (hc_enter). */
struct WideEnter {
    rad_op op = 0;
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, rad_buf e, rad_buf S) {
        if (!WideResid::config_ok(c) || !e || !S) return RAD_E_INVAL;
        /* hc_enter takes hc > 1; one stream is a plain copy. */
        if (c.streams == 1) {
            op = cast_op(b, g.max_tok, g.n_embd, "bf16", "bf16", e, S);
        } else {
            op = rw(b, RAD_OP(b, "hc_enter",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_INT("hc", c.streams), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { e }, { S });
        }
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, rad_buf e, rad_buf S, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(e, T), brows(S, T));
    }
};

/* One read port and its RMSNorm: `x` (an ActQ, so the next linear's codes are written too) from
 * the streams. `rd` is the read's bf16 output, a scratch every port may share: each port's norm
 * consumes it before the next port writes it. A port is declared in two steps: its weights
 * (declare), then -- by the WideJunction that issues it -- either its own two ops (declare_ops) or
 * its part of the junction's fused op. */
struct WideRead {
    struct Src {
        const char* logit = nullptr;   /* checkpoint: `...reader.read_logit` [streams] */
        const char* gain  = nullptr;   /* checkpoint: the port's RMSNorm weight [n] */
    };
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0;
    NormQuant  norm{};
    rad_buf    S = 0, rd = 0;
    ActQ       out{};

    /* `name` is the declared stem ("blk.3.attn_read"); the logit is declared `<name>.logit` and
     * the gain `<name>_norm.weight`. */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf streams, rad_buf scratch,
                const ActQ& o) {
        cfg = c;
        S = streams;
        rd = scratch;
        out = o;
        if (!WideResid::config_ok(c) || !name || !src.logit || !src.gain || !S || !rd || !out.x)
            return RAD_E_INVAL;
        const char* ln = nm.f("%s.logit", name);
        const char* gn = nm.f("%s_norm.weight", name);
        RAD_ARCH_TRY(map_copy(b, ln, src.logit));
        RAD_ARCH_TRY(map_copy(b, gn, src.gain));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_layer(layer));
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_layer(layer));
        return logit && gain ? RAD_OK : RAD_E_INVAL;
    }
    /* The junction can fuse this port: its norm writes a bf16 plane alone, with no `1 + w`. */
    bool fusable(const Geom& g) const { return !out.cq() && !out.cs() && g.wadd == 0.0f; }
    bool fusable_hq8(const Geom& g) const {
        return out.q8_fed && out.q8_rot && out.q8 && out.s8 &&
               (out.g8 == 128 || out.g8 == 256) && g.n_embd % out.g8 == 0 && g.wadd == 0.0f;
    }
    rad_buf y() const { return out.x; }
    int declare_ops(RadBuilder* b, const Geom& g) {
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", cfg.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        if (!op_read) return RAD_E_INVAL;
        return norm.declare(b, g, gain, rd, out, g.n_embd);
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        norm.step(c, T);
    }
};

/* One write port with retention: S_k = gamma_k S_k + beta_k U, U = u (+ u2). Weights by declare,
 * the op (when not fused into a junction) by declare_ops. */
struct WideWrite {
    struct Src {
        const char* write_logit     = nullptr;   /* `...writer.write_logit` [streams] */
        const char* retention_logit = nullptr;   /* `...writer.discount.retention_logit` */
    };
    WideResid::Config cfg{};
    rad_weight wl = 0, rl = 0;
    rad_op     op = 0;
    rad_buf    S = 0, u = 0, u2 = 0;
    /* `u` or `u2` when it is still this rank's partial and the junction sums it over the ranks
     * (the producing block's reduction off); 0 when both are already summed. Set after declare. */
    rad_buf    red = 0;
    /* Steps of at most this many rows bring `red` already summed: its producer reduced it with a
     * message of its own (NemoChonkMoe's all_reduce2). Set after declare, before the junction. */
    int64_t    red_done = 0;

    /* `u2` 0 for a plain branch; the shortcut MoE passes its shared expert's output there. */
    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c, int layer,
                const char* name, const Src& src, rad_buf branch, rad_buf branch2,
                rad_buf streams) {
        (void)g;
        cfg = c;
        S = streams;
        u = branch;
        u2 = branch2;
        if (!WideResid::config_ok(c) || !name || !src.write_logit || !src.retention_logit || !S ||
            !u || u == S || u2 == S)
            return RAD_E_INVAL;
        const char* wn = nm.f("%s.write_logit", name);
        const char* rn = nm.f("%s.retention_logit", name);
        RAD_ARCH_TRY(map_copy(b, wn, src.write_logit));
        RAD_ARCH_TRY(map_copy(b, rn, src.retention_logit));
        wl = decl_w(b, wn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        rl = decl_w(b, rn, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                    grp_layer(layer));
        return wl && rl ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        const RadParam ps[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_INT("streams", cfg.streams),
                                RAD_F64("max_forget", cfg.max_forget), RAD_STR("dtype", "bf16") };
        const rad_weight ws[] = { wl, rl };
        op = rad_decl_op(b, "wres_write", ps, (int)(sizeof ps / sizeof ps[0]), ws, 2);
        if (u2) op = rw(b, op, { u, u2, S }, { S });
        else    op = rw(b, op, { u, S }, { S });
        return op ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op, T, brows(u, T), u2 ? brows(u2, T) : RAD_NONE, RAD_W(wl), RAD_W(rl),
                    brows(S, T));
    }
};

/* The final read port and the model's norm, into the plain bf16 plane the head gathers from. */
struct WideReadout {
    WideResid::Config cfg{};
    rad_weight logit = 0, gain = 0;
    rad_op     op_read = 0, op_norm = 0;
    rad_buf    S = 0, rd = 0, out = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, const WideResid::Config& c,
                const char* logit_src, const char* gain_src, rad_buf streams, rad_buf scratch,
                rad_buf hidden) {
        cfg = c;
        S = streams;
        rd = scratch;
        out = hidden;
        if (!WideResid::config_ok(c) || !logit_src || !gain_src || !S || !rd || !out)
            return RAD_E_INVAL;
        const char* ln = nm.f("output_read.logit");
        const char* gn = nm.f("output_norm.weight");
        RAD_ARCH_TRY(map_copy(b, ln, logit_src));
        RAD_ARCH_TRY(map_copy(b, gn, gain_src));
        logit = decl_w(b, ln, RAD_F32, { c.streams }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        gain = decl_w(b, gn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_model());
        return logit && gain ? RAD_OK : RAD_E_INVAL;
    }
    int declare_ops(RadBuilder* b, const Geom& g) {
        op_read = rw(b, RAD_OP(b, "wres_read",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_INT("streams", cfg.streams),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(logit)),
                     { S }, { rd });
        op_norm = rmsnorm_op(b, g.max_tok, g.n_embd, g.eps, gain, rd, out);
        return op_read && op_norm ? RAD_OK : RAD_E_INVAL;
    }
    void step(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_read, T, brows(S, T), RAD_W(logit), brows(rd, T));
        RAD_ISSUE_N(c, op_norm, T, brows(rd, T), RAD_W(gain), brows(out, T));
    }
};

/* A junction of the residual: the write that closes one block (or none, after the embedding)
 * and the read port(s) that open the next -- a block's mixer read, with the shortcut MoE's routed
 * read beside it, the FFN's read, or the final readout. When every port's norm writes a plain
 * bf16 plane (the bf16 trunk) it is one `wres_write_read_rmsnorm`: the streams are read once,
 * not once for the write and once a port, and five launches become one. Otherwise (an int8 trunk,
 * whose norms also write the next linear's codes) the parts' own ops, in the same order. The two
 * differ only in the order of the norm's sum of squares (ref_wres.cpp). */
struct WideJunction {
    const WideWrite*   w = nullptr;
    const WideRead*    r[2] = {};
    const WideReadout* ro = nullptr;
    Geom   gm{};
    rad_op op = 0;       /* the fused form, or 0 */
    rad_op op_red = 0;   /* the all_reduce of the write's `red` in front, or 0 */
    rad_op op_arw = 0;   /* ar_wres_write_read_rmsnorm[_had_quant_i8g]: reduction + fused form */
    rad_buf red = 0, red2 = 0;   /* the summed branch, and the write's other one (or 0) */
    int64_t red_done = 0;        /* WideWrite::red_done */
    int64_t n_embd = 0, arw_rows = 0, q_group = 0;
    bool    hq8 = false;

    bool takes_arw(int64_t T) const {
        if (!op_arw || T < 1 || T > arw_rows || T <= red_done) return false;
        if (gm.world == 2) return ar_wire_is_exact(gm, T);
        if (gm.world == 4) return gm.wire_exact || T * n_embd * 2 < gm.wire_min_bytes;
        return false;
    }

    /* `rd1` with `rd0` only; `out` (the readout) alone. Declared where step() issues it. */
    int declare(RadBuilder* b, const Geom& g, const WideResid::Config& c, WideWrite* wr,
                WideRead* rd0, WideRead* rd1, WideReadout* out) {
        w = wr;
        r[0] = rd0;
        r[1] = rd1;
        ro = out;
        gm = g;
        op = op_red = op_arw = 0;
        arw_rows = q_group = 0;
        hq8 = false;
        if ((rd0 != nullptr) == (out != nullptr) || (rd1 && !rd0)) return RAD_E_INVAL;
        n_embd = g.n_embd;
        red = wr && g.world > 1 ? wr->red : 0;
        if (red && red != wr->u && red != wr->u2) return RAD_E_INVAL;
        red2 = !red ? 0 : red == wr->u ? wr->u2 : wr->u;
        red_done = red ? wr->red_done : 0;
        const bool fuse = (!rd0 || rd0->fusable(g)) && (!rd1 || rd1->fusable(g)) &&
                          (!out || g.wadd == 0.0f);
        const bool fuse_q8 = !fuse && rd0 && !out && rd0->fusable_hq8(g) &&
                             (!rd1 || (rd1->fusable_hq8(g) && rd1->out.g8 == rd0->out.g8)) &&
                             rad_op_declared(b, "wres_write_read_rmsnorm_had_quant_i8g");
        if (!fuse && !fuse_q8) {
            if (red) {
                op_red = decl_all_reduce(b, g, red);
                if (!op_red) return RAD_E_INVAL;
            }
            if (wr) RAD_ARCH_TRY(wr->declare_ops(b, g));
            if (rd0) RAD_ARCH_TRY(rd0->declare_ops(b, g));
            if (rd1) RAD_ARCH_TRY(rd1->declare_ops(b, g));
            if (out) RAD_ARCH_TRY(out->declare_ops(b, g));
            return RAD_OK;
        }
        hq8 = fuse_q8;
        q_group = hq8 ? rd0->out.g8 : 0;
        const char* op_name = hq8 ? "wres_write_read_rmsnorm_had_quant_i8g"
                                  : "wres_write_read_rmsnorm";
        const char* arw_name = hq8 ? "ar_wres_write_read_rmsnorm_had_quant_i8g"
                                   : "ar_wres_write_read_rmsnorm";
        const rad_buf S = rd0 ? rd0->S : out->S;
        std::vector<RadParam> ps = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_INT("streams", c.streams), RAD_F64("eps", g.eps),
                                     RAD_STR("dtype", "bf16") };
        if (hq8) ps.push_back(RAD_INT("group", q_group));
        if (wr) ps.push_back(RAD_F64("max_forget", c.max_forget));
        std::vector<rad_weight> ws;
        if (wr) { ws.push_back(wr->wl); ws.push_back(wr->rl); }
        if (rd0) { ws.push_back(rd0->logit); ws.push_back(rd0->gain); }
        else     { ws.push_back(out->logit); ws.push_back(out->gain); }
        if (rd1) { ws.push_back(rd1->logit); ws.push_back(rd1->gain); }
        auto push_port_outs = [&](std::vector<rad_buf>& outs) {
            outs.push_back(rd0 ? rd0->y() : out->out);
            if (hq8) { outs.push_back(rd0->out.q8); outs.push_back(rd0->out.s8); }
            if (rd1) {
                outs.push_back(rd1->y());
                if (hq8) { outs.push_back(rd1->out.q8); outs.push_back(rd1->out.s8); }
            }
        };

        /* The reduction folded in, where a device library serves it (two or four ranks): x = the
         * summed branch in u's place, the other branch (replicated) in u2's. */
        if (red && !red_done && (g.world == 2 || g.world == 4) && rad_op_declared(b, arw_name)) {
            const int64_t cap = g.world == 2
                ? g.max_tok
                : std::min<int64_t>(g.max_tok, std::max<int64_t>(ar_wide_write_rows(g), 64));
            std::vector<RadParam> pa = ps;
            pa[0] = RAD_RANGE("M", 1, cap);
            pa.push_back(RAD_INT("world_size", g.world));
            op_arw = rad_decl_op_optional(b, arw_name, pa.data(), (int)pa.size(), ws.data(),
                                          (int)ws.size());
            if (op_arw) {
                arw_rows = cap;
                std::vector<rad_buf> in = { red }, outs = { red, S };
                if (red2) in.push_back(red2);
                in.push_back(S);
                push_port_outs(outs);
                rad_op_reads(b, op_arw, in.data(), (int)in.size());
                rad_op_writes(b, op_arw, outs.data(), (int)outs.size());
                if (g.world == 2 && g.wire_exact && cap == g.max_tok) return RAD_OK;
            }
        }
        if (red) {
            op_red = decl_all_reduce(b, g, red);
            if (!op_red) return RAD_E_INVAL;
        }
        op = rad_decl_op(b, op_name, ps.data(), (int)ps.size(), ws.data(), (int)ws.size());
        std::vector<rad_buf> in, outs;
        if (wr) { in.push_back(wr->u); if (wr->u2) in.push_back(wr->u2); }
        in.push_back(S);
        if (wr) outs.push_back(S);
        push_port_outs(outs);
        if (!op) return RAD_E_INVAL;
        rad_op_reads(b, op, in.data(), (int)in.size());
        rad_op_writes(b, op, outs.data(), (int)outs.size());
        return RAD_OK;
    }
    void step(RadCtx* c, int64_t T) const {
        if (takes_arw(T)) {
            const rad_buf S = r[0] ? r[0]->S : ro->S;
            const rad_buf y0 = r[0] ? r[0]->y() : ro->out;
            if (hq8) {
                RAD_ISSUE_N(c, op_arw, T, brows(red, T), red2 ? brows(red2, T) : RAD_NONE,
                            RAD_W(w->wl), RAD_W(w->rl), brows(S, T),
                            RAD_W(r[0]->logit), RAD_W(r[0]->gain), brows(y0, T),
                            brows(r[0]->out.q8, T), brows(r[0]->out.s8, T),
                            r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE,
                            r[1] ? brows(r[1]->out.q8, T) : RAD_NONE,
                            r[1] ? brows(r[1]->out.s8, T) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, op_arw, T, brows(red, T), red2 ? brows(red2, T) : RAD_NONE,
                            RAD_W(w->wl), RAD_W(w->rl), brows(S, T),
                            RAD_W(r[0] ? r[0]->logit : ro->logit),
                            RAD_W(r[0] ? r[0]->gain : ro->gain),
                            brows(y0, T), r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                            r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                            r[1] ? brows(r[1]->y(), T) : RAD_NONE);
            }
            return;
        }
        if (op_red && T > red_done) RAD_ISSUE_N(c, op_red, T * n_embd, brows(red, T), RAD_NONE);
        if (!op) {
            if (w) w->step(c, T);
            if (r[0]) r[0]->step(c, T);
            if (r[1]) r[1]->step(c, T);
            if (ro) ro->step(c, T);
            return;
        }
        const rad_buf S = r[0] ? r[0]->S : ro->S;
        const rad_buf y0 = r[0] ? r[0]->y() : ro->out;
        if (hq8) {
            RAD_ISSUE_N(c, op, T, w ? brows(w->u, T) : RAD_NONE,
                        w && w->u2 ? brows(w->u2, T) : RAD_NONE, w ? RAD_W(w->wl) : RAD_NONE,
                        w ? RAD_W(w->rl) : RAD_NONE, brows(S, T),
                        RAD_W(r[0]->logit), RAD_W(r[0]->gain), brows(y0, T),
                        brows(r[0]->out.q8, T), brows(r[0]->out.s8, T),
                        r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                        r[1] ? RAD_W(r[1]->gain) : RAD_NONE,
                        r[1] ? brows(r[1]->y(), T) : RAD_NONE,
                        r[1] ? brows(r[1]->out.q8, T) : RAD_NONE,
                        r[1] ? brows(r[1]->out.s8, T) : RAD_NONE);
            return;
        }
        RAD_ISSUE_N(c, op, T, w ? brows(w->u, T) : RAD_NONE,
                    w && w->u2 ? brows(w->u2, T) : RAD_NONE, w ? RAD_W(w->wl) : RAD_NONE,
                    w ? RAD_W(w->rl) : RAD_NONE, brows(S, T),
                    RAD_W(r[0] ? r[0]->logit : ro->logit), RAD_W(r[0] ? r[0]->gain : ro->gain),
                    brows(y0, T), r[1] ? RAD_W(r[1]->logit) : RAD_NONE,
                    r[1] ? RAD_W(r[1]->gain) : RAD_NONE, r[1] ? brows(r[1]->y(), T) : RAD_NONE);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_NEMOCHONK_WIDE_RESID_H */
