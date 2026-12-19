/* rad_block_latent_moe.h -- NemoChonk-Nano's feed-forward sublayers: the latent shortcut MoE (`E`)
 * and the dense clamped-relu^2 FFN (`-`). The arch plugin (mistrallarge5.cpp) owns the wide residual
 * around them: it writes the two normed inputs and consumes the update(s).
 *
 * Ground truth is nemochonk-ref's verified spec, moe.md (cited as §n below), which reads Mistral's
 * vLLM fork (`ML5/` = vllm/models/mistral/mistral_large5/nvidia/).
 *
 *   NemoChonkMoe (`E`, §4), in issue order: the shared expert, then the routed arm
 *     in         -> shared_experts.w1 -> relu2_clamped (c = 16, f32, one rounding, §3/§4.4)
 *                -> shared_experts.w2                                                -> sout
 *     shortcut.x -> gemm_nt_f32 (gate, BF16 -> F32) -> router_sigmoid_topk          -> ids, ew
 *                   (router_biases F32 for selection only, unbiased sigmoid weights renormalised,
 *                    x routed_scale 3.16; MoeQ's sigmoid router over Config::router_k, §4.2)
 *     shortcut   -> routed_expert_down_proj (hidden -> latent 768, BF16 linear, §6.3) -> lat.x
 *                -> quant_act_fp8 32/ue8m0 (MXFP8 activation, §4.3, §6.2)
 *                -> MoeQ: scatter, MXFP4 w1 (moe_gemm_q mxfp4a8, a_group 32), relu2_clamped
 *                   (c = 16, bf16-rounded clamp: the routed reference, §3), quant 32/ue8m0, MXFP4
 *                   w2, gather (weight after GEMM2, f32 sum, one bf16 rounding) into lat.x;
 *                   at world > 1 the all-reduce of that latent partial (MoeQ's own collective;
 *                   at three ranks and more, on decode and verify steps, one all_reduce2 of it
 *                   and the shared expert's partial `sout` instead)
 *                -> rmsnorm (routed_expert_norm, eps 1e-5, over the latent)          -> ln
 *                -> routed_expert_up_proj (latent -> hidden, BF16 linear)            -> out
 *     out += sout   (Config::combine; §4.5)
 *
 *   NemoChonkDense (`-`, §5)
 *     in -> ffn.ffn.w1 [12288, 3072] -> relu2_clamped (c = 16, f32) -> ffn.ffn.w2 -> out
 *
 * ============================== WHY THE REDUCTION SITS IN THE LATENT ==============================
 *
 * Nemotron-H's LatentMoe (arch/nemotronh) applies fc2 per rank to its partial latent sum and
 * all-reduces once over the hidden width. That is wrong here: routed_expert_norm is an RMSNorm
 * between the routed sum and the up projection, and a norm of a partial is not the partial of a
 * norm. The reference all-reduces the latent before the norm (ML5/moe.py:421-429), and so does this
 * block: the experts are expert-parallel (whole experts [expert_base, expert_base + n_expert) a
 * rank, the replicated router picking from all 512), MoeQ's gather writes the rank's partial latent
 * sum and its all-reduce (Config::no_reduce 0) sums it over the 768-wide row -- a quarter of the
 * hidden width. Everything after it (norm, up projection) and the router and down projection are
 * replicated, so the routed update is whole on every rank. The shared expert and the dense FFN
 * are tensor-parallel (NemoChonkRelu2Mlp: ff / world a rank, 2 GB a token of bf16 that every rank
 * read when they were replicated) and their output is all-reduced over the hidden width, in the
 * block or by the caller's junction. ERNIE-5.5's latent MoE (arch/ernie55) does the
 * same; this differs from it in the router (one sigmoid gate over a separate input), the ungated
 * clamped experts and a BF16 trunk.
 *
 * ============================== TWO INPUTS ==============================
 *
 * The router and the down projection read `shortcut`, the block-input streams read before the mixer
 * and normed by shortcut_moe_pre_norm; the shared expert reads `in`, the post-mixer FFN read normed
 * by ffn_norm (§4.1; ML5/moe.py:431-453 `router_input`/`down_proj_input` vs `ffn_input`). Both are
 * the caller's.
 *
 * ============================== PRECISION ==============================
 *
 * The routed experts stay byte-exact MXFP4 (E2M1 codes, an E8M0 per 32 of K, low nibble = even
 * element, §6.1) against per-32 E4M3 activations under E8M0 scales: the serving numerics of
 * ML5's SM100 kernel (§4.3), not training's (UNRESOLVED 5). Their activation pairs are declared at
 * an expert geometry with `w_bf16` off, whatever the trunk: a BF16 trunk still needs codes here.
 * The trunk linears are whatever the container holds (LinearQ): BF16 as stored for the native
 * recipe, where the reference serves an MXFP8 re-quantisation of them (§6.2, UNRESOLVED 2).
 *
 * Rounding choices (all rounding-level, recorded so a parity hunt knows where to look):
 *   - routing weight applied after GEMM2, as ML5 serves it; NS's training reference applies it
 *     before GEMM2 with a bf16 round (§4.3, UNRESOLVED 3);
 *   - router renormalisation adds 1e-20 to the sum (router_sigmoid_topk's); ML5 adds none (§7);
 *     a sum of ten sigmoids is never small enough for that to move a bit;
 *   - rmsnorm rounds once after the gain (the fused form); the native norm rounds before it
 *     (§3, UNRESOLVED 7);
 *   - the combine rounds routed + shared to bf16 (`add`, the torch fallback); the fused CUDA write
 *     keeps it f32 into the streams (§4.5). Config::combine 0 hands both to the caller instead.
 *
 * ============================== NAMES ==============================
 *
 *   checkpoint (`pre` = "layers.L", L the mixer's sublayer index, §2)
 *     pre.gate.weight [512, 3072] BF16           pre.router_biases [512] F32
 *     pre.routed_expert_down_proj.weight         pre.routed_expert_norm.weight
 *     pre.routed_expert_up_proj.weight           pre.experts.E.{w1,w2}.weight (+ .weight_scale)
 *     pre.shared_experts.{w1,w2}.weight          dense: pre.ffn.ffn.{w1,w2}.weight
 *   declared (`l` = the caller's layer number)
 *     blk.l.glm_router.{weight,correction}       blk.l.ffn_latent_in / ffn_latent_out
 *     blk.l.ffn_latent_norm.weight               blk.l.ffn_{gate_up,down}_exps.E (MoeQ's)
 *     blk.l.ffn_up_shexp / ffn_down_shexp        dense: blk.l.ffn_up / ffn_down
 *
 * What this header does not do: the wide-residual reads/writes, the MTP layer's use of it, and the
 * loader's import of `.weight_scale` (radiance_map.md §6 gap 4) -- the arch unit's and the
 * converter's. */
#ifndef RAD_BLOCK_NEMOCHONK_LATENT_MOE_H
#define RAD_BLOCK_NEMOCHONK_LATENT_MOE_H

#include <arch/rad_linear.h>
#include <arch/rad_block_moe_q.h>

#include <cmath>
#include <cstdio>

namespace rad {
namespace arch {

/* The released geometry (params.json, §1). The arch unit fills it from metadata; check() refuses a
 * geometry these blocks were not written for. */
struct NemoChonkFfnShape {
    int64_t embd = 3072;          /* dim */
    int64_t dense_ff = 12288;     /* hidden_dim, the `-` FFN's width */
    int64_t experts = 512;        /* moe.num_experts */
    int64_t top_k = 10;           /* moe.num_experts_per_tok */
    int64_t expert_ff = 4096;     /* moe.expert_hidden_dim */
    int64_t latent = 768;         /* moe.expert_latent_dim */
    int64_t shared_ff = 4096;     /* expert_hidden_dim * num_shared_experts (ML5/moe.py:374-381) */
    double  route_scale = 3.16;   /* moe.routed_scale, applied once by the router (§4.2) */
    double  clamp = 16.0;         /* squared_relu_tanh_clamp_scale (§3) */
    double  eps = 1e-5;           /* norm_eps, routed_expert_norm's (§3) */
    bool    router_bias_logit = false; /* moe.router_bias_space: false "score", true "logit" */

    int check() const {
        const bool ok = embd > 0 && dense_ff > 0 && experts >= 1 && experts <= 512 && top_k >= 1 &&
                        top_k <= experts && expert_ff > 0 && latent > 0 && shared_ff >= 0 &&
                        std::isfinite(route_scale) && route_scale > 0 && std::isfinite(clamp) &&
                        clamp > 0 && std::isfinite(eps) && eps > 0 &&
                        /* MXFP4 rows are K/2 bytes under an E8M0 a 32 of K, and the grouped GEMM
                         * takes K in 128s (moe_gemm_mxfp4a8): both expert K's. */
                        latent % 128 == 0 && expert_ff % 128 == 0 && embd % RAD_MX_GROUP == 0;
        if (!ok)
            fprintf(stderr, "radiance: mistrallarge5: feed-forward geometry (dim %lld, latent %lld, "
                            "expert ff %lld, %lld experts top-%lld, clamp %g) is not one these "
                            "blocks serve\n",
                    (long long)embd, (long long)latent, (long long)expert_ff, (long long)experts,
                    (long long)top_k, clamp);
        return ok ? RAD_OK : RAD_E_UNSUPPORTED;
    }
};

/* The routed experts' side of a geometry: their activation pairs and MoeQ are declared with codes
 * even on a BF16 trunk (see PRECISION). */
inline Geom mistrallarge5_expert_geom(const Geom& g, int64_t width) {
    Geom ge = g;
    ge.w_bf16 = false;
    ge.n_embd = width;
    return ge;
}

/* This rank's share of a clamped-relu^2 MLP's hidden width: up is row-sharded and down
 * column-sharded, so each rank holds ff / world of both and writes a partial `out`. The share must
 * be whole 128s (the int8 trunk's activation groups and the GEMMs' K tiles): 4096 and 12288 split
 * over 2 and 4 ranks. */
inline int mistrallarge5_ff_share(const Geom& g, int64_t ff, int64_t* share) {
    const int64_t w = g.world > 1 ? g.world : 1;
    if (ff <= 0 || ff % w || (w > 1 && (ff / w) % 128)) {
        fprintf(stderr, "radiance: mistrallarge5: a clamped-relu^2 MLP %lld wide does not split "
                        "into whole 128s over %lld ranks\n", (long long)ff, (long long)w);
        return RAD_E_UNSUPPORTED;
    }
    *share = ff / w;
    return RAD_OK;
}

/* One ungated clamped-relu^2 MLP: up [ff, embd] -> relu2_clamped (f32, one rounding: the
 * dense/shared-expert kernel, ML5/mlp.py:17-35, §3) -> down [embd, ff]. The shared expert and the
 * dense FFN. Tensor-parallel at world > 1 (mistrallarge5_ff_share): up row-sharded, down
 * column-sharded, and `out` the rank's partial, all-reduced here unless the caller takes the
 * reduction (`reduce` off, set before declare: a junction that folds it). */
struct NemoChonkRelu2Mlp {
    LinearQ   up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   hup = 0, out = 0;
    int64_t   n_ff = 0;        /* this rank's share */
    int64_t   embd = 0;
    bool      reduce = true;
    rad_op    op_ar = 0;
    /* Steps of at most this many rows leave `out` this rank's partial: the caller reduces it with
     * another message (NemoChonkMoe's all_reduce2). Set after declare. */
    int64_t   merged_rows = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* up_base,
                const char* down_base, const char* src_up, const char* src_down, int64_t width,
                double clamp, const ActQ& input, rad_buf up_out, const ActQ& inter,
                rad_buf output) {
        in = input;
        ff = inter;
        hup = up_out;
        out = output;
        if (!in.x || !hup || !ff.x || !out || !(clamp > 0)) return RAD_E_INVAL;
        RAD_ARCH_TRY(mistrallarge5_ff_share(g, width, &n_ff));
        embd = g.n_embd;
        const bool tp = g.world > 1;
        const RadWeightGroup grp = grp_layer(layer);
        RAD_ARCH_TRY(up.declare(b, nm, g, up_base, n_ff, g.n_embd,
                                tp ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp, { src_up }, in, hup));
        /* Probe the down projection first: a plain (bf16) one reads the product itself, so the
         * activation writes no codes nobody reads. */
        if (!down.mapped) RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src_down }));
        const bool down_bf16 =
            down.reads_x && !(ff.q8_fed && down.probed_i8 && down.probed_g8 == ff.g8);
        act.silu_only = down_bf16;
        act.relu2_round = false;
        RAD_ARCH_TRY(act.declare(b, g, hup, ff, n_ff, "relu2", 0, down_bf16, false, clamp));
        RAD_ARCH_TRY(down.declare(b, nm, g, down_base, g.n_embd, n_ff,
                                  tp ? RAD_SHARD_COL : RAD_SHARD_NONE, grp, { src_down }, ff, out));
        op_ar = 0;
        if (tp && reduce) {
            op_ar = decl_all_reduce(b, g, out);
            if (!op_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    void step(RadCtx* c, int64_t T) const {
        up.step(c, in, hup, T);
        act.step(c, hup, T);
        down.step(c, ff, out, T);
        if (op_ar && T > merged_rows) RAD_ISSUE_N(c, op_ar, T * embd, brows(out, T), RAD_NONE);
    }
};

/* ================================================================== `-`: the dense FFN */
struct NemoChonkDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, embd]      ffn_norm's output, set by the caller */
        rad_buf out = 0;   /* [max_tok, embd]      bf16, the update; set by the caller */
        rad_buf up = 0;    /* [max_tok, dense_ff / world]  bf16, w1's output (this rank's share) */
        ActQ    ff{};      /* [max_tok, dense_ff / world]  the clamped relu^2 (+ codes for a
                            * quantised w2) */
    };
    Geom              g{};
    Wire              w{};
    NemoChonkRelu2Mlp mlp{};

    /* The scratch, once for every dense layer; `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        int64_t ffw = 0;
        RAD_ARCH_TRY(mistrallarge5_ff_share(g, s.dense_ff, &ffw));
        w->up = decl_b(b, nm.f("mistrallarge5_dense.up"), RAD_BF16, { g.max_tok, ffw });
        w->ff.x = decl_b(b, nm.f("mistrallarge5_dense.ff"), RAD_BF16, { g.max_tok, ffw });
        if (!w->up || !w->ff.x) return RAD_E_INVAL;
        /* An int8 trunk (Geom::i8_group) reads the down projection's codes; a bf16 trunk keeps the
         * FP8 pair the activation has always carried. */
        const bool i8 = g.i8_group != 0;
        return w->ff.declare_pair(b, nm, g, "mistrallarge5_dense.ff", ffw, 0, i8,
                                  i8 ? g.i8_group : (int64_t)RAD_SCALE_GROUP,
                                  "relu2_clamped_had_quant_i8g");
    }

    /* `pre`: the checkpoint's "layers.L" for the `-` sublayer itself (dense tensors are filed under
     * the `-` index, §2). */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& s,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        if (g.n_embd != s.embd || !w.in.x || !w.out || !w.up || !w.ff.x) {
            fprintf(stderr, "radiance: layer %d: the dense FFN reads Wire::in and writes Wire::out "
                            "at width %lld; its scratch is NemoChonkDense::declare_wire's\n",
                    l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        return mlp.declare(b, nm, g, l, nm.f("blk.%d.ffn_up", l), nm.f("blk.%d.ffn_down", l),
                           nm.ckpt("%s.ffn.ffn.w1.weight", pre),
                           nm.ckpt("%s.ffn.ffn.w2.weight", pre), s.dense_ff, s.clamp, w.in, w.up,
                           w.ff, w.out);
    }
    /* in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const { mlp.step(c, batch->n_tok); }
};

/* ================================================================== `E`: the latent MoE */
struct NemoChonkMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's. 0: all. */
        int64_t n_expert = 0, expert_base = 0;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. */
        int64_t rows = 0;
        /* Add the shared expert into `out` (bf16). Off: `out` is the routed update and `sout` the
         * shared one, for a wide-residual write that sums them in f32 (§4.5). */
        bool    combine = true;
        /* All-reduce the shared expert's `sout` here (tensor-parallel). Off, with combine off:
         * the caller's junction sums it (a fused residual write). */
        bool    reduce_shared = true;
        /* Round the routed experts' clamp to bf16 before squaring (the reference, §3); off squares
         * in f32 like the shared expert. A parity knob. */
        bool    routed_round = true;
        /* Probed routed-expert activation wire: true for rotated int8 / IQR trellis experts
         * (had_quant_act_i8g at group 128), false for native OCP MXFP4 (32/ue8m0). */
        bool    expert_a8 = false;
        /* Per-linear int8 activation pairs probed before declare_wire (shared_ff and latent_norm). */
        bool    sff_probed = false, sff_i8 = false;
        int64_t sff_g8 = RAD_SCALE_GROUP;
        bool    ln_probed = false, ln_i8 = false;
        int64_t ln_g8 = RAD_SCALE_GROUP;
        /* Live GPTQ / EXPCALIB tap forwarding into MoeQ::Config. */
        bool        calib = false;
        const char* calib_dir = nullptr;
        int64_t     calib_tokens = 0;
        /* Layer-2 TP optimizations:
         * - width_split: every rank holds a width slice (expert_ff / world, or parity-balanced
         *   whole trellis-run slices when expert_ff / world falls mid-run) of all 512 experts
         *   instead of whole experts, eliminating worst-case token-routing load imbalance and
         *   streaming cold host-pool experts across all PCIe links in parallel.
         * - shard_fc2: column-shard ffn_latent_out (latent / world per rank) when divisible by
         *   ln_g8, summing routed + shared partials locally before one shared junction reduce.
         * - lane1_routed: keep MoeQ collective-free (no_reduce = 1) so fc1 + lat_q + moe can
         *   overlap on lane1 behind the mixer, issuing op_lat_ar on lane0 after joining. */
        bool        width_split = false;
        int64_t     ff_lo[2] = { 0, 0 }, ff_hi[2] = { 0, 0 };
        bool        shard_fc2 = false;
        bool        lane1_routed = false;
    };
    struct Wire {
        ActQ    shortcut{};    /* [max_tok, embd]   shortcut_moe_pre_norm's output; caller's */
        ActQ    in{};          /* [max_tok, embd]   ffn_norm's output; caller's */
        rad_buf out = 0;       /* [max_tok, embd]   the routed update (+ shared); caller's */
        rad_buf sout = 0;      /* [max_tok, embd]   the shared expert's output */
        rad_buf sup = 0;       /* [max_tok, shared_ff / world] */
        ActQ    sff{};         /* [max_tok, shared_ff / world] */
        /* routed_expert_down_proj's output with its MXFP8 pair (32/ue8m0); then MoeQ's gather,
         * the routed latent sum, all-reduced in place at world > 1. */
        ActQ    lat{};         /* [max_tok, latent] */
        ActQ    ln{};          /* [max_tok, latent] routed_expert_norm's output */
        /* The routed arm's planes (logits, ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32,
         * edn); its `h` and `route` are set at declare. */
        MoeQ::Wire moe{};
    };

    Geom              g{};
    NemoChonkFfnShape s{};
    Config            cfg{};
    Wire              w{};
    int               layer = 0;
    rad_weight        w_lnorm = 0;
    LinearQ           fc1{}, fc2{};
    QuantAct          lat_q{};
    NormQuantPair     ln_nq{};
    ActQ              ln_act{};
    NemoChonkRelu2Mlp shared{};
    MoeQ              moe{};
    rad_op            op_lat_ar = 0, op_add = 0, op_out_ar = 0, op_ar2 = 0;
    int64_t           merged_rows = 0, fc2_shard_n = 0, fc2_shard_off = 0;
    bool              shared_first = false;

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }
    static int64_t local_experts(const NemoChonkFfnShape& s, const Config& c) {
        return c.n_expert > 0 ? c.n_expert : s.experts;
    }

    static int64_t local_expert_ff(const Geom& g, const NemoChonkFfnShape& s, const Config& c) {
        if (c.width_split && g.world > 1 && c.ff_hi[0] > 0 && c.ff_hi[1] > 0)
            return std::max(c.ff_hi[0] - c.ff_lo[0], c.ff_hi[1] - c.ff_lo[1]);
        return (c.width_split && g.world > 1) ? s.expert_ff / g.world : s.expert_ff;
    }

    static bool can_split_width(int64_t expert_ff, int world, int64_t unit) {
        if (world <= 1 || expert_ff <= 0 || unit <= 0 || expert_ff % RAD_SCALE_GROUP != 0)
            return false;
        if (expert_ff % world == 0 && (expert_ff / world) % unit == 0) return true;
        if (expert_ff % unit != 0) return false;
        const int64_t nt = expert_ff / unit;
        return (world == 2 && nt >= 2 && nt % 2 == 1) ||
               (world == 4 && nt >= 4 && nt % 4 == 2);
    }

    static int configure_width_split(const Geom& g, const NemoChonkFfnShape& s, int64_t unit,
                                     Config* c, MoeQ::Config* mc = nullptr) {
        if (!c) return RAD_E_INVAL;
        c->ff_lo[0] = c->ff_lo[1] = c->ff_hi[0] = c->ff_hi[1] = 0;
        if (c->width_split && g.world > 1) {
            if (unit < RAD_SCALE_GROUP || unit % RAD_SCALE_GROUP != 0) return RAD_E_UNSUPPORTED;
            if (s.expert_ff % g.world == 0 && (s.expert_ff / g.world) % unit == 0) {
                /* Even width split across all ranks. */
            } else if (can_split_width(s.expert_ff, g.world, unit)) {
                const int64_t nt = s.expert_ff / unit;
                const int64_t base = nt / g.world, extra = nt % g.world, step = g.world / 2;
                for (int q = 0; q < 2; ++q) {
                    const int64_t r = (g.rank + q * step) % g.world;
                    const int64_t t0 = r * base + std::min<int64_t>(r, extra);
                    const int64_t t1 = t0 + base + (r < extra ? 1 : 0);
                    c->ff_lo[q] = t0 * unit;
                    c->ff_hi[q] = t1 * unit;
                }
            } else {
                return RAD_E_UNSUPPORTED;
            }
        }
        if (mc) {
            mc->n_ff_exp = local_expert_ff(g, s, *c);
            mc->ff_lo[0] = c->ff_lo[0];
            mc->ff_hi[0] = c->ff_hi[0];
            mc->ff_lo[1] = c->ff_lo[1];
            mc->ff_hi[1] = c->ff_hi[1];
        }
        return RAD_OK;
    }

    static int check_config(const NemoChonkFfnShape& s, const Config& c) {
        const int64_t ne = local_experts(s, c);
        if (ne < 1 || c.expert_base < 0 || c.expert_base + ne > s.experts || c.rows < 0) {
            fprintf(stderr, "radiance: mistrallarge5: a rank takes whole experts inside the model's "
                            "%lld; asked for [%lld, %lld)\n",
                    (long long)s.experts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        if (c.width_split && (ne != s.experts || c.expert_base != 0 || c.calib))
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* This rank's even share of whole experts at `world` ranks, or an error naming why not. */
    static int expert_window(const NemoChonkFfnShape& s, int world, int rank, Config* c) {
        if (!c || world < 1 || rank < 0 || rank >= world) return RAD_E_INVAL;
        if (s.experts % world) {
            fprintf(stderr, "radiance: mistrallarge5: %lld experts do not split evenly over %d ranks\n",
                    (long long)s.experts, world);
            return RAD_E_UNSUPPORTED;
        }
        c->n_expert = s.experts / world;
        c->expert_base = (int64_t)rank * c->n_expert;
        return RAD_OK;
    }

    static void fill_moe_src(Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                             const Config& c, const char* pre, MoeQ::Src* ms) {
        *ms = MoeQ::Src{};
        ms->router = nm.ckpt("%s.gate.weight", pre);
        ms->router_bias = nm.ckpt("%s.router_biases", pre);
        ms->experts = nm.ckpt("%s.experts", pre);
        /* Ungated: w1 is the only up shard and w2 the down projection (ML5/moe.py:366, §2). */
        ms->expert_up = "w1";
        ms->expert_down = "w2";
        MoeQ::Config& mc = ms->cfg;
        mc.n_expert = local_experts(s, c);
        mc.n_expert_all = s.experts;
        mc.expert_base = c.expert_base;
        mc.top_k = s.top_k;
        mc.n_ff_exp = local_expert_ff(g, s, c);
        mc.ff_lo[0] = c.ff_lo[0];
        mc.ff_hi[0] = c.ff_hi[0];
        mc.ff_lo[1] = c.ff_lo[1];
        mc.ff_hi[1] = c.ff_hi[1];
        /* NORMALIZED_SIGMOID: sigmoid scores, the F32 bias added to the scores for selection only
         * (router_bias_space "score"), the kept unbiased scores renormalised then x routed_scale
         * (§4.2). */
        mc.sigmoid_router = 1;
        mc.router_score = s.router_bias_logit ? "sigmoid_logit" : nullptr;
        mc.norm_topk = 1;
        mc.route_scale = s.route_scale;
        mc.router_k = s.embd;
        mc.ungated = 1;
        mc.relu2_limit = s.clamp;
        mc.relu2_round = c.routed_round ? 1 : 0;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = c.lane1_routed ? 1 : 0;   /* lane1 keeps MoeQ collective-free; op_lat_ar runs on lane0 */
        mc.rows = pass_rows(g, c);
        mc.probed_expert = c.expert_base;
        if (c.calib) {
            mc.calib = 1;
            if (c.calib_dir && *c.calib_dir) mc.calib_out = c.calib_dir;
            if (c.calib_tokens > 0) mc.calib_rows_target = (long long)c.calib_tokens;
        }
    }

    /* Reads layer `l`'s expert format; native OCP MXFP4 and rotated int8 / IQR trellis experts are
     * served. An unknown encoding (no container yet, as in declare-only tests) defaults to MXFP4
     * unless Config::expert_a8 asks for IQR. */
    static int probe(RadBuilder* b, Names& nm, const Geom& g, int l, const NemoChonkFfnShape& s,
                     const Config& c, const char* pre, MoeQ::Src* out) {
        if (!b || !pre || !out) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        fill_moe_src(nm, g, s, c, pre, out);
        MoeQ::Config& mc = out->cfg;
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, *out, &mc));
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (!weight_enc(b, pn, &e)) {
            if (c.expert_a8) {
                mc.expert_iqr = 1;
                mc.expert_rot = 1;
            } else {
                mc.expert_mx = 1;
            }
            return RAD_OK;
        }
        if (!mc.expert_mx && !mc.expert_iqr && !mc.expert_i8) {
            char en[256] = {};
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s; NemoChonk's routed experts are served as "
                            "OCP MXFP4 (E2M1 + E8M0 per 32) or rotated int8 / IQR trellis\n",
                    pn, en);
            return RAD_E_DTYPE;
        }
        return RAD_OK;
    }

    static int64_t probed_width_unit(RadBuilder* b, Names& nm, int l, const NemoChonkFfnShape& s,
                                     const MoeQ::Config& mc) {
        if (!mc.expert_iqr) return RAD_SCALE_GROUP;
        int64_t unit = (s.expert_ff % 512 == 0) ? 512 : (int64_t)RAD_SCALE_GROUP;
        RadEncoding e{};
        const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                              (long long)(mc.probed_expert + mc.probed_count - 1));
        if (weight_enc(b, pn, &e) && rad_enc_is(&e, "trellis")) {
            const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
            if (tp && tp->block[0] > unit) unit = tp->block[0];
        }
        return unit;
    }

    /* The scratch, once for every MoE layer (the routed planes are sized by the shape and Config,
     * which every layer shares); `shortcut`, `in` and `out` are the caller's. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const NemoChonkFfnShape& s,
                            const Config& c, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, c));
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * s.top_k, ne = local_experts(s, c);
        int64_t sffw = 0;
        RAD_ARCH_TRY(mistrallarge5_ff_share(g, s.shared_ff, &sffw));
        w->sup = decl_b(b, nm.f("mistrallarge5_moe.shared_up"), RAD_BF16, { T, sffw });
        w->sff.x = decl_b(b, nm.f("mistrallarge5_moe.shared_ff"), RAD_BF16, { T, sffw });
        w->sout = decl_b(b, nm.f("mistrallarge5_moe.shared_out"), RAD_BF16, { T, s.embd });
        w->lat.x = decl_b(b, nm.f("mistrallarge5_moe.latent"), RAD_BF16, { T, s.latent });
        w->ln.x = decl_b(b, nm.f("mistrallarge5_moe.latent_norm"), RAD_BF16, { T, s.latent });
        if (!w->sup || !w->sff.x || !w->sout || !w->lat.x || !w->ln.x) return RAD_E_INVAL;
        const bool sff_i8 = c.sff_probed ? c.sff_i8 : (g.i8_group != 0);
        const int64_t sff_g8 = sff_i8 ? (c.sff_probed ? c.sff_g8 : g.i8_group)
                                      : (int64_t)RAD_SCALE_GROUP;
        RAD_ARCH_TRY(w->sff.declare_pair(b, nm, g, "mistrallarge5_moe.shared_ff", sffw, 0, sff_i8,
                                         sff_g8, "relu2_clamped_had_quant_i8g"));
        if (c.ln_probed && c.ln_i8) {
            RAD_ARCH_TRY(w->ln.declare_pair(b, nm, g, "mistrallarge5_moe.latent_norm", s.latent, 0,
                                            true, c.ln_g8, "had_quant_act_i8g"));
        } else {
            RAD_ARCH_TRY(w->ln.declare_qs(b, nm, g, "mistrallarge5_moe.latent_norm", s.latent));
        }
        /* Activations for the routed experts: per-32 E4M3 under E8M0 scales for MXFP4 experts, or
         * rotated int8 at group 128 for IQR trellis / rotated int8 experts. */
        auto decl_exp_act = [&](ActQ& a, const char* name, int64_t width, int64_t rows) {
            if (c.expert_a8) {
                a.q8_fed = a.q8_rot = true;
                return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows,
                                    true, false, RAD_SCALE_GROUP);
            }
            a.group = RAD_MX_GROUP;
            a.ue8m0 = true;
            return a.declare_qs(b, nm, mistrallarge5_expert_geom(g, width), name, width, rows);
        };
        RAD_ARCH_TRY(decl_exp_act(w->lat, "mistrallarge5_moe.latent", s.latent, 0));

        const int64_t eff_w = local_expert_ff(g, s, c);
        if (c.width_split && g.world > 1) {
            if (c.ff_hi[0] > 0 || c.ff_hi[1] > 0) {
                const int64_t w0 = c.ff_hi[0] - c.ff_lo[0], w1 = c.ff_hi[1] - c.ff_lo[1];
                if (w0 <= 0 || w1 <= 0 || w0 % RAD_SCALE_GROUP || w1 % RAD_SCALE_GROUP ||
                    c.ff_lo[0] % RAD_SCALE_GROUP || c.ff_lo[1] % RAD_SCALE_GROUP)
                    return RAD_E_UNSUPPORTED;
            } else if (s.expert_ff % g.world || eff_w % RAD_SCALE_GROUP) {
                return RAD_E_UNSUPPORTED;
            }
        }
        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.logits = decl_b(b, nm.f("mistrallarge5_moe.logits"), RAD_F32, { T, s.experts });
        m.ids = decl_b(b, nm.f("mistrallarge5_moe.ids"), RAD_I32, { T, s.top_k });
        m.ew = decl_b(b, nm.f("mistrallarge5_moe.ew"), RAD_F32, { T, s.top_k });
        m.eoff = decl_b(b, nm.f("mistrallarge5_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = decl_b(b, nm.f("mistrallarge5_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("mistrallarge5_moe.sorted"), RAD_I32, { slots });
        /* Ungated: the first GEMM is local expert_ff wide, not twice it. */
        m.egu = decl_b(b, nm.f("mistrallarge5_moe.egu"), RAD_BF16, { slots, eff_w });
        m.eff.x = decl_b(b, nm.f("mistrallarge5_moe.eff"), RAD_BF16, { slots, eff_w });
        m.edn = decl_b(b, nm.f("mistrallarge5_moe.edn"), RAD_BF16, { slots, s.latent });
        if (!m.logits || !m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.egu ||
            !m.eff.x || !m.edn)
            return RAD_E_INVAL;
        return decl_exp_act(m.eff, "mistrallarge5_moe.eff", eff_w, slots);
    }

    /* `pre`: the checkpoint's "layers.L", L the index of the mixer before the `E` (MoE tensors are
     * filed there, §2), or "mtp_layers.0". `probed`: this layer's probe() result, or null to probe
     * here. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const NemoChonkFfnShape& shape,
                const Config& config, const Wire& wire, const char* pre,
                const MoeQ::Src* probed = nullptr) {
        g = geom;
        s = shape;
        cfg = config;
        w = wire;
        layer = l;
        if (!b || !pre) return RAD_E_INVAL;
        RAD_ARCH_TRY(s.check());
        RAD_ARCH_TRY(check_config(s, cfg));
        const bool lat_ok = cfg.expert_a8
            ? (w.lat.q8 && w.lat.s8 && w.lat.g8 == RAD_SCALE_GROUP && w.lat.q8_fed &&
               w.lat.q8_rot && !w.lat.ue8m0 && w.moe.eff.q8 && w.moe.eff.s8 &&
               w.moe.eff.g8 == RAD_SCALE_GROUP && w.moe.eff.q8_fed && w.moe.eff.q8_rot &&
               !w.moe.eff.ue8m0)
            : (w.lat.q && w.lat.s && w.lat.group == RAD_MX_GROUP && w.lat.ue8m0 &&
               !w.lat.q8_fed && w.moe.eff.q && w.moe.eff.s && w.moe.eff.group == RAD_MX_GROUP &&
               w.moe.eff.ue8m0);
        if (g.n_embd != s.embd || !w.shortcut.x || !w.in.x || !w.out || !w.sout || !w.sup ||
            !w.sff.x || !w.lat.x || !lat_ok || !w.ln.x || !w.moe.logits || !w.moe.ids ||
            !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE reads Wire::shortcut and Wire::in "
                            "and writes Wire::out at width %lld; its scratch is "
                            "NemoChonkMoe::declare_wire's\n", l, (long long)s.embd);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);
        const char* fc2_base = nm.f("blk.%d.ffn_latent_out", l);
        const char* fc2_src = nm.ckpt("%s.routed_expert_up_proj.weight", pre);
        if (!fc2.mapped) RAD_ARCH_TRY(fc2.probe(b, nm, g, fc2_base, { fc2_src }));
        fc2_shard_n = fc2_shard_off = 0;
        if (cfg.shard_fc2 && g.world > 1 && s.latent % g.world == 0 &&
            fc2.probed_i8 && w.ln.q8_fed && (s.latent / g.world) % fc2.probed_g8 == 0) {
            fc2_shard_n = s.latent / g.world;
            fc2_shard_off = (int64_t)g.rank * fc2_shard_n;
            fc2.a_full_k = s.latent;
            fc2.a_col_off = fc2_shard_off;
        }
        if (!cfg.reduce_shared && cfg.combine && !fc2_shard_n) return RAD_E_INVAL;
        shared_first = !cfg.lane1_routed && !fc2_shard_n;
        auto decl_shared = [&]() -> int {
            shared.reduce = cfg.reduce_shared;
            shared.merged_rows = 0;
            return shared.declare(b, nm, g, l, nm.f("blk.%d.ffn_up_shexp", l),
                                  nm.f("blk.%d.ffn_down_shexp", l),
                                  nm.ckpt("%s.shared_experts.w1.weight", pre),
                                  nm.ckpt("%s.shared_experts.w2.weight", pre), s.shared_ff,
                                  s.clamp, w.in, w.sup, w.sff, w.sout);
        };
        if (shared_first) RAD_ARCH_TRY(decl_shared());

        /* ---- routed_expert_down_proj: hidden -> latent over the shortcut, then the latent's
         * MXFP8 codes for the experts' first GEMM. */
        RAD_ARCH_TRY(fc1.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), s.latent, s.embd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.routed_expert_down_proj.weight", pre) },
                                 w.shortcut, w.lat.x));
        const Geom gl = mistrallarge5_expert_geom(g, s.latent);
        RAD_ARCH_TRY(lat_q.declare(b, gl, w.lat, s.latent));

        /* ---- the router and the routed experts over the latent (MoeQ at the latent width, the
         * router over the hidden width, Config::router_k), the gather and the latent all-reduce. */
        MoeQ::Src ms{};
        if (probed) {
            ms = *probed;
        } else {
            RAD_ARCH_TRY(probe(b, nm, g, l, s, cfg, pre, &ms));
        }
        if (cfg.expert_a8 ? !(ms.cfg.expert_iqr || ms.cfg.expert_i8) : !ms.cfg.expert_mx)
            return RAD_E_DTYPE;
        Geom ge = gl;
        ge.n_ff_all = s.expert_ff;
        MoeQ::Wire mw = w.moe;
        mw.h = w.lat;
        mw.route = w.shortcut.x;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));
        op_ar2 = 0;
        merged_rows = 0;
        op_lat_ar = 0;
        if (cfg.lane1_routed && g.world > 1) {
            op_lat_ar = decl_all_reduce(b, gl, w.lat.x);
            if (!op_lat_ar) return RAD_E_INVAL;
        } else if (shared_first && g.world > 2 && g.wire_exact) {
            const int64_t R = ar_wide_write_rows(g);
            op_ar2 = RAD_OP_OPT(b, "all_reduce2",
                                RAD_PARAMS(RAD_INT("world_size", g.world),
                                           RAD_RANGE("numel", s.latent + s.embd,
                                                     R * (s.latent + s.embd)),
                                           RAD_INT("n1", s.latent), RAD_INT("n2", s.embd),
                                           RAD_STR("dtype", "bf16"), RAD_INT("exact", 1)),
                                RAD_NOWEIGHTS);
            if (op_ar2) {
                const rad_buf io[2] = { w.lat.x, w.sout };
                rad_op_reads(b, op_ar2, io, 2);
                rad_op_writes(b, op_ar2, io, 2);
                merged_rows = R;
                moe.ar_out = true;
                moe.ar_out_rows = R;
                shared.merged_rows = R;
            }
        }

        /* ---- routed_expert_norm over the (whole) latent sum, then routed_expert_up_proj back to
         * the hidden width (§4.3; ML5/moe.py:421-429). */
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.routed_expert_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            Geom gn = g;
            gn.eps = s.eps;
            ln_act = w.ln;
            if (cfg.ln_probed && !fc2.probed_i8) {
                gn.w_bf16 = true;
                ln_act = ActQ{};
                ln_act.x = w.ln.x;
            }
            RAD_ARCH_TRY(ln_nq.declare(b, gn, w_lnorm, w.lat.x, ln_act, s.latent));
        }
        RAD_ARCH_TRY(fc2.declare(b, nm, g, fc2_base, s.embd,
                                 fc2_shard_n ? fc2_shard_n : s.latent,
                                 fc2_shard_n ? RAD_SHARD_COL : RAD_SHARD_NONE, grp,
                                 { fc2_src }, w.ln, w.out, 0, {}, fc2_shard_off,
                                 fc2_shard_n ? fc2_shard_off + fc2_shard_n : 0));

        if (!shared_first) RAD_ARCH_TRY(decl_shared());
        op_add = 0;
        if (cfg.combine || fc2_shard_n) {
            op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.embd),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { w.out, w.sout }, { w.out });
            if (!op_add) return RAD_E_INVAL;
        }
        op_out_ar = 0;
        if (cfg.combine && !cfg.reduce_shared && fc2_shard_n && g.world > 1) {
            op_out_ar = decl_all_reduce(b, g, w.out);
            if (!op_out_ar) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* shortcut, in -> out (and sout), overwriting both. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const { step_impl(c, batch, batch->n_tok); }
    /* The same over the first `T` rows of the wires only (the MTP head's history pass runs its
     * MoE at the proposal rows, gathered to the front: rad_block_ml5_mtp.h). */
    void step_rows(RadCtx* c, int64_t T) const { step_impl(c, nullptr, T); }

    /* Collective-free routed arm (fc1 + lat_q + MoeQ with no_reduce = 1) for lane1 overlap
     * behind the block's mixer; call step_finish() on lane0 after joining lane1 and running mid. */
    void step_routed(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        fc1.step(c, w.shortcut, w.lat.x, T);
        lat_q.step(c, T);
        moe.step(c, batch);
    }
    void step_routed_rows(RadCtx* c, int64_t T) const {
        fc1.step(c, w.shortcut, w.lat.x, T);
        lat_q.step(c, T);
        moe.step_rows(c, T);
    }
    void step_finish(RadCtx* c, const RadBatch* batch) const {
        step_finish_rows(c, batch->n_tok);
    }
    void step_finish_rows(RadCtx* c, int64_t T) const {
        if (op_lat_ar) RAD_ISSUE_N(c, op_lat_ar, T * s.latent, brows(w.lat.x, T), RAD_NONE);
        ln_nq.step(c, T, w_lnorm, w.lat.x, ln_act);
        fc2.step(c, w.ln, w.out, T);
        if (!shared_first) shared.step(c, T);
        if (op_add)
            RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, s.embd),
                        brow_slice(w.sout, 0, T, s.embd), brow_slice(w.out, 0, T, s.embd));
        if (op_out_ar) RAD_ISSUE_N(c, op_out_ar, T * s.embd, brows(w.out, T), RAD_NONE);
    }

private:
    void step_impl(RadCtx* c, const RadBatch* batch, int64_t T) const {
        if (shared_first) shared.step(c, T);
        fc1.step(c, w.shortcut, w.lat.x, T);
        lat_q.step(c, T);
        if (batch) moe.step(c, batch);
        else       moe.step_rows(c, T);
        if (shared_first && T <= merged_rows)
            RAD_ISSUE_N(c, op_ar2, T * (s.latent + s.embd), brows(w.lat.x, T), brows(w.sout, T));
        step_finish_rows(c, T);
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_NEMOCHONK_LATENT_MOE_H */
