/* rad_block_sdsa.h -- NemoChonk-Nano's sparse attention mixer (the `*` sublayers 5, 12, 21, 30, 39,
 * 48, 57, 64): a DSA lightning indexer that picks 2048 tokens per query row, and multi-query
 * attention over them with distinct K and V and no positions.
 *
 *   in (attention_norm output, bf16 plane + the trunk's codes)
 *     -> q|k|v LinearQ [16 x 256 | 256 | 256]          -> kv_store | kv_store_fp8ds (core cache)
 *     -> layernorm (q_input_norm, eps 1e-6) -> quant -> wq_b LinearQ [4 x 128]
 *        -> dsa_quant (per token, head)                                      indexer query
 *     -> wk|weights_proj bf16 LinearQ [128 | 4]
 *        -> layernorm (k_norm, eps 1e-6) -> dsa_quant -> dsa_index_store     indexer key
 *        -> cast to f32                                                      head weights
 *     -> dsa_token_score (heads 4, window 0) -> dsa_token_select (top 2048, window 0)
 *     -> mqa_attn_sparse (16 q heads, one K/V head of 256, scale 1/16) -> quant -> wo LinearQ
 *     -> [all_reduce]
 *
 * The math is nemochonk-ref/spec/attention.md (§ numbers below). Every reference choice this block
 * depends on:
 *
 *   - No RoPE anywhere: the core and the indexer are NoPE (§3; radiance_map gap 7). Position
 *     reaches the layer only through causality, which the selection carries: a row scores keys
 *     0..pos inclusive (dsa_token_score at window 0) and takes the top 2048 (dsa_token_select at
 *     window 0), so below 2049 keys every causal key is selected and the layer is dense causal
 *     attention (§4.4).
 *   - The indexer (§4.1): q from LayerNorm(x; q_input_norm) through wq_b; k and the 4 head weights
 *     from x itself (NOT the normed q input) through the merged [wk; weights_proj], both bf16
 *     (no qscale), k then LayerNorm(k_norm) in f32 rounded to bf16. The head weights are the
 *     bf16 GEMM output cast to f32 (§4.1 "w is BF16-rounded before use").
 *   - FP8 q and k at power-of-two scales with a zero amax floor (§4.2): dsa_quant, not dsa_query
 *     (which applies a Hadamard and floors at 1e-4).
 *   - The score Σ_h w_h q_scale / sqrt(4 * 128) relu(q_fp8 · k_fp8 k_scale) is dsa_token_score's
 *     at heads 4: its built-in 1/sqrt(heads * n) is exactly the reference's 128^-0.5 * 4^-0.5
 *     (§4.2-4.3).
 *   - Every `*` layer runs its own indexer (`sharing` full on exactly these layers; §1). Nothing is
 *     shared between layers except the scratch buffers of the Wire.
 *   - The core cache is written before the attention reads it, the row's own token included
 *     (§3); likewise the indexer key before scoring (§6).
 *   - KV cache: bf16 [K | V] rows (kv_store at one KV head, 1 KiB a token), or the reference's
 *     528-byte FP8 row (§5.1; Config::fp8_kv), which is what the model is served with in vLLM:
 *     an fp8 cache attends to K and V rounded to E4M3 at a power-of-two scale per 128.
 *
 * Tensor parallel: the 16 query heads split over the ranks (16 % world == 0); the one K/V head and
 * the whole indexer are replicated on every rank, as the reference does (§3, §8), with both caches
 * replicated groups. wo is column-sharded and its output all-reduced unless the caller takes the
 * reduction (Config::reduce_out). Attention-zero ranks (Geom::attn_world < world) are refused.
 *
 * Not reproduced (UNRESOLVED or owned elsewhere):
 *   - The reference's MXFP8 trunk numerics (`qscale_weight`: wq/wk/wv/wo/wq_b re-quantised per
 *     1x32 at load, §2.1): these LinearQs read whatever the container stores. The checkpoint's
 *     weights are bf16 beside the scales (radiance_map §3.3), so a container that keeps them bf16
 *     runs the bf16 weights the scales were computed from.
 *   - The Triton kernel's 64-key online-softmax tiles: mqa_attn_sparse rounds p to bf16 against
 *     the row's global maximum (§7's stated reference form).
 *   - Top-k ties (§9): dsa_token_select keeps the lower token at an exact tie.
 *   - The MTP head's SDSA layer (mtp_vision_io.md) and KV streaming of the core cache.
 */
#ifndef RAD_BLOCK_NEMOCHONK_SDSA_H
#define RAD_BLOCK_NEMOCHONK_SDSA_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

struct Sdsa {
    static constexpr int64_t kEmbd     = 3072;
    static constexpr int64_t kHeads    = 16;
    static constexpr int64_t kHeadDim  = 256;              /* q, k and v (v_head_dim == head_dim) */
    static constexpr int64_t kQDim     = kHeads * kHeadDim; /* 4096 */
    static constexpr int64_t kIdxHeads = 4;
    static constexpr int64_t kIdxDim   = 128;
    static constexpr int64_t kIdxKW    = kIdxDim + kIdxHeads; /* merged [wk; weights_proj] rows */
    static constexpr int64_t kTopk     = 2048;
    /* Both caches page at 16 tokens. The selection is token-granular and the attention reads slots,
     * so the page only sizes the block tables (ERNIE pages its latent at 1 for KV streaming, which
     * this block does not do). */
    static constexpr int64_t kKvBlock  = 16;
    static constexpr int64_t kIdxBytes = kIdxDim + 4;      /* 128 E4M3 + one f32 scale (§5.2) */
    static constexpr int64_t kFp8Row   = 2 * kHeadDim + 4 * (2 * kHeadDim / 128); /* 528 (§5.1) */
    static constexpr double  kScale    = 0.0625;           /* head_dim ** -0.5 (§3) */
    static constexpr double  kIdxEps   = 1e-6;             /* indexer_norm_eps, both LayerNorms */
    /* The score plane's budget: rows of max_ctx f32 scores, the step scored in slices of that many
     * rows when it is taller (ERNIE's rule). */
    static constexpr int64_t kScoreMaxBytes = 256LL << 20;

    struct Config {
        /* The 528-byte FP8 core row (§5.1) instead of bf16 [K | V]. */
        bool    fp8_kv = false;
        /* Issue the all-reduce of wo's output here (world > 1). Off when the caller folds the
         * reduction into its residual update. */
        bool    reduce_out = true;
        /* Indexer head count (dsa.n_heads: 4 on Nano, 8 on Flash). */
        int64_t idx_heads = kIdxHeads;
    };

    /* Scratch shared by the eight layers (declare_wire once, then each layer's declare). */
    struct Wire {
        ActQ    in{};        /* [T, 3072]  attention_norm output; the caller declares and writes
                                it, and must write its bf16 plane (the indexer reads it) */
        rad_buf out = 0;     /* [T, 3072]  wo output (reduced when Config::reduce_out) */
        rad_buf qkv = 0;     /* [T, local_q + 512] */
        ActQ    qin{};       /* [T, 3072]  q_input_norm output */
        rad_buf iq = 0;      /* [T, 512]   indexer query, bf16 */
        rad_buf iqq = 0, iqs = 0;   /* [T * 4, 128] E4M3, [T * 4, 1] f32 */
        rad_buf kw = 0;      /* [T, 132]   [indexer key | head weights], bf16 */
        rad_buf ik = 0;      /* [T, 128]   k_norm output, bf16 */
        rad_buf ikq = 0, iks = 0;   /* [T, 128] E4M3, [T, 1] f32 */
        rad_buf gate = 0;    /* [T, 4]     head weights, f32 */
        rad_buf scores = 0;  /* [score_rows, score_cols] f32 */
        rad_buf slots = 0;   /* [T, 2048]  selected core-cache slots, -1 padded */
        rad_buf length = 0;  /* [T] */
        rad_buf cu_step = 0, cu_part = 0;   /* the sliced scoring's shifted cu_seqlens */
        ActQ    attn{};      /* [T, local_q] attention output */
    };

    struct Caches {
        rad_kvgroup core = 0, index = 0;
    };

    Geom    g{};
    Wire    w{};
    Caches  caches{};
    Config  cfg{};
    int     layer = 0;
    int64_t local_q = kQDim;
    int64_t idx_heads = kIdxHeads;
    int64_t score_cols = 0, score_rows = 0;
    bool    multi_chunk = false;

    LinearQ    qkv{}, idx_wq_b{}, idx_wkw{}, wo{};
    QuantAct   qin_quant{}, attn_quant{};
    rad_weight w_qn_w = 0, w_qn_b = 0, w_kn_w = 0, w_kn_b = 0;
    rad_op op_kv_store = 0, op_qnorm = 0, op_iqq = 0, op_knorm = 0, op_ikq = 0, op_idx_store = 0;
    rad_op op_gate = 0, op_score = 0, op_select = 0, op_attn = 0, op_ar = 0;
    rad_op op_cu_fill = 0, op_cu_add0 = 0, op_cu_add = 0;
    rad_op op_pf_wo = 0, op_pf_wo_v = 0;
    int64_t pf_wo_v_rows = 2;

    static int64_t plane_rows(const Geom& g) {
        const int64_t c = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        return std::max<int64_t>(1, kScoreMaxBytes / std::max<int64_t>(1, c * (int64_t)sizeof(float)));
    }
    static void score_bounds(const Geom& g, int64_t* cols, int64_t* rows) {
        *cols = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        *rows = std::min<int64_t>(g.max_tok, plane_rows(g));
    }
    static bool fp8_kv_default(const Geom& g) {
        return g.kv_dtype && (!std::strcmp(g.kv_dtype, "fp8_e4m3") || !std::strcmp(g.kv_dtype, "fp8_ds"));
    }

    /* An activation the trunk's linears read: its bf16 plane, and the trunk's codes unless the
     * linears are bf16 (ActQ::declare_trunk: an IQ8R trunk's rotated int8 pair, or a block-FP8
     * one's ue8m0 E4M3 pair). */
    static int declare_act(RadBuilder* b, Names& nm, const Geom& g, ActQ* a, const char* name,
                           int64_t n) {
        a->x = decl_b(b, nm.f("%s", name), RAD_BF16, { g.max_tok, n });
        if (!a->x) return RAD_E_INVAL;
        return g.w_bf16 ? RAD_OK : a->declare_trunk(b, nm, g, name, n);
    }

    /* The shared scratch. `w->in` and `w->out` are the caller's and must be set first. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w,
                            int64_t idx_heads = kIdxHeads) {
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        const int64_t hdim = g.head_dim > 0 ? g.head_dim : kHeadDim;
        if (!b || !w || g.n_embd < 1 || g.n_embd % RAD_MX_GROUP || hdim != kHeadDim ||
            heads_all < 1 || idx_heads < 1 || idx_heads > 64 || g.max_tok < 1 || g.max_ctx < 1 ||
            g.max_seqs < 1 || g.world < 1 || heads_all % g.world)
            return RAD_E_INVAL;
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        const int64_t T = g.max_tok, q_dim = heads_all * kHeadDim, lq = q_dim / g.world;
        const int64_t idx_kw = kIdxDim + idx_heads;
        int64_t sc_cols = 0, sc_rows = 0;
        score_bounds(g, &sc_cols, &sc_rows);
        w->qkv    = decl_b(b, nm.f("sdsa.qkv"), RAD_BF16, { T, lq + 2 * kHeadDim });
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->qin, "sdsa.qin", g.n_embd));
        w->iq     = decl_b(b, nm.f("sdsa.iq"), RAD_BF16, { T, idx_heads * kIdxDim });
        w->iqq    = decl_b(b, nm.f("sdsa.iqq"), RAD_F8E4M3, { T * idx_heads, kIdxDim });
        w->iqs    = decl_b(b, nm.f("sdsa.iqs"), RAD_F32, { T * idx_heads, 1 });
        w->kw     = decl_b(b, nm.f("sdsa.kw"), RAD_BF16, { T, idx_kw });
        w->ik     = decl_b(b, nm.f("sdsa.ik"), RAD_BF16, { T, kIdxDim });
        w->ikq    = decl_b(b, nm.f("sdsa.ikq"), RAD_F8E4M3, { T, kIdxDim });
        w->iks    = decl_b(b, nm.f("sdsa.iks"), RAD_F32, { T, 1 });
        w->gate   = decl_b(b, nm.f("sdsa.gate"), RAD_F32, { T, idx_heads });
        w->scores = decl_b(b, nm.f("sdsa.scores"), RAD_F32, { sc_rows, sc_cols });
        w->slots  = decl_b(b, nm.f("sdsa.slots"), RAD_I32, { T, kTopk });
        w->length = decl_b(b, nm.f("sdsa.length"), RAD_I32, { T });
        /* Declared at every max_tok when there are several sequences, so the graph does not depend
         * on the arena level; only a step taller than the score plane issues them (step). */
        if (g.max_seqs > 1) {
            w->cu_step = decl_b(b, nm.f("sdsa.cu_step"), RAD_I32, { 1 });
            w->cu_part = decl_b(b, nm.f("sdsa.cu_part"), RAD_I32, { g.max_seqs + 1 });
            if (!w->cu_step || !w->cu_part) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->attn, "sdsa.attn", lq));
        if (!w->qkv || !w->iq || !w->iqq || !w->iqs || !w->kw || !w->ik || !w->ikq || !w->iks ||
            !w->gate || !w->scores || !w->slots || !w->length)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* One `*` layer. `l` names the declared weights (blk.<l>.*), binds the caches and groups the
     * weights; `ckpt` is the checkpoint's prefix for this sublayer ("layers.5.attention"). The
     * caches are shared by every `*` layer: pass the same Caches to each, empty before the first. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt, Caches* out_caches, const Config& config) {
        g = geom;
        w = wire;
        layer = l;
        cfg = config;
        idx_heads = cfg.idx_heads;
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        const int64_t hdim = g.head_dim > 0 ? g.head_dim : kHeadDim;
        if (!b || !ckpt || !out_caches || g.n_embd < 1 || g.n_embd % RAD_MX_GROUP ||
            hdim != kHeadDim || heads_all < 1 || idx_heads < 1 || idx_heads > 64 ||
            g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1)
            return RAD_E_INVAL;
        if (heads_all % g.world || g.attn_world != g.world || g.attn_zero) {
            fprintf(stderr, "radiance: mistrallarge5's sparse attention splits its %lld query heads "
                            "evenly and replicates its one K/V head; world_size %d (attention "
                            "world %d) does not divide %lld\n",
                    (long long)heads_all, g.world, g.attn_world, (long long)heads_all);
            return RAD_E_UNSUPPORTED;
        }
        if (!w.in.x || !w.out || !w.qkv || !w.qin.x || !w.iq || !w.iqq || !w.iqs || !w.kw ||
            !w.ik || !w.ikq || !w.iks || !w.gate || !w.scores || !w.slots || !w.length ||
            !w.attn.x)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok, embd = g.n_embd, q_dim = heads_all * kHeadDim;
        const int64_t idx_kw = kIdxDim + idx_heads;
        const auto wg = grp_layer(l);
        local_q = q_dim / g.world;
        score_bounds(g, &score_cols, &score_rows);
        multi_chunk = g.max_seqs > 1;
        if (multi_chunk && (!w.cu_step || !w.cu_part)) return RAD_E_INVAL;
        const bool rep = g.world > 1;

        /* 1. q | k | v. A rank owns its query heads and the whole K and V head: a span per row part
         * (AttnQ's replicated-KV form). */
        RAD_ARCH_TRY(qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), local_q + 2 * kHeadDim,
                                 embd, RAD_SHARD_ROW, wg,
                                 { nm.ckpt("%s.wq.weight", ckpt), nm.ckpt("%s.wk.weight", ckpt),
                                   nm.ckpt("%s.wv.weight", ckpt) },
                                 w.in, w.qkv, 0, { local_q, kHeadDim, kHeadDim }));
        if (g.world > 1) {
            const int64_t lo[3] = { (int64_t)g.rank * local_q, 0, 0 };
            const int64_t hi[3] = { lo[0] + local_q, kHeadDim, kHeadDim };
            const int64_t tot[3] = { q_dim, kHeadDim, kHeadDim };
            RAD_ARCH_TRY(qkv.span_parts(b, lo, hi, tot, 3));
        }

        /* 2. The core cache: declared by the first layer, the store declared right after it so it
         * is the group's block-size consumer (rad_builder.h). */
        const bool fresh_core = !out_caches->core;
        if (fresh_core) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.n_head_kv = 1;
            if (cfg.fp8_kv) {
                d.dtype = RAD_U8;
                d.head_dim = kFp8Row / 2;      /* 528 B row = 2 * 264 U8 */
            } else {
                d.dtype = RAD_BF16;
                d.head_dim = kHeadDim;         /* [K | V], 2 * 256 bf16 */
            }
            out_caches->core = rad_decl_kv_group(b, nm.f("kv_sdsa_core"), &d);
            if (!out_caches->core) return RAD_E_INVAL;
            if (rep) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->core));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->core));
        op_kv_store = cfg.fp8_kv
            ? rw(b, RAD_OP(b, "kv_store_fp8ds",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("block_size", kKvBlock)),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {})
            : rw(b, RAD_OP(b, "kv_store",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("n_head_kv", 1), RAD_INT("block_size", kKvBlock),
                                      RAD_STR("kv_dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {});
        if (!op_kv_store || rad_kv_block_size(b, out_caches->core) != kKvBlock) return RAD_E_INVAL;

        /* 3. Indexer query: LayerNorm(x; q_input_norm) -> wq_b -> FP8 per (token, head). */
        const char* qnw = nm.f("blk.%d.attn_idx_qnorm.weight", l);
        const char* qnb = nm.f("blk.%d.attn_idx_qnorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, qnw, nm.ckpt("%s.indexer.q_input_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, qnb, nm.ckpt("%s.indexer.q_input_norm.bias", ckpt)));
        w_qn_w = decl_w(b, qnw, RAD_F32, { embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_qn_b = decl_w(b, qnb, RAD_F32, { embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_qn_w || !w_qn_b) return RAD_E_INVAL;
        op_qnorm = rw(b, RAD_OP(b, "layernorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", embd),
                                           RAD_F64("eps", kIdxEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_qn_w, w_qn_b)),
                      { w.in.x }, { w.qin.x });
        if (!op_qnorm) return RAD_E_INVAL;
        if (w.qin.cq()) RAD_ARCH_TRY(qin_quant.declare(b, g, w.qin, embd));
        RAD_ARCH_TRY(idx_wq_b.declare(b, nm, g, nm.f("blk.%d.attn_idx_wq_b", l),
                                      idx_heads * kIdxDim, embd, RAD_SHARD_NONE, wg,
                                      { nm.ckpt("%s.indexer.wq_b.weight", ckpt) }, w.qin, w.iq));
        op_iqq = rw(b, RAD_OP(b, "dsa_quant",
                              RAD_PARAMS(RAD_RANGE("M", 1, T * idx_heads), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.iq }, { w.iqq, w.iqs });
        if (!op_iqq) return RAD_E_INVAL;

        /* 4. Indexer key and head weights: one bf16 GEMM of x by [wk; weights_proj] (no qscale
         * in the checkpoint; §2), k_norm, FP8 per token, into the index cache. */
        Geom bg = g;
        bg.w_bf16 = true;
        RAD_ARCH_TRY(idx_wkw.declare(b, nm, bg, nm.f("blk.%d.attn_idx_wkw", l), idx_kw, embd,
                                     RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.indexer.wk.weight", ckpt),
                                       nm.ckpt("%s.indexer.weights_proj.weight", ckpt) },
                                     w.in, w.kw, 0, { kIdxDim, idx_heads }));
        const char* knw = nm.f("blk.%d.attn_idx_knorm.weight", l);
        const char* knb = nm.f("blk.%d.attn_idx_knorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, knw, nm.ckpt("%s.indexer.k_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, knb, nm.ckpt("%s.indexer.k_norm.bias", ckpt)));
        w_kn_w = decl_w(b, knw, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_kn_b = decl_w(b, knb, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_kn_w || !w_kn_b) return RAD_E_INVAL;
        op_knorm = rw(b, RAD_OP(b, "layernorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                           RAD_F64("eps", kIdxEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_kn_w, w_kn_b)),
                      { w.kw }, { w.ik });
        op_ikq = rw(b, RAD_OP(b, "dsa_quant",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.ik }, { w.ikq, w.iks });
        op_gate = cast_op(b, T, idx_heads, "bf16", "f32", w.kw, w.gate);
        if (!op_knorm || !op_ikq || !op_gate) return RAD_E_INVAL;

        if (!out_caches->index) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_U8;
            d.n_head_kv = 1;
            d.head_dim = kIdxBytes / 2;        /* 132 B row = 2 * 66 U8 */
            out_caches->index = rad_decl_kv_group(b, nm.f("kv_sdsa_index"), &d);
            if (!out_caches->index) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
            if (rep) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->index));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
        op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                               RAD_INT("block_size", kKvBlock)),
                                    RAD_NOWEIGHTS),
                          { w.ikq, w.iks }, {});
        if (!op_idx_store || rad_kv_block_size(b, out_caches->index) != kKvBlock)
            return RAD_E_INVAL;

        /* 5. Score and select (§4.3-4.4): window 0 makes the scored range keys 0..pos and the
         * selection the plain causal top 2048. */
        if (multi_chunk) {
            const int64_t p_rows = plane_rows(g);
            op_cu_fill = rw(b, RAD_OP(b, "fill",
                                      RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32"),
                                                 RAD_F64("value", -(double)p_rows)),
                                      RAD_NOWEIGHTS),
                            {}, { w.cu_step });
            op_cu_add0 = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32")),
                                      RAD_NOWEIGHTS),
                            { w.cu_step }, { w.cu_part });
            op_cu_add = rw(b, RAD_OP(b, "add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                RAD_STR("dtype", "i32")),
                                     RAD_NOWEIGHTS),
                           { w.cu_part, w.cu_step }, { w.cu_part });
            if (!op_cu_fill || !op_cu_add0 || !op_cu_add) return RAD_E_INVAL;
        }
        op_score = rw(b, RAD_OP(b, "dsa_token_score",
                                RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("n", kIdxDim),
                                           RAD_INT("heads", idx_heads), RAD_INT("window", 0),
                                           RAD_INT("block_size", kKvBlock),
                                           RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                                RAD_NOWEIGHTS),
                      { w.iqq, w.iqs, w.gate }, { w.scores });
        op_select = rw(b, RAD_OP(b, "dsa_token_select",
                                 RAD_PARAMS(RAD_RANGE("M", 1, score_rows), RAD_INT("topk", kTopk),
                                            RAD_INT("window", 0), RAD_INT("block_size", kKvBlock),
                                            RAD_INT("seqs", g.max_seqs)),
                                 RAD_NOWEIGHTS),
                       { w.scores }, { w.slots, w.length });
        if (!op_score || !op_select) return RAD_E_INVAL;
        if (multi_chunk) {
            RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(w.cu_part)));
            RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.cu_part)));
        }

        /* 6. The attention over the selected slots (§3), then wo. The query heads are this rank's
         * columns of qkv, read in place. */
        op_attn = rw(b, RAD_OP(b, "mqa_attn_sparse",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", heads_all / g.world),
                                          RAD_INT("head_dim", kHeadDim),
                                          RAD_INT("block_size", kKvBlock), RAD_F64("scale", kScale),
                                          RAD_STR("dtype", "bf16"),
                                          RAD_STR("kv_dtype", cfg.fp8_kv ? "fp8_ds" : "bf16")),
                               RAD_NOWEIGHTS),
                     { w.qkv, w.slots, w.length }, { w.attn.x });
        if (!op_attn) return RAD_E_INVAL;
        /* The sliced scoring loop reuses the plane; keep the query codes and weights live to it. */
        RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.iqq, w.iqs, w.gate)));
        if (multi_chunk) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.cu_step, w.cu_part)));
        if (w.attn.cq()) RAD_ARCH_TRY(attn_quant.declare(b, g, w.attn, local_q));
        RAD_ARCH_TRY(wo.declare(b, nm, g, nm.f("blk.%d.attn_output", l), embd, local_q,
                                RAD_SHARD_COL, wg, { nm.ckpt("%s.wo.weight", ckpt) }, w.attn,
                                w.out));
        if (g.world > 1 && cfg.reduce_out) {
            op_ar = decl_all_reduce(b, g, w.out);
            if (!op_ar) return RAD_E_INVAL;
        }
        caches = *out_caches;
        return RAD_OK;
    }

    void step(RadCtx* ctx, const RadBatch* batch, bool allow_pf = true) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || cb->block_table_pitch < 1 || ib->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or sequence bounds");
            return;
        }
        if (cb->stream || ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: KV streaming of the sparse-attention caches is not "
                               "implemented");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }

        /* 1-2. q | k | v, and K, V into the core cache before anything reads it. */
        qkv.step(ctx, w.in, w.qkv, T);
        if (allow_pf && (batch->phase == RAD_PHASE_DECODE || batch->draft_pass != 0))
            prefetch_beside(ctx, op_pf_wo_v && T >= pf_wo_v_rows ? op_pf_wo_v : op_pf_wo, wo.w, T);
        RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                    bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                    praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));

        /* 3-5. When every sequence's causal length in this step is at most kTopk (2048), the
         * top-2048 selection takes every causal key 0..pos regardless of indexer scores (§4.4).
         * Still write the indexer key into caches.index so future >2048 steps see the full
         * history, while skipping the indexer query norm/quant/GEMM, head-weight cast, and
         * score launch completely. */
        bool takes_all = false;
        if (!g.w_bf16 && T <= score_rows) {
            if (cb->seqused_h) {
                int64_t max_u = 0;
                for (int64_t s = 0; s < S; ++s)
                    max_u = std::max<int64_t>(max_u, cb->seqused_h[s]);
                takes_all = max_u > 0 && max_u <= kTopk;
            } else if (batch->max_q_len > 0 && batch->max_ctx_len >= 0) {
                takes_all = (int64_t)batch->max_ctx_len + batch->max_q_len <= kTopk;
            }
        }

        if (!takes_all) {
            /* 3. Indexer query. */
            RAD_ISSUE_N(ctx, op_qnorm, T, brows(w.in.x, T), RAD_W(w_qn_w), RAD_W(w_qn_b),
                        brows(w.qin.x, T));
            qin_quant.step(ctx, T);
            idx_wq_b.step(ctx, w.qin, w.iq, T);
            RAD_ISSUE_N(ctx, op_iqq, T * idx_heads, brows(w.iq, T), brows(w.iqq, T * idx_heads),
                        brows(w.iqs, T * idx_heads));
        }

        /* 4. Indexer key into its cache, and (when scoring) the head weights. */
        idx_wkw.step(ctx, w.in, w.kw, T);
        RAD_ISSUE_N(ctx, op_knorm, T, bcol(w.kw, 0, kIdxDim, T), RAD_W(w_kn_w), RAD_W(w_kn_b),
                    brows(w.ik, T));
        RAD_ISSUE_N(ctx, op_ikq, T, brows(w.ik, T), brows(w.ikq, T), brows(w.iks, T));
        RAD_ISSUE_N(ctx, op_idx_store, T, brows(w.ikq, T), brows(w.iks, T),
                    praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer));
        if (!takes_all)
            RAD_ISSUE_N(ctx, op_gate, T, bcol(w.kw, kIdxDim, idx_heads, T), brows(w.gate, T));

        /* 5. Score and select, in plane-sized slices of rows when the step is taller. */
        const int64_t live_cols = std::min<int64_t>(score_cols, ib->block_table_pitch * kKvBlock);
        if (takes_all) {
            RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.slots, T),
                        brows(w.length, T));
        } else if (T <= score_rows) {
            RAD_ISSUE_N(ctx, op_score, T, brows(w.iqq, T * idx_heads), brows(w.iqs, T * idx_heads),
                        brows(w.gate, T), kv_cache(caches.index, layer),
                        praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        bcol_at(w.scores, 0, score_cols, 0, live_cols, T), RAD_NONE);
            RAD_ISSUE_N(ctx, op_select, T, bcol_at(w.scores, 0, score_cols, 0, live_cols, T),
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.slots, T),
                        brows(w.length, T));
        } else {
            if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
            for (int64_t r0 = 0; r0 < T; r0 += score_rows) {
                const int64_t rn = std::min(score_rows, T - r0);
                if (S > 1 && r0 > 0) {
                    const bool first_shift = (r0 == score_rows);
                    const RadOperand cu_src = first_shift ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                                                          : brows(w.cu_part, S + 1);
                    RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                }
                const RadOperand cu_opd = (S > 1 && r0 > 0)
                    ? brows(w.cu_part, S + 1)
                    : praw(batch->cu_seqlens, RAD_I32, S + 1);
                RAD_ISSUE_N(ctx, op_score, rn,
                            brow_slice(w.iqq, r0 * idx_heads, rn * idx_heads, kIdxDim),
                            brow_slice(w.iqs, r0 * idx_heads, rn * idx_heads, 1),
                            brow_slice(w.gate, r0, rn, idx_heads), kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                            praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                            bcol_at(w.scores, 0, score_cols, 0, live_cols, rn), RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, rn, bcol_at(w.scores, 0, score_cols, 0, live_cols, rn),
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                            praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                            brow_slice(w.slots, r0, rn, kTopk), brow_slice(w.length, r0, rn, 1));
            }
        }

        /* 6. Attention, wo, and the reduction. */
        RAD_ISSUE_N(ctx, op_attn, T, bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                    brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T));
        attn_quant.step(ctx, T);
        wo.step(ctx, w.attn, w.out, T);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }
};

} // namespace arch
} // namespace rad
#endif
