/* rad_block_ml5_mtp.h -- NemoChonk-Nano's MTP draft head (`mtp_*`, `mtp_layers.0.*`) as a serial
 * drafter (RAD_DRAFT_SERIAL), around the one SDSA + shortcut-MoE layer the plugin declares with
 * its own blocks (Sdsa, NemoChonkMoe) at layer index n_sub (72).
 *
 * The math is nemochonk-ref/spec/mtp_vision_io.md §1 (ML5's MistralLarge5MTP, vllm-fork
 * vllm/models/mistral/mistral_large5/nvidia/mtp.py):
 *
 *   h   = gather(the trunk's final hidden, norm(wide readout)), at the rows this pass continues
 *         from (§1.4); on rounds 2..depth, the head's own `y` from the round before
 *   e   = embed(the token one position on; the batch builder already shifted token_ids)
 *   x0  = mtp_linear @ concat( RMSNorm(e; mtp_norm_e), RMSNorm(h; mtp_norm_h) )   embedding first
 *   a   = SDSA(RMSNorm(x0; attention_norm))                       NoPE, its own core + index KV
 *   r1  = x0 + a
 *   U   = routed(RMSNorm(x0; shortcut_moe_pre_norm)) + shared(RMSNorm(r1; ffn_norm))
 *   y   = RMSNorm(U + r1; mtp_norm)          logits = y @ output.weight^T (the trunk's head)
 *
 * One residual stream, no wide residual, no shortcut reader: the shortcut is the PRE-attention
 * residual x0 itself (§1.3). `y` is both the logits input and the next round's `h` (§1.3, §1.5).
 * The embedding and the head are the trunk's (no mtp_* embedding or output tensor exists).
 *
 * Passes (RadBatch::draft_pass): a history pass (< 0) runs over every row the trunk step had:
 * every row writes the draft layer's core and index caches, and the shortcut MoE, the final norm
 * and the head run on the proposal rows only (draft_out_ids), gathered to the front of x0 and r1
 * after the attention. A round (> 1) is one row a sequence and runs everything.
 *
 * Declared in three parts around the plugin's Sdsa and NemoChonkMoe, in issue order: `inputs`
 * (gather, embedding, the two input norms, mtp_linear, attention_norm), then the plugin's Sdsa,
 * `join` (the residual add, the proposal-row selection, ffn_norm and shortcut_moe_pre_norm), the
 * plugin's NemoChonkMoe (combine on: routed + shared into its `out`), then `head`.
 *
 * Rounding (recorded for a parity hunt): every rmsnorm rounds once after the gain where the
 * reference rounds the normalised value before it (the trunk's choice too); the fused add+norm's
 * f32 sums (r1, U + r1) are rounded to bf16 before the norm reads them; mtp_linear is a plain bf16
 * GEMM with f32 accumulation (the reference serves an MXFP8 re-quantisation, `qscale_weight`,
 * as it does for the trunk).
 *
 * Coupled drafting (--draft-coupling on, Wire::coupled; --draft-depth adaptive rides it): each
 * pass's logits (the trunk's head, vocab-split at world > 1) go through row_topk 8 (global ids),
 * at world > 1 an all_gather of the ranks' (id, value) pairs and row_topk_merge, so every rank holds
 * the whole vocabulary's top 8; then mtp_couple_propose at the pass's round samples x ~ Q (the
 * softmax of the shortlist) from the staged draw, or keeps the greedy proposal, into column 0 of
 * `didx`, the declared proposal (pitch 8), and records Q in `mtp_couple_state` for the verify. A
 * history pass carries round 1. Uncoupled, the sampler proposes from the logits as before. */
#ifndef RAD_BLOCK_ML5_MTP_H
#define RAD_BLOCK_ML5_MTP_H

#include <arch/rad_linear.h>
#include <arch/rad_draft_head.h>
#include "rad_spechub.h"

#include <cstdio>
#include <string>
#include <vector>

namespace rad {
namespace arch {

struct Ml5Mtp {
    /* The trunk's: its final hidden states and logits, its embedding and head, and the scratch
     * the layer's blocks read and write (the normed activation, the shortcut's, and the branch
     * output both blocks write). */
    struct Wire {
        rad_buf    final_hidden = 0, logits = 0, branch = 0;
        rad_weight token = 0, head = 0;
        ActQ       act{}, route{};
        bool       images = false;   /* the trunk declares the vision tower: image rows merge here too */
        bool       coupled = false;  /* --draft-coupling on: the shortlist and the coupled proposal */
        bool       shortcut_moe = true; /* Nano true (routed reads x0); Flash false (routed reads ffn_norm(r1)) */
        bool       calib = false;    /* RAD_DRAFT_HISTORY calibration pass (all T rows, no proposal) */
        /* Coupled only, optional: the draft head over a frequency-ranked share of the vocabulary
         * (the plugin's draft-vocab option). `head_src` is the trunk head's stored name, `vocab`
         * this rank's token ids, ascending. Empty: the draft head is the trunk's whole head. */
        const char*          head_src = nullptr;
        std::vector<int32_t> vocab;
    };
    static constexpr int64_t kShortlist = 8;   /* the coupling's support (RadMtpCoupleState::ids) */
    static constexpr int kDepth = 3;   /* params.json mtp.depth; --num-speculative-tokens auto */
    static constexpr const char* kPre = "mtp_layers.0";

    Names   nm{ "mtp" };
    Geom    g{};
    Wire    w{};
    int     layer = 72;
    int64_t E = 3072;
    rad_buf hidden = 0, embedding = 0, eh_part = 0, x0 = 0, r1 = 0, tmp = 0, out = 0;
    ActQ    concat{};
    LinearQ eh_lin{};
    rad_weight en = 0, hn = 0, an = 0, fn = 0, sn = 0, norm = 0;
    rad_op op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh_ag = 0;
    rad_op op_resid = 0, op_sel_x = 0, op_back_x = 0, op_sel_r = 0, op_back_r = 0;
    rad_op op_final = 0, op_norm = 0, op_copy = 0, op_head = 0;
    NormQuantPair attn_nq{}, ffn_nq{}, route_nq{};
    /* Coupled only: the shortlist, the coupling planes the engine binds by name, a propose a round. */
    DraftTopK topk{};
    rad_buf   didx = 0, dval = 0, dpair = 0, dgath = 0, couple_draws = 0, couple_state = 0;
    rad_op    op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    /* The shortlist head (Wire::vocab): this rank's rows of the trunk head, read as a row
     * selection; its logits; the ids its columns stand for, uploaded once (upload_vocab). */
    rad_weight sl_head = 0;
    rad_buf    sl_logits = 0, sl_ids = 0;
    rad_op     op_sl_head = 0;
    mutable bool sl_uploaded = false;
    mistrallarge5::ImageRows images{}; /* rad_block_vision.h (included first): the image rows (0: none) */

    /* The scope the head's declared names take: "mtp", under the model's own scope if any. */
    void scope(const char* model_scope) {
        std::string s = model_scope && *model_scope ? std::string(model_scope) + ".mtp" : "mtp";
        nm = Names(s.c_str());
    }

    /* mtp_linear's name map, once: the plugin asks its encoding before declaring anything else
     * of the head (a container without the head answers none). */
    bool eh_mapped = false;
    int map_eh(RadBuilder* b) {
        if (eh_mapped) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, nm.f("eh_proj.weight"), nm.ckpt("mtp_linear.weight")));
        eh_mapped = true;
        return RAD_OK;
    }

    /* The buffers, the weights, and the ops up to the attention's input (`w.act`). */
    int declare_inputs(RadBuilder* b, const Geom& geom, const Wire& wire, int l) {
        g = geom;
        w = wire;
        layer = l;
        E = g.n_embd;
        if (!b || !w.final_hidden || (!w.calib && (!w.logits || !w.head)) || !w.branch || !w.token ||
            !w.act.x || (w.shortcut_moe && !w.route.x) || (!w.calib && g.max_spec < 1) ||
            (w.calib && (g.max_spec != 0 || w.coupled)))
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        hidden = decl_b(b, nm.f("hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("embedding"), RAD_BF16, { T, E });
        concat.x = decl_b(b, nm.f("concat"), RAD_BF16, { T, 2 * E });
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { T, E });
        r1 = decl_b(b, nm.f("r1"), RAD_BF16, { T, E });
        tmp = decl_b(b, nm.f("rows"), RAD_BF16, { T, E });
        out = decl_b(b, nm.f("final"), RAD_BF16, { T, E });
        if (!hidden || !embedding || !concat.x || !x0 || !r1 || !tmp || !out) return RAD_E_INVAL;
        const auto grp = grp_layer(layer);
        auto gain = [&](const char* n, const char* src) {
            const char* name = nm.f("%s", n);
            if (map_copy(b, name, src) < 0) return (rad_weight)0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        };
        en = gain("enorm.weight", "mtp_norm_e.weight");
        hn = gain("hnorm.weight", "mtp_norm_h.weight");
        norm = gain("output_norm.weight", "mtp_norm.weight");
        char bare[64];
        std::snprintf(bare, sizeof bare, "blk.%d.attn_norm.weight", layer);
        an = gain(bare, nm.ckpt("%s.attention_norm.weight", kPre));
        std::snprintf(bare, sizeof bare, "blk.%d.ffn_norm.weight", layer);
        fn = gain(bare, nm.ckpt("%s.ffn_norm.weight", kPre));
        if (w.shortcut_moe) {
            std::snprintf(bare, sizeof bare, "blk.%d.route_norm.weight", layer);
            sn = gain(bare, nm.ckpt("%s.shortcut_moe_pre_norm.weight", kPre));
            if (!sn) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(map_eh(b));
        eh_lin.mapped = true;
        RAD_ARCH_TRY(eh_lin.probe(b, nm, g, "eh_proj", { nm.ckpt("mtp_linear.weight") }));
        const bool shard_eh = g.world > 1 && E % g.world == 0 && (E / g.world) % 16 == 0 &&
                              rad_op_declared(b, "all_gather") != 0;
        eh_part = 0;
        if (shard_eh) {
            eh_part = decl_b(b, nm.f("eh_part"), RAD_BF16, { T, E / g.world });
            if (!eh_part) return RAD_E_INVAL;
        }
        if (eh_lin.probed_i8)
            RAD_ARCH_TRY(concat.declare_qs(b, nm, g, "concat", 2 * E, 0, true, false,
                                           eh_lin.probed_g8));
        if (!en || !hn || !norm || !an || !fn) return RAD_E_INVAL;

        op_prev = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                           RAD_INT("vocab_offset", g.vocab_off)),
                                RAD_WEIGHTS(w.token)),
                      {}, { embedding });
        if (w.images) RAD_ARCH_TRY(images.declare(b, T, E, embedding));
        if (g.world > 1) {
            /* Vocab-split lookup: each token's row comes from one rank, so the sum is exact. */
            op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                                  RAD_RANGE("numel", E, T * E),
                                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", 1),
                                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                                       RAD_NOWEIGHTS),
                             { embedding }, { embedding });
            if (!op_embed_ar) return RAD_E_INVAL;
        }
        op_en = rmsnorm(b, en, embedding, concat.x);
        op_hn = rmsnorm(b, hn, hidden, concat.x);
        op_eh_ag = 0;
        if (shard_eh) {
            const int64_t eh_n = E / g.world;
            RAD_ARCH_TRY(eh_lin.declare(b, nm, g, "eh_proj", eh_n, 2 * E, RAD_SHARD_ROW, grp,
                                        { nm.ckpt("mtp_linear.weight") }, concat, eh_part));
            op_eh_ag = rw(b,
                          RAD_OP(b, "all_gather",
                                 RAD_PARAMS(RAD_INT("world_size", g.world),
                                            RAD_RANGE("numel", eh_n, T * eh_n),
                                            RAD_STR("dtype", "bf16"), RAD_INT("row", eh_n)),
                                 RAD_NOWEIGHTS),
                          { eh_part }, { x0 });
            if (!op_eh_ag) return RAD_E_INVAL;
        } else {
            RAD_ARCH_TRY(eh_lin.declare(b, nm, g, "eh_proj", E, 2 * E, RAD_SHARD_NONE, grp,
                                        { nm.ckpt("mtp_linear.weight") }, concat, x0));
        }
        if (!op_prev || !op_embed || !op_en || !op_hn) return RAD_E_INVAL;
        return attn_nq.declare(b, g, an, x0, w.act, E);
    }

    /* Between the attention (which wrote `w.branch`) and the MoE: r1 = x0 + attention; on a
     * history pass the proposal rows of x0 and r1 gathered to the front; the two MoE inputs. */
    int declare_join(RadBuilder* b) {
        const int64_t T = g.max_tok;
        op_resid = add(b, T, x0, w.branch, r1);
        if (!op_resid) return RAD_E_INVAL;
        if (!w.calib) {
            op_sel_r = select(b, r1);
            op_back_r = cast_op(b, T, E, "bf16", "bf16", tmp, r1);
            if (!op_sel_r || !op_back_r) return RAD_E_INVAL;
            if (w.shortcut_moe) {
                op_sel_x = select(b, x0);
                op_back_x = cast_op(b, T, E, "bf16", "bf16", tmp, x0);
                if (!op_sel_x || !op_back_x) return RAD_E_INVAL;
            }
        }
        RAD_ARCH_TRY(ffn_nq.declare(b, g, fn, r1, w.act, E));
        return w.shortcut_moe ? route_nq.declare(b, g, sn, x0, w.route, E) : RAD_OK;
    }

    /* After the MoE (which wrote routed + shared into `w.branch`): the final add and norm, the
     * output kept as the next round's hidden, the logits, and the drafter's declaration. */
    int declare_head(RadBuilder* b) {
        if (w.calib) {
            RadDrafterDecl dd{};
            dd.name = "mtp";
            dd.kind = RAD_DRAFT_HISTORY;
            dd.depth = 0;
            dd.mask_token = -1;
            return rad_declare_drafter(b, &dd);
        }
        const int64_t T = g.max_tok;
        op_final = add(b, T, w.branch, r1, tmp);
        op_norm = rmsnorm(b, norm, tmp, out);
        op_copy = cast_op(b, T, E, "bf16", "bf16", out, hidden);
        op_head = rw(b, RAD_OP(b, "logits_gemm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                          RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w.head)),
                     { hidden }, { w.logits });
        if (!op_final || !op_norm || !op_copy || !op_head) return RAD_E_INVAL;
        if (w.coupled && !w.vocab.empty()) RAD_ARCH_TRY(declare_shortlist_head(b));
        if (w.coupled) RAD_ARCH_TRY(declare_coupled(b));
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = (int)g.max_spec;
        dd.mask_token = -1;
        if (w.coupled) {
            dd.proposal = didx;
            dd.proposal_pitch = kShortlist;
        }
        return rad_declare_drafter(b, &dd);
    }

    /* The shortlist over a pass's head rows (at most one a sequence) and a propose a round. */
    int declare_coupled(RadBuilder* b) {
        if (g.max_spec < 1 || g.max_spec > RAD_MTP_COUPLE_MAX_ROUNDS) {
            fprintf(stderr, "radiance: mistrallarge5: --draft-coupling couples 1 to %d draft "
                            "rounds; this deployment drafts %lld\n", RAD_MTP_COUPLE_MAX_ROUNDS,
                    (long long)g.max_spec);
            return RAD_E_UNSUPPORTED;
        }
        if (!rad_op_declared(b, "mtp_couple_propose")) {
            fprintf(stderr, "radiance: mistrallarge5: --draft-coupling on: no loaded kernel "
                            "library serves mtp_couple_propose (spechub)\n");
            return RAD_E_UNSUPPORTED;
        }
        const int64_t S = g.max_seqs, R = kShortlist;
        const bool split = g.world > 1;
        didx = decl_b(b, nm.f("didx"), RAD_I32, { S, R });
        dval = decl_b(b, nm.f("dval"), RAD_F32, { S, R });
        if (!didx || !dval) return RAD_E_INVAL;
        if (split) {
            dpair = decl_b(b, nm.f("dpair"), RAD_F32, { S, 2 * R });
            dgath = decl_b(b, nm.f("dgath"), RAD_F32, { S, g.world * 2 * R });
            if (!dpair || !dgath) return RAD_E_INVAL;
        }
        /* The shortlist head's columns are its ids' (row_topk's `ids`): the top-k reports them, and
         * split, its pairs carry them to the merge. */
        topk.ids = sl_ids;
        RAD_ARCH_TRY(topk.declare_merge(b, g, S, sl_head ? (int64_t)w.vocab.size() : g.n_vocab, R,
                                        "f32", "f32", split, sl_head ? sl_logits : w.logits,
                                        didx, dval, dpair, dgath));
        couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                              { S, (int64_t)RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
        couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                              { g.max_spec, S, (int64_t)RAD_MTP_COUPLE_STATE_WORDS },
                              RAD_BUF_PERSIST);
        if (!couple_draws || !couple_state) return RAD_E_INVAL;
        for (int rd = 1; rd <= (int)g.max_spec; ++rd) {
            /* The whole vocabulary: the shortlist holds global ids, g.n_vocab is a rank's. */
            op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                                             RAD_PARAMS(RAD_RANGE("M", 1, S),
                                                        RAD_INT("n_vocab", g.n_vocab_all),
                                                        RAD_INT("round", rd),
                                                        RAD_INT("max_rounds", g.max_spec)),
                                             RAD_NOWEIGHTS),
                                   { didx, dval, couple_draws }, { didx, couple_state });
            if (!op_couple[rd - 1]) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* The draft head over Wire::vocab: the trunk head's rows for those ids (every rank its own
     * share, so each reads |vocab| rows where the split head reads n_vocab), as a row selection
     * of the stored head. The proposal only steers what the verify checks: the trunk's tokens are
     * the trunk head's whatever the drafter proposes, and a token outside the shortlist is a
     * rejected draft, not a different output. */
    int declare_shortlist_head(RadBuilder* b) {
        const int64_t n = (int64_t)w.vocab.size();
        if (!w.head_src || n < 1) return RAD_E_INVAL;
        /* Every plane of the source: bf16 (the trunk's head), or int8 codes with their per-row
         * group scales (a sidecar's draft copy, logits_gemm's int8 head). */
        sl_head = decl_view(b, nm.f("draft_head.weight"), w.head_src, nullptr,
                            weight_codes_dtype(b, w.head_src, RAD_BF16), { n, E },
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        if (!sl_head) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_weight_row_order(b, sl_head, w.vocab.data(), n));
        sl_logits = decl_b(b, nm.f("draft_logits"), RAD_F32, { g.max_logit_rows, n });
        sl_ids = decl_b(b, nm.f("draft_vocab"), RAD_I32, { n }, RAD_BUF_PERSIST);
        if (!sl_logits || !sl_ids) return RAD_E_INVAL;
        op_sl_head = rw(b, RAD_OP(b, "logits_gemm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                             RAD_INT("n_vocab", n), RAD_INT("n_embd", E),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_WEIGHTS(sl_head)),
                        { hidden }, { sl_logits });
        return op_sl_head ? RAD_OK : RAD_E_INVAL;
    }

    /* The shortlist's ids into their device table, once, on the rank's stream ahead of the first
     * pass that reads them (a copy, not an op: no recorded pass replays it). */
    void upload_vocab(RadCtx* c) const {
        if (!sl_ids || sl_uploaded) return;
        void* dst = rad_buf_ptr(c, sl_ids);
        if (!dst || rad_memcpy_async(dst, w.vocab.data(), (int64_t)(w.vocab.size() * 4),
                                     rad_stream(c)) < 0) {
            rad_step_fail(c, "mistrallarge5: the draft vocabulary's table did not upload");
            return;
        }
        sl_uploaded = true;
    }

    /* The rows a pass runs its MoE and head on: the proposal rows of a history pass, every row of
     * a draft round. */
    static int64_t head_rows(const RadBatch* batch, bool calib = false) {
        return (!calib && batch->draft_pass < 0) ? batch->n_draft_out : batch->n_tok;
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                    brows(embedding, T));
        images.step(c, batch, T, E);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * E, brows(embedding, T), RAD_NONE);
        RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat.x, 0, E, T));
        RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat.x, E, E, T));
        if (op_eh_ag) {
            eh_lin.step(c, concat, eh_part, T);
            RAD_ISSUE_N(c, op_eh_ag, T * (E / g.world), brows(eh_part, T), brows(x0, T));
        } else {
            eh_lin.step(c, concat, x0, T);
        }
        attn_nq.step(c, T, an, x0, w.act);
    }
    void step_join(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok, L = head_rows(batch, w.calib);
        RAD_ISSUE_N(c, op_resid, T, brows(x0, T), brows(w.branch, T), brows(r1, T));
        if (!w.calib && batch->draft_pass < 0) {
            const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
            if (w.shortcut_moe) {
                RAD_ISSUE_N(c, op_sel_x, L, RAD_B(x0), ids, brows(tmp, L));
                RAD_ISSUE_N(c, op_back_x, L, brows(tmp, L), brows(x0, L));
            }
            RAD_ISSUE_N(c, op_sel_r, L, RAD_B(r1), ids, brows(tmp, L));
            RAD_ISSUE_N(c, op_back_r, L, brows(tmp, L), brows(r1, L));
        }
        ffn_nq.step(c, L, fn, r1, w.act);
        if (w.shortcut_moe) route_nq.step(c, L, sn, x0, w.route);
    }
    void step_head(RadCtx* c, const RadBatch* batch) const {
        if (w.calib) return;
        const int64_t L = head_rows(batch);
        RAD_ISSUE_N(c, op_final, L, brows(w.branch, L), brows(r1, L), brows(tmp, L));
        RAD_ISSUE_N(c, op_norm, L, brows(tmp, L), RAD_W(norm), brows(out, L));
        RAD_ISSUE_N(c, op_copy, L, brows(out, L), brows(hidden, L));
        if (op_sl_head)
            RAD_ISSUE_N(c, op_sl_head, L, brows(hidden, L), RAD_W(sl_head), brows(sl_logits, L));
        else
            RAD_ISSUE_N(c, op_head, L, brows(hidden, L), RAD_W(w.head), brows(w.logits, L));
        if (!w.coupled) return;
        const int rd = batch->draft_pass < 0 ? 1 : batch->draft_pass;
        if (rd < 1 || rd > (int)g.max_spec) {
            rad_step_fail(c, "mistrallarge5: a coupled MTP pass outside the declared draft depth");
            return;
        }
        topk.step_topk(c, L, op_sl_head ? sl_logits : w.logits, didx, dval, dpair);
        topk.step_merge(c, L, dpair, dgath, didx, dval);
        RAD_ISSUE_N(c, op_couple[rd - 1], L, brows(didx, L), brows(dval, L),
                    praw(batch->seq_ids, RAD_I32, batch->n_seq), brows(couple_draws, L),
                    RAD_B(couple_state));
    }

private:
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf o) const {
        return rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                  { in }, { o });
    }
    rad_op add(RadBuilder* b, int64_t rows, rad_buf a, rad_buf c, rad_buf o) const {
        return rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { a, c }, { o });
    }
    rad_op select(RadBuilder* b, rad_buf src) const {
        return rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { tmp });
    }
};

}  // namespace arch
}  // namespace rad
#endif
