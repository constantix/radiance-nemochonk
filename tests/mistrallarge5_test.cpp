/* mistrallarge5_test.cpp -- Mistral Large 5 (NemoChonk-Nano) plugin declared and stepped against the
 * recording builder of arch_fakes.h.
 *
 * The metadata is the release's params.json as a synthetic config.json would carry it (the keys
 * flattened by dotted path, booleans 1/0), cut to nine sublayers that hold every block kind:
 * `M-M*EMEM-` is GDP + dense FFN, GDP alone, SDSA + shortcut MoE, GDP + shortcut MoE, GDP + dense.
 * The GDP, SDSA and MoE blocks are the real ones (rad_block_gdp.h, rad_block_sdsa.h,
 * rad_block_latent_moe.h); this file checks the schedule, the wide residual's reads and writes,
 * the dense FFN, the embedding and head, the checkpoint name map and the refusals. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include <algorithm>
#include <set>

/* ==================================================================== the plugin under test */
#include "../arch/mistrallarge5/mistrallarge5.cpp"

namespace {

const char* const kRelease72 =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

const char* const k_chonk[][2] = {
    { "hybrid_layer_pattern", "M-M*EMEM-" },
    { "layer_naming_convention", "megatron" },
    { "tied_embeddings", "0" },
    { "nope", "nope" },
    { "ffn_type", "squared_relu" },
    { "squared_relu_tanh_clamp_scale", "16" },
    { "unemb_logits_in_fp32", "1" },
    { "ssmax_scaling", "0" },
    { "lerope", "0" },
    { "dsa.topk", "2048" },
    { "dsa.n_heads", "4" },
    { "dsa.head_dim", "128" },
    { "dsa.rope_head_dim", "0" },
    { "dsa.match_nope", "1" },
    { "dsa.ssmax_scaling", "0" },
    { "dsa.norm_eps", "9.9999999999999995e-07" },
    { "dsa.sharing", "off off off full off off off off off" },
    { "dsa.fp8_indexer", "1" },
    { "dsa.fp8_kv_cache", "1" },
    { "moe.expert_parallel", "1" },
    { "moe.route_every_n", "1" },
    { "moe.first_k_dense_replace", "0" },
    { "moe.num_experts", "512" },
    { "moe.num_experts_per_tok", "10" },
    { "moe.num_expert_groups", "1" },
    { "moe.num_expert_groups_per_tok", "1" },
    { "moe.routed_scale", "3.1600000000000001" },
    { "moe.expert_hidden_dim", "4096" },
    { "moe.num_shared_experts", "1" },
    { "moe.expert_latent_dim", "768" },
    { "moe.expert_latent_rms_norm", "1" },
    { "moe.shortcut_moe_pos1", "1" },
    { "moe.experts_fake_quant", "mxfp4" },
    { "moe.renorm_strategy", "NORMALIZED_SIGMOID" },
    { "moe.use_load_balancing_bias", "1" },
    { "moe.router_bias_space", "score" },
    { "gdp.n_qk_heads", "24" },
    { "gdp.n_v_heads", "24" },
    { "gdp.qk_head_dim", "128" },
    { "gdp.v_head_dim", "64" },
    { "gdp.conv_kernel_size", "4" },
    { "gdp.output_gate", "mamba2" },
    { "gdp.decay.activation", "softplus" },
    { "gdp.num_householder", "3" },
    { "residual.wide_residual.num_residuals", "3" },
    { "residual.wide_residual.wide_embedding", "0" },
    { "residual.wide_residual.write_init_scale", "0.01" },
    { "residual.wide_residual.retention.init", "0.999" },
    { "residual.wide_residual.retention.max_forget", "0.10000000000000001" },
    { "mtp.n_layers", "1" },
    { "mtp.depth", "3" },
    { "mtp.shortcut_moe", "1" },
};

/* The metadata as rad-info --meta would print a container converted with it. */
struct Chonk {
    MetaKV kv;
    Chonk() : kv(base()) {
        for (const auto& p : k_chonk) kv.set(p[0], p[1]);
    }
    static RadModelMeta base() {
        RadModelMeta m{};
        m.arch_id     = "mistrallarge5";
        m.name        = "test-nemochonk-nano-c9";
        m.quant       = "";
        m.n_layers    = 9;
        m.n_embd      = 3072;
        m.n_head      = 16;
        m.n_head_kv   = 1;
        m.head_dim    = 256;
        m.n_ff        = 12288;
        m.n_vocab     = 262144;
        m.n_ctx_train = 1048576;
        m.rms_eps     = 1e-5f;
        m.rope_theta  = 10000.0f;
        m.rope_scale  = 1.0f;
        return m;
    }
    /* The release's own 72-sublayer schedule. */
    Chonk& release() {
        kv.m.n_layers = 72;
        kv.set("hybrid_layer_pattern", kRelease72);
        std::string sh;
        for (const char* p = kRelease72; *p; ++p) sh += std::string(sh.empty() ? "" : " ") +
                                                       (*p == '*' ? "full" : "off");
        kv.set("dsa.sharing", sh.c_str());
        return *this;
    }
    const RadModelMeta* meta() { return kv.meta(); }
};

/* The release as stored: every trunk weight plain bf16, the routed experts OCP MXFP4 (E2M1 + E8M0
 * per 32, U8 codes beside their scales). */
void native_encs(RadBuilder& b) {
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
               { "", rad_enc_plain(RAD_BF16) } };
}

/* The IQ8R recipe's trunk: the dense FFN's linears int8 with a u8 scale per (row, 256 of K) under
 * a bf16 one a row, every 128 of K rotated; everything else bf16. */
void iq8r_encs(RadBuilder& b) {
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps }, { "ffn.ffn.", iq8r },
               { "ffn_up.", iq8r }, { "ffn_down.", iq8r }, { "", rad_enc_plain(RAD_BF16) } };
}

int count_ops(const RadBuilder& b, const char* op) {
    int n = 0;
    for (const RecOp& o : b.ops) n += o.op == op && o.resolved;   /* a refused probe is no op */
    return n;
}
int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)(i + 1);
    return 0;
}
/* The checkpoint sources the name maps read, and whether any source starts with `prefix`. */
std::set<std::string> sources(const RadBuilder& b) {
    std::set<std::string> s;
    for (const RecMap& m : b.maps)
        for (const std::string& q : m.src) s.insert(q);
    return s;
}
bool any_source_under(const RadBuilder& b, const std::string& prefix) {
    for (const std::string& q : sources(b))
        if (q.rfind(prefix, 0) == 0) return true;
    return false;
}

const std::set<std::string>& libref_vocab() {
    static std::set<std::string> v;
    static bool tried = false;
    if (tried) return v;
    tried = true;
    for (const auto& [op, _] : load_kernel_schemas({ "libref.so" }).ops) v.insert(op);
    return v;
}

}  // namespace

/* The release's pattern is 40 blocks: 32 GDP, 8 SDSA, 4 dense FFNs, 28 shortcut MoEs, with
 * skeleton.md §2.4's indices: block 3 is `*E` at sublayer 5 with its MoE under 5, block 38 is
 * `M-` at 68 with its FFN under 69, block 6 a GDP with no FFN. */
TEST(mistrallarge5_reads_the_release_schedule) {
    Chonk f;
    f.release();
    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)72);
    CHECK_EQ(s.blocks.size(), (size_t)40);
    CHECK_EQ(s.n_gdp, 32);
    CHECK_EQ(s.n_sdsa, 8);
    CHECK_EQ(s.n_dense, 4);
    CHECK_EQ(s.n_moe, 28);
    REQUIRE(s.blocks.size() == 40);
    CHECK_EQ(s.blocks[3].mixer, '*');
    CHECK_EQ(s.blocks[3].mix, 5);
    CHECK_EQ(s.blocks[3].ffn, 'E');
    CHECK_EQ(s.blocks[3].ffn_at, 5);
    CHECK_EQ(s.blocks[6].mix, 11);
    CHECK_EQ((int)s.blocks[6].ffn, 0);
    CHECK_EQ(s.blocks[38].mix, 68);
    CHECK_EQ(s.blocks[38].ffn, '-');
    CHECK_EQ(s.blocks[38].ffn_at, 69);
    CHECK_EQ(s.blocks[39].ffn_at, 71);
    std::vector<int> sdsa;
    for (const auto& bl : s.blocks)
        if (bl.mixer == '*') sdsa.push_back(bl.mix);
    CHECK(sdsa == std::vector<int>({ 5, 12, 21, 30, 39, 48, 57, 64 }));
    CHECK_EQ(s.wr.streams, (int64_t)3);
    CHECK_NEAR(s.wr.max_forget, 0.1, 1e-12);
    CHECK_EQ(s.moe.shared_ff, (int64_t)4096);
}

/* The cut at one, two and four ranks: declare, then a mixed step (two decode rows and an 8-token
 * prompt) is lint-clean. The wide residual reads once per mixer, once per FFN, and once more for a
 * shortcut MoE's route (the router's input). The five blocks are 4 GDP and 1 SDSA mixer, and
 * 2 dense and 2 shortcut MoE FFNs: 5 + 4 + 2 = 11 reads, plus the final readout, 12. Writes are
 * one per mixer and one per FFN, 5 + 4 = 9. On this bf16 trunk each write and the reads after it
 * are one junction (wres_write_read_rmsnorm): one in front of each mixer (5, the first with no
 * write, the two shortcut blocks' with the route as a second port), one in front of each FFN (4)
 * and the readout's (1), so 10 junctions carry the 12 ports and 9 writes, and no separate read,
 * write or port norm is left. One hc_enter, and the two MoE writes take the shared expert's
 * output as `u2`. At two ranks the 9 writing junctions fold the all-reduce of their branch in
 * (ar_wres_write_read_rmsnorm, WideWrite::red): the MoE's shared output is the reduced one. */
TEST(mistrallarge5_declares_and_steps_lint_clean) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            const RadBuildCtx ctx = build_ctx(rank, world);
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK(mistrallarge5::models[rank]->g.w_bf16);
            CHECK_EQ(count_ops(b, "wres_read"), 0);
            CHECK_EQ(count_ops(b, "wres_write"), 0);
            const int n_arw = world == 2 ? 9 : world == 4 ? 7 : 0;
            const int extra_arw = world == 4 ? n_arw : 0;   /* 4-rank wide declares prefill fallback too */
            CHECK_EQ(count_ops(b, "wres_write_read_rmsnorm"), world == 4 ? 10 : 10 - n_arw);
            CHECK_EQ(count_ops(b, "ar_wres_write_read_rmsnorm"), n_arw);
            CHECK_EQ(count_ops(b, "hc_enter"), 1);
            const int s = buf_named(b, "wres"), b2 = buf_named(b, "mistrallarge5_moe.shared_out");
            const int br = buf_named(b, "branch"), rt = buf_named(b, "route_normed");
            REQUIRE(s != 0 && b2 != 0 && br != 0 && rt != 0);
            CHECK_EQ(b.bufs[(size_t)s - 1].d.shape[1], (int64_t)3 * 3072);
            int u2 = 0, writes = 0, second = 0, stream_writes = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "wres_write_read_rmsnorm" || o.op == "ar_wres_write_read_rmsnorm") {
                    for (rad_buf r : o.reads) {
                        u2 += r == (rad_buf)b2;
                        writes += r == (rad_buf)br;
                    }
                    for (rad_buf w : o.writes) {
                        second += w == (rad_buf)rt;
                        stream_writes += w == (rad_buf)s;
                    }
                }
            CHECK_EQ(u2, 2);
            CHECK_EQ(writes, 9 + extra_arw);
            CHECK_EQ(stream_writes, 9 + extra_arw);
            CHECK_EQ(second, world == 4 ? 3 : 2);
            /* The dense FFN is tensor-parallel (NemoChonkDense): its w1 output is this rank's
             * 12288 / world slice. */
            const int up = buf_named(b, "mistrallarge5_dense.up");
            REQUIRE(up != 0);
            CHECK_EQ(b.bufs[(size_t)up - 1].d.shape[1], (int64_t)12288 / world);
            /* The all-reduces at world > 1, one per reduction the real graph makes: the vocab
             * embedding's (exact), each shortcut MoE's latent sum (MoeQ, no_reduce 0), and one per
             * write junction's branch (WideWrite::red: each mixer's output, each dense FFN's,
             * each MoE's shared expert's; tensor-parallel). This cut has 1 + 2 + (5 + 2 + 2); at
             * two ranks the junctions' 9 are folded into ar_wres_write_read_rmsnorm. */
            mistrallarge5::Shape s9;
            REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
            const int n_red = s9.n_gdp + s9.n_sdsa + s9.n_moe + s9.n_dense;
            CHECK_EQ(n_red, 9);
            CHECK_EQ(count_ops(b, "all_reduce"),
                     world > 1 ? 1 + s9.n_moe + (world == 2 ? 0 : n_red) : 0);
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            const auto issued = issued_ops(b, *v[0]);
            CHECK_EQ(count_issued(issued, "wres_read"), 0);
            CHECK_EQ(count_issued(issued, "wres_write"), 0);
            CHECK_EQ(count_issued(issued, "wres_write_read_rmsnorm"), 10 - n_arw);
            CHECK_EQ(count_issued(issued, "ar_wres_write_read_rmsnorm"), n_arw);
            CHECK_EQ(count_issued(issued, "logits_gemm"), 1);
        }
}

/* Two ranks with no library serving the fused junction (ar_wres_write_read_rmsnorm refused): each
 * write junction issues its branch's all_reduce, then the plain junction, in that order, and the
 * blocks still hand their reductions over (none doubled). */
TEST(mistrallarge5_junction_reduces_unfused) {
    Chonk f;
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        native_encs(b);
        b.refuse.insert("ar_wres_write_read_rmsnorm");
        const RadBuildCtx ctx = build_ctx(rank, 2);
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_ops(b, "ar_wres_write_read_rmsnorm"), 0);
        CHECK_EQ(count_ops(b, "wres_write_read_rmsnorm"), 10);
        mistrallarge5::Shape s9;
        REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
        CHECK_EQ(count_ops(b, "all_reduce"),
                 1 + s9.n_moe + s9.n_gdp + s9.n_sdsa + s9.n_moe + s9.n_dense);
        auto trunk = kit(b, { 1, 1 }, { 8 });
        auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, 2);
        CHECK_PASSES(b, v);
        const auto issued = issued_ops(b, *v[0]);
        int pairs = 0;
        for (size_t k = 0; k + 1 < issued.size(); ++k)
            pairs += issued[k] == "all_reduce" && issued[k + 1] == "wres_write_read_rmsnorm";
        CHECK_EQ(pairs, 9);
    }
}

/* The checkpoint side of the name map follows skeleton.md §7: the mixer's ports under its own
 * index, a dense FFN's under the `-` index, every MoE tensor of a shortcut block under the MIXER's
 * index and nothing under the `E` index; the top-level embedding, readout, norm and untied head. */
TEST(mistrallarge5_maps_mistral_checkpoint_names) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    const RadBuildCtx ctx = build_ctx(0, 1);
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    const std::set<std::string> src = sources(b);
    for (const char* n : {
             "tok_embeddings.weight", "output.weight", "norm.weight",
             "wide_residual_readout.read_logit",
             "layers.0.attention_connection.reader.read_logit", "layers.0.attention_norm.weight",
             "layers.0.attention_connection.writer.write_logit",
             "layers.0.attention_connection.writer.discount.retention_logit",
             "layers.1.ffn_connection.reader.read_logit", "layers.1.ffn_norm.weight",
             "layers.1.ffn_connection.writer.write_logit",
             "layers.1.ffn_connection.writer.discount.retention_logit",
             "layers.1.ffn.ffn.w1.weight", "layers.1.ffn.ffn.w2.weight",
             "layers.3.shortcut_moe_reader.read_logit", "layers.3.shortcut_moe_pre_norm.weight",
             "layers.3.ffn_connection.reader.read_logit", "layers.3.ffn_norm.weight",
             "layers.3.gate.weight", "layers.3.router_biases",
             "layers.3.attention.indexer.wq_b.weight", "layers.5.gate.weight",
             "layers.2.attention.wk.weight", "layers.8.ffn.ffn.w2.weight" }) {
        if (!src.count(n)) fprintf(stderr, "    no map reads '%s'\n", n);
        CHECK(src.count(n) == 1);
    }
    for (const char* none : { "layers.4.", "layers.6." }) {
        if (any_source_under(b, none)) fprintf(stderr, "    something maps under '%s'\n", none);
        CHECK(!any_source_under(b, none));
    }
    /* Nothing reads the MX scales beside the bf16 trunk, the MTP head or the vision tower. */
    for (const std::string& q : src) {
        CHECK(q.find("qscale_weight") == std::string::npos);
        CHECK(q.rfind("mtp_", 0) != 0);
        CHECK(q.rfind("vision_encoder", 0) != 0);
    }
}

/* The IQ8R recipe's trunk at one and two ranks: the dense FFN runs int8 GEMMs, its slice is whole
 * 256-column groups, and a step is lint-clean. */
TEST(mistrallarge5_serves_an_iq8r_trunk) {
    Chonk f;
    for (int spec : { 0, 3 })   /* 3: with the MTP head, its linears bf16 */
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = spec;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            CHECK_EQ(mistrallarge5::models[rank]->have_mtp, spec > 0);
            CHECK(mistrallarge5::models[rank]->trunk_i8);
            CHECK(!mistrallarge5::models[rank]->g.w_bf16);
            int q = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "gemm_nt_q")
                    for (const RecParam& p : o.p) q += p.key == "dtype";
            CHECK_EQ(q, 4);   /* two dense FFNs of two linears */
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            if (spec) {
                /* The trunk as a 4-row prefill chunk a sequence (the verify form:
                 * mistrallarge5_steps_a_speculative_verify_in_the_anchor_form). */
                auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
                auto his = history_pass(b, *ver);
                auto r2 = round_pass(b, 2, 2);
                auto w = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                    rank, world);
                CHECK_PASSES(b, w);
            }
        }
}

/* The IQ8R-head recipe (nemochonk-nano-iq8r-head.recipe): the trunk as above and output.weight int8
 * with a bf16 scale per (row, 128 of K), unrotated. The head is declared at int8 at one and two
 * ranks, with and without the MTP head, and the draft reads the same declared head as the trunk. */
TEST(mistrallarge5_serves_an_int8_head) {
    Chonk f;
    for (int spec : { 0, 3 })
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iq8r_encs(b);
            /* The entries match by substring, first wins: attn_output must not take the head's. */
            b.encs.insert(b.encs.begin(),
                          { { "attn_output.weight", rad_enc_plain(RAD_BF16) },
                            { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) } });
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = spec;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const mistrallarge5::Model& m = *mistrallarge5::models[rank];
            CHECK_EQ(b.weights[m.head - 1].d.dtype, (uint32_t)RAD_I8);
            CHECK(m.trunk_i8);
            if (spec) {
                CHECK(m.have_mtp);
                CHECK_EQ(m.mtp.w.head, m.head);   /* one head, the draft's and the trunk's */
            }
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, world);
            CHECK_PASSES(b, v);
            if (spec) {
                auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
                auto his = history_pass(b, *ver);
                auto r2 = round_pass(b, 2, 2);
                auto w = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                    rank, world);
                CHECK_PASSES(b, w);
            }
        }
}

/* Every op the skeleton (with the placeholders) declares is in libref's vocabulary, so a CPU-only
 * engine could start it: the wide-residual ops included. */
TEST(mistrallarge5_declares_on_librefs_vocabulary) {
    const std::set<std::string>& vocab = libref_vocab();
    if (vocab.empty()) ARTIFACT_MISSING("libref.so under $RADIANCE_HOME/kernels");
    CHECK(vocab.count("wres_read") == 1);
    CHECK(vocab.count("wres_write") == 1);
    CHECK(vocab.count("wres_write_read_rmsnorm") == 1);
    Chonk f;
    for (int spec : { 0, 3 }) {
        RadBuilder b;
        native_encs(b);
        b.vocab = &vocab;
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = spec;   /* 3: the MTP head too */
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        for (const auto& op : b.asked_undeclared) fprintf(stderr, "    asks for '%s'\n", op.c_str());
        CHECK(b.asked_undeclared.empty());
    }
}

/* The engine's arena levels declare again at a smaller max_tok and must get the same graph. */
TEST(mistrallarge5_sizing_declares_match_the_real_graph) {
    Chonk f;
    for (int world : { 1, 2 }) {
        RadBuildCtx c = build_ctx(0, world);
        c.max_tok = 4096;
        c.max_seqs = 16;
        RadBuilder full;
        native_encs(full);
        REQUIRE_EQ(mistrallarge5::declare(&full, f.meta(), &c), RAD_OK);
        RadBuildCtx p = c;
        p.max_tok = 256;
        p.shape_probe = 1;
        RadBuilder small;
        native_encs(small);
        REQUIRE_EQ(mistrallarge5::declare(&small, f.meta(), &p), RAD_OK);
        REQUIRE_EQ(small.ops.size(), full.ops.size());
        int differ = 0;
        for (size_t i = 0; i < full.ops.size(); ++i) {
            if (small.ops[i].op != full.ops[i].op) { ++differ; continue; }
            for (size_t k = 0; k < full.ops[i].p.size() && k < small.ops[i].p.size(); ++k) {
                const RecParam& a = full.ops[i].p[k];
                const RecParam& q = small.ops[i].p[k];
                if (a.kind == RAD_P_RANGE) continue;
                differ += a.ival != q.ival || a.sval != q.sval || a.dval != q.dval;
            }
        }
        CHECK_EQ(differ, 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
    }
}

/* What the release does not have is refused by name, never served approximately. */
TEST(mistrallarge5_refuses_unsupported_variants) {
    const struct {
        const char* key;
        const char* val;
    } bad[] = {
        { "tied_embeddings", "1" },
        { "residual.wide_residual.wide_embedding", "1" },
        { "residual_in_fp32", "1" },
        { "softmax_tanh_gating", "30" },
        { "hybrid_layer_pattern", "M-E*EMEM-" },     /* an FFN after an FFN */
        { "hybrid_layer_pattern", "M-M*EMEMX" },     /* an unknown symbol */
        { "hybrid_layer_pattern", "M-M*EMEM" },      /* 8 sublayers, num_hidden_layers 9 */
        { "dsa.rope_head_dim", "64" },
        { "dsa.sharing", "off off off off full off off off off" },
        { "moe.renorm_strategy", "SOFTMAX" },
        { "moe.router_bias_space", "bogus" },
        { "gdp.decay.lower_bound", "1.0" },
        { "moe.num_expert_groups", "8" },
        { "moe.shortcut_moe_pos1", "0" },
        { "moe.expert_latent_rms_norm", "0" },
        { "moe.num_experts", "1024" },
        { "gdp.output_gate", "sigmoid" },
        { "gdp.decay.activation", "exp" },
        { "ffn_type", "swiglu" },
        { "layer_naming_convention", "hf" },
        { "residual.wide_residual.retention.max_forget", "1.5" },
        /* Object-valued settings arrive only as dotted children (checkpoint.cpp flatten_json). */
        { "yarn.factor", "4" },
        { "llama_4_scaling.beta", "0.1" },
        { "kv_sharing.source_layers_str", "0" },
        { "residual.residual_discount.init", "0.5" },
        { "lerope.factor", "2" },
        { "ssmax_scaling.scale", "1" },
        { "yarn", "1" },
    };
    for (const auto& e : bad) {
        Chonk f;
        f.kv.set(e.key, e.val);
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 1);
        const int rc = stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); });
        if (rc != RAD_E_UNSUPPORTED) fprintf(stderr, "    %s=%s: %d\n", e.key, e.val, rc);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
    /* Three ranks, speculation (no MTP yet), and a trunk that is neither bf16 nor int8. */
    {
        Chonk f;
        RadBuilder b;
        native_encs(b);
        const RadBuildCtx ctx = build_ctx(0, 3);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    {
        /* Speculation with a checkpoint that carries no MTP head. */
        Chonk f;
        f.kv.set("mtp.n_layers", "0");
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
    /* An MTP head other than the release's is refused by name. */
    for (const auto& e : std::initializer_list<std::pair<const char*, const char*>>{
             { "mtp.n_layers", "2" }, { "mtp.norm_strategy", "eagle" }, { "mtp.is_moe", "0" },
             { "mtp.shortcut_moe", "bogus" }, { "mtp.dsa.n_heads", "8" },
             { "mtp.nope", "rope" }, { "mtp.dsa.topk", "1024" },
             { "mtp.dsa.sharing", "full" }, { "mtp.dspark.n_layers", "1" } }) {
        Chonk f;
        f.kv.set(e.first, e.second);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        const int rc = stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); });
        if (rc != RAD_E_UNSUPPORTED) fprintf(stderr, "    %s=%s: %d\n", e.first, e.second, rc);
        CHECK_EQ(rc, (int)RAD_E_UNSUPPORTED);
    }
    {
        Chonk f;
        RadBuilder b;   /* no encodings: the trunk's form is unknown */
        const RadBuildCtx ctx = build_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
                 (int)RAD_E_UNSUPPORTED);
    }
}

TEST(mistrallarge5_probe_opts_into_shape_probes) {
    Chonk f;
    RadArchProbe pr{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.shape_probe_ok, 1);
    /* The metadata states the head (mtp.n_layers 1, mtp.depth 3): num-speculative-tokens `auto`
     * resolves to its depth, and a serial head serves any other (not fixed). */
    CHECK_EQ(pr.draft_depth, 3);
    CHECK_EQ(pr.draft_depth_fixed, 0);
    /* No head, no depth. */
    Chonk g;
    g.kv.set("mtp.n_layers", "0");
    RadArchProbe p0{};
    REQUIRE_EQ(mistrallarge5::probe(g.meta(), &p0), RAD_OK);
    CHECK_EQ(p0.draft_depth, 0);
}

/* The MTP head at one, two and four ranks: a serial drafter of depth 3 around one more SDSA and
 * shortcut MoE at layer 9 (the cut's n_sub), its tensors under mtp_* and mtp_layers.0, its names
 * under the `mtp` scope; a trunk step of three sequences of 4 rows (a prefill chunk: the verify
 * form is refused), the history pass over it and rounds 2 and 3 are lint-clean. */
/* The checkpoint's caches (dsa.fp8_kv_cache 1, mtp.dsa.fp8_kv_cache 0, as the release states): at
 * --kv-cache-dtype fp8 the trunk's SDSA layers store the 528-byte FP8 row and the MTP head a bf16
 * [K | V] row in a core group of its own, the indexer group shared; without the flag both are bf16
 * in one group. Both step lint-clean. */
TEST(mistrallarge5_mtp_head_keeps_its_bf16_cache_beside_an_fp8_trunk) {
    for (const bool fp8 : { true, false }) {
        Chonk f;
        f.kv.set("dsa.fp8_kv_cache", "1");
        f.kv.set("mtp.dsa.fp8_kv_cache", "0");
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, 1);
        ctx.max_spec = 3;
        if (fp8) ctx.kv_dtype = RAD_F8E4M3;
        REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
        mistrallarge5::Shape s9;
        REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s9), RAD_OK);
        CHECK_EQ(count_ops(b, "kv_store_fp8ds"), fp8 ? s9.n_sdsa : 0);
        CHECK_EQ(count_ops(b, "kv_store"), fp8 ? 1 : s9.n_sdsa + 1);
        int core = 0, core_u8 = 0, index = 0;
        for (const RecKV& k : b.kv_groups) {
            if (k.name.find("kv_sdsa_core") != std::string::npos) {
                ++core;
                core_u8 += k.d.dtype == RAD_U8;
            }
            index += k.name.find("kv_sdsa_index") != std::string::npos;
        }
        CHECK_EQ(core, fp8 ? 2 : 1);
        CHECK_EQ(core_u8, fp8 ? 1 : 0);
        CHECK_EQ(index, 1);
        auto trunk = kit(b, { 1, 1 }, { 8 });
        auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, 0, 1);
        CHECK_PASSES(b, v);
    }
}

TEST(mistrallarge5_declares_and_steps_the_mtp_head) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK(m.have_mtp);
            CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_SERIAL);
            CHECK_EQ(b.drafter.depth, 3);
            CHECK_EQ(b.drafter_name, std::string("mtp"));
            /* The trunk's 1 SDSA layer and the head's, the trunk's 2 MoEs and the head's. */
            CHECK_EQ(count_ops(b, "mqa_attn_sparse"), 2);
            CHECK_EQ(count_ops(b, "dsa_index_store"), 2);
            CHECK_EQ(count_ops(b, "logits_gemm"), 2);
            /* The head reads no wide residual: the trunk's 10 junctions only (9 with the all-reduce
             * folded in at two ranks). */
            CHECK_EQ(count_ops(b, "wres_write_read_rmsnorm") +
                         count_ops(b, "ar_wres_write_read_rmsnorm"),
                     world == 4 ? 17 : 10);
            const std::set<std::string> src = sources(b);
            for (const char* n : {
                     "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                     "mtp_layers.0.attention_norm.weight", "mtp_layers.0.ffn_norm.weight",
                     "mtp_layers.0.shortcut_moe_pre_norm.weight",
                     "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wo.weight",
                     "mtp_layers.0.attention.indexer.wq_b.weight",
                     "mtp_layers.0.attention.indexer.k_norm.bias", "mtp_layers.0.gate.weight",
                     "mtp_layers.0.router_biases", "mtp_layers.0.routed_expert_down_proj.weight",
                     "mtp_layers.0.routed_expert_norm.weight",
                     "mtp_layers.0.routed_expert_up_proj.weight",
                     "mtp_layers.0.shared_experts.w1.weight",
                     "mtp_layers.0.shared_experts.w2.weight" }) {
                if (!src.count(n)) fprintf(stderr, "    no map reads '%s'\n", n);
                CHECK(src.count(n) == 1);
            }
            CHECK(any_source_under(b, "mtp_layers.0.experts."));
            /* No mtp_* embedding or head: the trunk's are shared. */
            for (const std::string& q : src) {
                CHECK(q.find("qscale_weight") == std::string::npos);
                CHECK(q.rfind("mtp_tok", 0) != 0 && q.rfind("mtp_output", 0) != 0);
            }
            CHECK(buf_named(b, "mtp.hidden") != 0);

            auto ver = kit(b, {}, std::vector<int>(3, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2 = round_pass(b, 3, 2);
            auto r3 = round_pass(b, 3, 3);
            auto v = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get(), r3.get() },
                                rank, world);
            CHECK_PASSES(b, v);
            REQUIRE(v.size() == 4);
            /* The first pass is the trunk; the history pass runs the head's attention over all
             * twelve rows and its MoE and head over the three proposal rows; a round, one a
             * sequence. */
            CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 1);
            for (size_t p = 1; p < 4; ++p) {
                const auto is = issued_ops(b, *v[p]);
                CHECK_EQ(count_issued(is, "wres_write_read_rmsnorm"), 0);
                CHECK_EQ(count_issued(is, "mqa_attn_sparse"), 1);
                CHECK_EQ(count_issued(is, "logits_gemm"), 1);
                CHECK_EQ(count_issued(is, "gather_rows"), p == 1 ? 3 : 0);
            }
        }
}

/* --draft-coupling on (RadBuildCtx::draft_coupling): the head's logits through row_topk 8 over the
 * rank's vocabulary slice (global ids), at world > 1 the all_gather of the pairs and
 * row_topk_merge, then mtp_couple_propose a round; the drafter's proposal is the shortlist's
 * column 0 at pitch 8, and the coupling planes the engine binds by name are declared at
 * [rounds, seqs, state words] and [seqs, draw words]. The history pass carries round 1, each round
 * its own propose. Without a library serving mtp_couple_propose the head refuses to declare
 * rather than serve uncoupled. */
TEST(mistrallarge5_couples_the_mtp_head) {
    Chonk f;
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            ctx.draft_coupling = 1;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const int didx = buf_named(b, "mtp.didx");
            REQUIRE(didx != 0);
            CHECK_EQ((int)b.drafter.proposal, didx);
            CHECK_EQ(b.drafter.proposal_pitch, (int64_t)8);
            const int st = buf_named(b, "mtp.mtp_couple_state");
            const int dr = buf_named(b, "mtp.mtp_couple_draws");
            REQUIRE(st != 0 && dr != 0);
            CHECK_EQ(b.bufs[(size_t)st - 1].d.rank, 3u);
            CHECK_EQ(b.bufs[(size_t)st - 1].d.shape[0], (int64_t)3);
            CHECK_EQ(b.bufs[(size_t)st - 1].d.shape[2], (int64_t)RAD_MTP_COUPLE_STATE_WORDS);
            CHECK_EQ(b.bufs[(size_t)dr - 1].d.shape[1], (int64_t)RAD_MTP_COUPLE_DRAW_WORDS);
            CHECK_EQ(count_ops(b, "mtp_couple_propose"), 3);
            CHECK_EQ(count_ops(b, "row_topk"), 1);
            CHECK_EQ(count_ops(b, "row_topk_merge"), world > 1 ? 1 : 0);
            const RecOp* tk = find_op(b, "row_topk");
            CHECK_EQ(pint(tk, "R"), 8);
            if (world > 1) CHECK(param(tk, "vocab_off") != nullptr);
            for (int rd = 1; rd <= 3; ++rd)
                CHECK_EQ(pint(find_op(b, "mtp_couple_propose", rd - 1), "round"), rd);

            auto ver = kit(b, {}, std::vector<int>(3, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2 = round_pass(b, 3, 2);
            auto r3 = round_pass(b, 3, 3);
            auto v = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get(), r3.get() },
                                rank, world);
            CHECK_PASSES(b, v);
            REQUIRE(v.size() == 4);
            CHECK_EQ(count_issued(issued_ops(b, *v[0]), "mtp_couple_propose"), 0);
            for (size_t p = 1; p < 4; ++p) {
                const auto is = issued_ops(b, *v[p]);
                CHECK_EQ(count_issued(is, "row_topk"), 1);
                CHECK_EQ(count_issued(is, "row_topk_merge"), world > 1 ? 1 : 0);
                CHECK_EQ(count_issued(is, "mtp_couple_propose"), 1);
            }
        }
    /* No library serves the propose: refused, not served uncoupled. */
    RadBuilder b;
    native_encs(b);
    b.undeclared.insert("mtp_couple_propose");
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    ctx.draft_coupling = 1;
    CHECK(mistrallarge5::declare(&b, f.meta(), &ctx) != RAD_OK);
}

/* The head's part of the graph is the same at a sizing declare's smaller max_tok: the ops it
 * adds, by kind and parameter (ranges aside), at 4096 and at 256 rows. */
TEST(mistrallarge5_mtp_head_is_the_same_at_sizing_declares) {
    Chonk f;
    auto head_ops = [&](int64_t max_tok, int probe) -> std::vector<std::string> {
        std::vector<std::string> out;
        for (int spec : { 0, 3 }) {
            RadBuildCtx c = build_ctx(0, 1);
            c.max_tok = max_tok;
            c.max_seqs = 16;
            c.max_spec = spec;
            c.shape_probe = probe;
            RadBuilder b;
            native_encs(b);
            CHECK_EQ(mistrallarge5::declare(&b, f.meta(), &c), RAD_OK);
            if (!spec) { out.assign(b.ops.size(), ""); continue; }
            std::vector<std::string> all;
            for (const RecOp& o : b.ops) {
                std::string k = o.op;
                for (const RecParam& p : o.p)
                    if (p.kind != RAD_P_RANGE) k += "|" + p.key + "=" + std::to_string(p.ival) + p.sval;
                all.push_back(k);
            }
            /* The head is declared last: its ops are the tail past the trunk's. */
            const size_t trunk = out.size();
            out.assign(all.begin() + (std::ptrdiff_t)std::min(trunk, all.size()), all.end());
        }
        return out;
    };
    const auto full = head_ops(4096, 0), small = head_ops(256, 1);
    CHECK(!full.empty());
    /* Sdsa declares its sliced-scoring cu ops (an i32 fill and two adds) whenever max_seqs > 1,
     * whatever max_tok is, so the head's op list is identical at both sizes. */
    CHECK_EQ(full.size(), small.size());
    CHECK(full == small);
}

/* A container converted without the head (--max-spec 0, or before it was declared), served with
 * num-speculative-tokens > 0: refused by name. Here no encoding answers for mtp_linear. */
TEST(mistrallarge5_refuses_speculation_without_the_head_the_container_lacks) {
    Chonk f;
    RadBuilder b;
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "ffn_gate_up_exps", exps }, { "ffn_down_exps", exps },
               { "ffn_down", rad_enc_plain(RAD_BF16) } };
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
             (int)RAD_E_UNSUPPORTED);
}

/* The GDP layers' state form, by declare: `anchor` on both recurrence ops when the deployment
 * speculates (rad_block_gdp.h), `per_candidate` when it does not. */
std::vector<std::string> gdp_forms(const RadBuilder& b) {
    std::vector<std::string> forms;
    for (const RecOp& o : b.ops)
        if (o.op == "gdp_update" || o.op == "gdp_chunk") {
            std::string f = "(absent)";
            for (const RecParam& p : o.p)
                if (p.key == "state_form") f = p.sval;
            forms.push_back(f);
        }
    return forms;
}

/* --spec-ngram (prompt lookup, no draft head): served, the GDP trunk in the anchor form. */
TEST(mistrallarge5_serves_prompt_lookup_in_the_anchor_form) {
    Chonk f;
    RadBuilder b;
    native_encs(b);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 3;
    ctx.draft_head_off = 1;
    REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
    CHECK(!mistrallarge5::models[0]->have_mtp);
    const std::vector<std::string> forms = gdp_forms(b);
    CHECK(!forms.empty());
    for (const std::string& x : forms) CHECK_EQ(x, std::string("anchor"));
}

/* Under speculation every GDP layer keeps its state in the anchor form, and a verify step -- decode
 * sequences of 1 + drafts rows beside a prefill -- steps lint-clean at one, two and four ranks; at
 * num-speculative-tokens 0 the form is per_candidate. A window deeper than the anchor block's
 * records (9 rows at NemoChonk's head) is refused at declare. */
TEST(mistrallarge5_steps_a_speculative_verify_in_the_anchor_form) {
    Chonk f;
    for (int spec : { 0, 3, 7 })
        for (int world : { 1, 2, 4 })
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                native_encs(b);
                RadBuildCtx ctx = build_ctx(rank, world);
                ctx.max_spec = spec;
                REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
                const std::vector<std::string> forms = gdp_forms(b);
                CHECK(!forms.empty());
                for (const std::string& x : forms)
                    CHECK_EQ(x, std::string(spec ? "anchor" : "per_candidate"));
                if (!spec) continue;
                auto ver = kit(b, { spec + 1, 2, 1 }, { 5 });
                auto v = run_passes(b, mistrallarge5::step, { ver.get() }, rank, world);
                REQUIRE(v.size() == 1);
                CHECK(v[0]->step_fail.empty());
                CHECK_PASSES(b, v);
            }
    RadBuilder b;
    native_encs(b);
    RadBuildCtx ctx = build_ctx(0, 1);
    ctx.max_spec = 8;
    CHECK_EQ(stderr_of_rc([&] { return mistrallarge5::declare(&b, f.meta(), &ctx); }),
             (int)RAD_E_UNSUPPORTED);
}

/* Mistral 5 Flash 422B: 92 sublayers / 52 blocks (40 GDP, 12 SDSA, 4 dense, 36 shortcut MoE),
 * 5632 hidden, 32 attn heads, 40 GDP heads with lower_bound = -20.0, 8 indexer heads, 512 experts
 * top-10 with latent 1536, expert_ff 7168 and logit-space router bias, and sequential MTP
 * (mtp.shortcut_moe absent -> false, routing over ffn_norm(r1) without shortcut_moe_pre_norm). */
TEST(mistrallarge5_reads_flash_schedule_and_declares_sequential_mtp) {
    static constexpr const char* kFlash92 =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
    Chonk f;
    f.kv.m.n_layers = 92;
    f.kv.m.n_embd   = 5632;
    f.kv.m.n_head   = 32;
    f.kv.m.n_ff     = 22528;
    f.kv.set("hybrid_layer_pattern", kFlash92);
    std::string sh;
    for (const char* p = kFlash92; *p; ++p)
        sh += std::string(sh.empty() ? "" : " ") + (*p == '*' ? "full" : "off");
    f.kv.set("dsa.sharing", sh.c_str());
    f.kv.set("dsa.n_heads", "8");
    f.kv.set("gdp.n_qk_heads", "40");
    f.kv.set("gdp.n_v_heads", "40");
    f.kv.set("gdp.decay.lower_bound", "-20.0");
    f.kv.set("moe.expert_hidden_dim", "7168");
    f.kv.set("moe.expert_latent_dim", "1536");
    f.kv.set("moe.router_bias_space", "logit");
    f.kv.set("mtp.dsa.n_heads", "8");
    f.kv.set("mtp.shortcut_moe", "");   /* absent/off in Flash params.json */

    mistrallarge5::Shape s;
    REQUIRE_EQ(mistrallarge5::read_shape(f.meta(), s), RAD_OK);
    CHECK_EQ(s.n_sub, (int64_t)92);
    CHECK_EQ(s.blocks.size(), (size_t)52);
    CHECK_EQ(s.n_gdp, 40);
    CHECK_EQ(s.n_sdsa, 12);
    CHECK_EQ(s.n_dense, 4);
    CHECK_EQ(s.n_moe, 36);
    CHECK_EQ(s.idx_heads, (int64_t)8);
    CHECK(!s.mtp_shortcut_moe);
    CHECK(s.moe.router_bias_logit);
    CHECK_NEAR(s.gdp.lower_bound, -20.0, 1e-12);

    /* A compact 9-sublayer Flash-geometry cut for fast TP1/TP2/TP4 + sequential MTP stepping. */
    Chonk c;
    c.kv.m.n_embd = 5632;
    c.kv.m.n_head = 32;
    c.kv.m.n_ff   = 22528;
    c.kv.set("dsa.n_heads", "8");
    c.kv.set("gdp.n_qk_heads", "40");
    c.kv.set("gdp.n_v_heads", "40");
    c.kv.set("gdp.decay.lower_bound", "-20.0");
    c.kv.set("moe.expert_hidden_dim", "7168");
    c.kv.set("moe.expert_latent_dim", "1536");
    c.kv.set("moe.router_bias_space", "logit");
    c.kv.set("mtp.dsa.n_heads", "8");
    c.kv.set("mtp.shortcut_moe", "0");

    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = build_ctx(rank, world);
            ctx.max_spec = 3;
            REQUIRE_EQ(mistrallarge5::declare(&b, c.meta(), &ctx), RAD_OK);
            const std::set<std::string> src = sources(b);
            CHECK_EQ(src.count("mtp_layers.0.shortcut_moe_pre_norm.weight"), (size_t)0);
            CHECK_EQ(src.count("mtp_layers.0.ffn_norm.weight"), (size_t)1);
            CHECK_EQ(count_ops(b, "router_scored_topk"), 3);   /* 2 trunk MoEs + 1 MTP MoE */
            for (const RecOp& o : b.ops) {
                if (o.op == "router_scored_topk")
                    CHECK_EQ(pstr(&o, "score"), std::string("sigmoid_logit"));
                if (o.op == "dsa_token_score")
                    CHECK_EQ(pint(&o, "heads"), 8);
                if (o.op == "gdp_update" || o.op == "gdp_chunk")
                    CHECK_NEAR(pflt(&o, "lower_bound"), -20.0, 1e-12);
            }
            auto ver = kit(b, {}, std::vector<int>(2, 4), 40);
            auto his = history_pass(b, *ver);
            auto r2  = round_pass(b, 2, 2);
            auto v   = run_passes(b, mistrallarge5::step, { ver.get(), his.get(), r2.get() },
                                  rank, world);
            CHECK_PASSES(b, v);
            /* Sequential MTP gathers hidden + r1 only (2 gather_rows, no x0 select). */
            CHECK_EQ(count_issued(issued_ops(b, *v[1]), "gather_rows"), 2);
        }
}

/* TP4 mixed-group trunk (group=256 IQ8R trunk + group=128 gdp_out/ffn_latent_out), Tier-0 MXFP4
 * EXPCALIB tap, and single-cohort IQ3R-S trellis routed experts (u3/u4 /fwht128). */
TEST(mistrallarge5_serves_tp4_mixed_group_trunk_calib_and_iqr_experts) {
    Chonk f;
    /* Keep shared_ff / 4 = 256 (IQ8R group=256) while shrinking [K, K] Gram scratch 16x for unit-test CPU budget. */
    f.kv.set("moe.expert_hidden_dim", "1024");
    f.kv.set("moe.expert_latent_dim", "256");
    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding i8_128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8_128.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    RadEncoding iqr3{};
    rad_enc_clear(&iqr3);
    rad_enc_copy_str(iqr3.scheme, "trellis");
    rad_enc_add_plane(&iqr3, "codes", RAD_U3, 1, 1);
    rad_enc_add_plane(&iqr3, "scale", RAD_F32, 1, 0);
    const int tp = rad_enc_add_table(&iqr3, "trellis", RAD_I8, 1 << 16, 1);
    iqr3.plane[tp].block[0] = 128;
    rad_enc_add_table(&iqr3, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&iqr3, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(iqr3.transform, "fwht128");

    for (bool use_iqr : { false, true }) {
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            const RadEncoding exp_enc = use_iqr ? iqr3 : mx;
            /* Entries match by substring, first wins: attn_output must precede output.weight,
             * and expert rules must precede "mtp.". */
            b.encs = {
                { "ffn_gate_up_exps", exp_enc },
                { "ffn_down_exps", exp_enc },
                { "attn_idx_wkw", rad_enc_plain(RAD_BF16) },
                { "mtp.", rad_enc_plain(RAD_BF16) },
                { "gdp_out", i8_128 },
                { "ffn_latent_out", i8_128 },
                { "gdp_in", iq8r },
                { "attn_qkv", iq8r },
                { "attn_output", iq8r },
                { "attn_idx_wq_b", iq8r },
                { "ffn_up", iq8r },
                { "ffn_down", iq8r },
                { "ffn_latent_in", iq8r },
                { "ffn_up_shexp", iq8r },
                { "ffn_down_shexp", iq8r },
                { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) },
                { "", rad_enc_plain(RAD_BF16) },
            };
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = use_iqr ? 2 : 0;
            if (!use_iqr) {
                ctx.calib_dir = "/tmp/rnc-test-calib";
                ctx.calib_tokens = 100000;   /* above the test step so no file is written */
                ctx.calib_layer_lo = 3;
                ctx.calib_layer_hi = 4;
            }
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK_EQ(m.gdp_o_g8, (int64_t)128);
            CHECK_EQ(m.moe_cfg.ln_g8, (int64_t)128);
            CHECK_EQ(m.moe_cfg.sff_g8, (int64_t)256);
            CHECK_EQ(m.moe_cfg.expert_a8, use_iqr);
            if (!use_iqr) CHECK(count_ops(b, "gram_accum_bf16") + count_ops(b, "gram_accum") >= 2);
            auto trunk = kit(b, { 1, 1 }, { 8 });
            auto v = run_passes(b, mistrallarge5::step, { trunk.get() }, rank, 4);
            CHECK_PASSES(b, v);
        }
    }
}

TEST(layer2_superopt_tp4_declare_and_run) {
    Chonk f;
    f.kv.m.n_embd = 5632;
    f.kv.m.n_head = 32;
    f.kv.m.n_ff   = 22528;
    f.kv.set("dsa.n_heads", "8");
    f.kv.set("gdp.n_qk_heads", "40");
    f.kv.set("gdp.n_v_heads", "40");
    f.kv.set("gdp.decay.lower_bound", "-20.0");
    f.kv.set("moe.num_experts", "16");
    f.kv.set("moe.expert_hidden_dim", "2048");
    f.kv.set("moe.expert_latent_dim", "1536");
    f.kv.set("moe.router_bias_space", "logit");
    f.kv.set("mtp.dsa.n_heads", "8");
    f.kv.set("mtp.shortcut_moe", "0");

    RadArchProbe pr{};
    REQUIRE_EQ(mistrallarge5::probe(f.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.ckpt_snap_ok, 1);

    const RadParam opts[] = {
        RAD_STR("expert-split", "width"),
        RAD_STR("shortcut-overlap", "on"),
    };
    f.kv.m.options = opts;
    f.kv.m.n_options = 2;

    RadEncoding iq8r = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&iq8r, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(iq8r.transform, "fwht128");
    RadEncoding i8_128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8_128.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    for (int sc_mtp : { 0, 1 }) {
        f.kv.set("mtp.shortcut_moe", sc_mtp ? "1" : "0");
        for (int rank = 0; rank < 4; ++rank) {
            RadBuilder b;
            b.encs = {
                { "ffn_gate_up_exps", mx },
                { "ffn_down_exps", mx },
                { "attn_idx_wkw", rad_enc_plain(RAD_BF16) },
                { "gdp_out", i8_128 },
                { "ffn_latent_out", i8_128 },
                { "eh_proj", iq8r },
                { "gdp_in", iq8r },
                { "attn_qkv", iq8r },
                { "attn_output", iq8r },
                { "attn_idx_wq_b", iq8r },
                { "ffn_up", iq8r },
                { "ffn_down", iq8r },
                { "ffn_latent_in", iq8r },
                { "ffn_up_shexp", iq8r },
                { "ffn_down_shexp", iq8r },
                { "output.weight", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) },
                { "", rad_enc_plain(RAD_BF16) },
            };
            RadBuildCtx ctx = build_ctx(rank, 4);
            ctx.max_spec = 2;
            REQUIRE_EQ(mistrallarge5::declare(&b, f.meta(), &ctx), RAD_OK);
            const auto& m = *mistrallarge5::models[rank];
            CHECK(m.moe_cfg.width_split);
            CHECK_EQ(m.moe_cfg.n_expert, (int64_t)16);
            CHECK(m.moe_cfg.shard_fc2);
            CHECK(m.mtp_moe_cfg.shard_fc2);
            CHECK(!m.mtp_moe_cfg.lane1_routed);
            CHECK(m.mtp.op_eh_ag != 0);
            CHECK(m.lane1_overlap);
            CHECK(count_ops(b, "ar_wres_write_read_rmsnorm_had_quant_i8g") > 0);
            CHECK(count_ops(b, "wres_write_read_rmsnorm_had_quant_i8g") > 0);
            CHECK(count_ops(b, "relu2_clamped_had_quant_i8g") > 0);
            CHECK_EQ(count_ops(b, "rmsnorm_quant_fp8"), 0);

            auto trunk = kit(b, {}, { 8 });
            const int32_t ckpt_cu[3] = { 0, 4, 8 };
            trunk->b.ckpt_cut = 4;
            trunk->b.ckpt_cu = ckpt_cu;
            auto his = history_pass(b, *trunk);
            auto r2 = round_pass(b, 1, 2);
            auto v = run_passes(b, mistrallarge5::step, { trunk.get(), his.get(), r2.get() }, rank, 4);
            CHECK_PASSES(b, v);
        }
    }
}

RAD_TEST_MAIN()
