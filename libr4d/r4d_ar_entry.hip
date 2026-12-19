/* r4d_ar_entry.hip -- libr4d all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_chain.h"
#include "r4d_ihc.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"

int r4d_ihc_junction_args(const RadArgs* a, r4d_ihc::R4dIhcJunction* o);

extern "C" int r4d_rad_ar_rmsnorm_ihc_junction_4rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    r4d_ihc::R4dIhcJunction j;
    const int rc = r4d_ihc_junction_args(a, &j);
    if (rc != RAD_OK) return rc;
    if (j.hc != 2 && j.hc != 4 && j.hc != 8) return RAD_E_UNSUPPORTED;
    if (j.ap != (long long)j.r.n) return RAD_E_STRIDE;
    if (j.M * (long long)j.r.n > in->max_numel) return RAD_E_SHAPE;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    int nb = cfgv.nblocks > 0 ? cfgv.nblocks : (int)j.M;
    if (nb > (int)j.M) nb = (int)j.M;
    if (nb > 256) nb = 256;
    if (nb > in->max_blocks) nb = in->max_blocks;
    if (nb < 1) nb = 1;
    const int chain = r4d_geti_or(a, "chain", 0) != 0 && j.M <= 64 ? 1 : 0;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r4d_ar_ihc_junction_4rank(
        in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_flags[0],
        in->peer_flags[1], in->peer_flags[2], in->my_scratch, in->my_flags, in->my_seq,
        in->slot16, &j, (int)in->rank, (long)(uintptr_t)s, nb, cfgv.drain, cfgv.acq,
        cfgv.pub, chain, early, early ? in->gate_ctr : 0L);
    if (e != 0) return RAD_E_SHAPE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ar_wres_write_read_rmsnorm: the exact two-rank all-reduce of x, then wres_write_read_rmsnorm with
 * u = the reduced x (docs/OPS.md). Operands are the junction's with x in u's place (0, inout);
 * the kernel and its rules are r4d_ar_wres.hip's. */
extern "C" int r4d_rad_ar_wres_write_read_rmsnorm(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (r4d_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const int e = r4d_ar_wres_write_read_rmsnorm(
        a, in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, in->max_numel, in->max_blocks, cfgv.nblocks, cfgv.drain, in->my_stage,
        (long)(uintptr_t)s, 0);
    return e == 0 ? RAD_OK : e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE : RAD_E_DEVICE;
}

extern "C" int r4d_rad_ar_wres_write_read_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (r4d_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const int e = r4d_ar_wres_write_read_rmsnorm(
        a, in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
        in->slot16, in->max_numel, in->max_blocks, cfgv.nblocks, cfgv.drain, in->my_stage,
        (long)(uintptr_t)s, 1);
    return e == 0 ? RAD_OK : e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE : RAD_E_DEVICE;
}

static int r4d_ar_wres_4rank_entry(const RadArgs* a, RadStream s, int hq8) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 4) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (r4d_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const int e = r4d_ar_wres_write_read_rmsnorm_4rank(
        a, in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
        in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
        in->my_scratch, in->my_flags, in->my_seq, in->slot16, in->max_numel, in->max_blocks,
        (int)in->rank, cfgv.nblocks, cfgv.drain, cfgv.acq, cfgv.pub, early,
        early ? in->gate_ctr : 0L, (long)(uintptr_t)s, hq8);
    if (e != 0) return e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE : RAD_E_DEVICE;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_wres_write_read_rmsnorm_4rank(const RadArgs* a, RadStream s) {
    return r4d_ar_wres_4rank_entry(a, s, 0);
}

extern "C" int r4d_rad_ar_wres_write_read_rmsnorm_had_quant_i8g_4rank(const RadArgs* a,
                                                                      RadStream s) {
    return r4d_ar_wres_4rank_entry(a, s, 1);
}

/* ------------------------------------------------------------------ six ranks
 * Six-rank entry points over rad_ar_entry.h's shared helpers. No link gate except the fused
 * writes' early release, as at three ranks. */
extern "C" int r4d_rad_ar_gather_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 6, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    RAD_AR_TRY("ar_gather_6rank",
        r4d_ar_gather_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                            c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                            (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                            (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_oneshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_oneshot_6rank_exact",
        r4d_ar_oneshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_twoshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    if (c.numel > R4D_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_twoshot_6rank_exact",
        r4d_ar_twoshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                                   in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                   c.inp, c.out, c.numel, in->dtype, in->rank,
                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                   c.pub));
    return RAD_OK;
}

extern "C" int r4d_rad_ar_gather_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_gather_hc_write_6rank",
        r4d_ar_gather_hc_write_6rank(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            r4d_addr(g.y), r4d_addr(g.inj), r4d_addr(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, r4d_addr(g.ye), r4d_addr(g.ew), r4d_addr(g.so),
            g.sh ? r4d_addr(g.sh) : 0L, g.sh ? r4d_addr(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_ar_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    R4dArCfg cfgv;
    r4d_cfg_ar(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    /* The two-rank fused write's release, at width: the reduce and the write behind the
     * handshake are local VRAM traffic, so the kernel ends the hold once the pushes land. */
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_hc_write_6rank",
        r4d_ar_hc_write_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2], in->peer_scratch[3], in->peer_scratch[4],
                              in->peer_flags[0], in->peer_flags[1], in->peer_flags[2], in->peer_flags[3], in->peer_flags[4],
                              in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                              r4d_addr(w.y), r4d_addr(w.inj), r4d_addr(w.h),
                              (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                              (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
                              cfgv.drain, cfgv.acq, cfgv.pub, early,
                              early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}
