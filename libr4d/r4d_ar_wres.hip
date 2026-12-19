/* r4d_ar_wres.hip -- r4d_ar_wres_write_read_rmsnorm: the two-rank exact all-reduce of a branch
 * output and NemoChonk-Nano's wide-residual junction that always follows it (mistrallarge5's mixer,
 * dense FFN and shared expert), in one kernel. Byte-identical to `all_reduce` (exact wire) of `x`,
 * then `wres_write_read_rmsnorm` with u = the reduced x.
 *
 * A block owns whole rows [r0, r1) of the [M][n] message (rows split by integer arithmetic, so
 * both ranks land on the same split, as ar_rmsnorm_quant_fp8 does). It pushes its rows' 16-byte
 * words into the peer's slot and hands off through r4d_ar_word_handshake (r4d_ar_seq.h: LDS-only
 * barriers, a relaxed poll, the push check), then reduces each word as the standalone exact
 * all-reduce does -- bf16(float(local) + float(peer)), r4d_ar_oneshot_2rank_exact.hip's vadd, which
 * is commutative bit for bit, so both ranks hold the same bytes -- and stores it into x. One full
 * barrier makes x visible to the block, and the junction's row body (r4d_wres_wrn.h, the
 * wres_write_read_rmsnorm kernel's own) runs over the block's rows, a barrier between them, with
 * the replicated u2 added after the reduction (round(u + u2), as there).
 *
 * The chained form (r4d_chain.h) brackets the whole kernel; the launcher takes it at decode and
 * verify heights. */
#include <hip/hip_runtime.h>

#include "r4d.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_wide.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_wres_wrn.h"

#include <cstdint>

namespace {

/* r4d_ar_oneshot_2rank_exact.hip's vadd at bf16: each element summed in f32, rounded to bf16
 * nearest-even (the __hip_bfloat16 conversion there, a NaN kept NaN). */
__device__ __forceinline__ int4 ar_wres_add(const int4& a, const int4& b) {
    int4 r;
    const uint16_t* pa = reinterpret_cast<const uint16_t*>(&a);
    const uint16_t* pb = reinterpret_cast<const uint16_t*>(&b);
    uint16_t* pr = reinterpret_cast<uint16_t*>(&r);
#pragma unroll
    for (int j = 0; j < 8; ++j) pr[j] = r4d_wrn::rne(r4d_wrn::bf(pa[j]) + r4d_wrn::bf(pb[j]));
    return r;
}

template <int WS>
__device__ __forceinline__ int4 ar_wres_fold_wide(const int4* const* src4, size_t k) {
    int4 v[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) v[r] = src4[r][k];
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const uint16_t* pv = reinterpret_cast<const uint16_t*>(&v[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += r4d_wrn::bf(pv[j]);
    }
    int4 out;
    uint16_t* po = reinterpret_cast<uint16_t*>(&out);
#pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = r4d_wrn::rne(acc[j]);
    return out;
}

template <int V, int PORTS, int C, class CH, int SUB = 0>
__global__ __launch_bounds__(r4d_wrn::kWrnMaxThreads / C) void ar_wres_wrn_kernel(
    r4d_wrn::WrnArgs A, uint16_t* x, int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs, int M,
    int slot_stride16, int drain, unsigned int nbw, long stage) {
    /* The path to the peer wakes while the block waits for the launch in front (r4d_ar_seq.h:
     * the wake word depends on nothing that launch writes). */
    r4d_ar_link_wake(peer_flags, nbw);
    if (CH::on) r4d_chain_wait();
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x, tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const int wpr = (int)(A.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* ms = my_base + (size_t)s_slot * slot_stride16;
    const long md = r4d_archk_md(stage, my_base);   /* the host mailbox's VRAM mirror */
    int4* const x4 = reinterpret_cast<int4*>(x);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, (unsigned)b, sq, drain,
        [&](unsigned int& h) {
            for (int k = k0 + tid; k < k1; k += nt) {
                const int4 v = x4[k];
                ps[k] = v;
                h += r4d_archk_u4(v, 4u * (unsigned)k);
            }
        },
        [&](unsigned int& h) {
            for (int k = k0 + tid; k < k1; k += nt)
                h += r4d_archk_u4(r4d_archk_keep(&ms[k], md), 4u * (unsigned)k);
        });
    ms = r4d_archk_moved(ms, md);
    for (int k = k0 + tid; k < k1; k += nt) x4[k] = ar_wres_add(x4[k], ms[k]);
    __syncthreads();   /* the reduced rows, to every thread of the block */
    for (int r = r0; r < r1; ++r) {
        r4d_wrn::wrn_row<V, PORTS, C, SUB>(A, (long)r);
        if (r + 1 < r1) __syncthreads();   /* the row body's LDS, rewritten by the next row */
    }
    if (CH::on) r4d_chain_done();
}

template <int V, int PORTS, int C, class CH, int SUB = 0>
__global__ __launch_bounds__(r4d_wrn::kWrnMaxThreads / C) void ar_wres_wrn_wide_kernel(
    r4d_wrn::WrnArgs A, uint16_t* x, R4DArWidePeers<int4, 3> peers, const int4* my_base,
    unsigned int* my_flags, unsigned int* seq_ctrs, int M, int slot_stride16, int rank,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    if (CH::on) r4d_chain_wait();
    constexpr int WS = 4, NPEERS = 3;
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const int wpr = (int)(A.n >> 3);
    const int k0 = r0 * wpr, k1 = r1 * wpr;
    const long long gate_word = r4d_ar_link_word(gate, tid);

    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int sq = s_seq;
    const int parity = (int)s_slot;
    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    int4* const x4 = reinterpret_cast<int4*>(x);
    for (int k = k0 + (int)tid; k < k1; k += (int)nt) {
        const int4 v = x4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * sq, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    const int4* src4[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r)
        src4[r] = r == rank ? (const int4*)x4
                            : my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;
    for (int k = k0 + (int)tid; k < k1; k += (int)nt)
        x4[k] = ar_wres_fold_wide<WS>(src4, (size_t)k);
    __syncthreads();
    for (int r = r0; r < r1; ++r) {
        r4d_wrn::wrn_row<V, PORTS, C, SUB>(A, (long)r);
        if (r + 1 < r1) __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

}  /* namespace */

/* The launcher behind r4d_rad_ar_wres_write_read_rmsnorm (r4d_ar_entry.hip): `a` carries the
 * junction's operands with x as u (0) -- x tight [M][n], the message -- and the instance's
 * transport the rest. -1 on a broken operand, -2 on a shape this kernel does not take, -4 on a
 * launch error. */
extern "C" int r4d_ar_wres_write_read_rmsnorm(const RadArgs* a, long peer_scratch, long my_scratch,
                                              long peer_flags, long my_flags, long seq_ctrs,
                                              long slot_stride16, long max_numel, int max_blocks,
                                              int nblocks, int drain, long stage, long stream,
                                              int hq8) {
    r4d_wrn::WrnLaunch L;
    if ((hq8 ? r4d_wrn::wrn_parse_hq8(a, &L) : r4d_wrn::wrn_parse(a, &L)) != RAD_OK) return -1;
    const r4d_wrn::WrnArgs& A = L.A;
    if (!A.write || !A.u) return -1;   /* the reduced x is the write's branch */
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    const long long M = L.rows, n = A.n;
    /* x is the message: whole 16-byte words, tight rows, aligned. */
    if (n % 8 || A.uld != n || ((uintptr_t)A.u & 15u)) return -2;
    if (M * n > max_numel || M > 0x7fffffffLL) return -2;
    int nb = nblocks > 0 ? nblocks : (int)M;
    if (nb > M) nb = (int)M;
    constexpr int kNbCap = 256;
    if (nb > kNbCap) nb = kNbCap;
    if (nb > max_blocks) nb = max_blocks;
    const int nbw = r4d_ar_max_blocks();   /* the counter capacity (r4d_ar_seq.h) */
    if (nb > nbw) nb = nbw;
    if (nb < 1) nb = 1;
    int C = 1;
    unsigned B = 64;
    r4d_wrn::wrn_geometry(n, M, &C, &B);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64 && C == 1;
#define R4D_ARW(V, P, CC, CH, SUB)                                                                 \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream, (ar_wres_wrn_kernel<V, P, CC, CH, SUB>),          \
                   dim3((unsigned)nb), dim3(B), 0, A, (uint16_t*)A.u, (int4*)peer_scratch,         \
                   (const int4*)my_scratch, (unsigned int*)peer_flags, (unsigned int*)my_flags,    \
                   (unsigned int*)seq_ctrs, (int)M, (int)slot_stride16, drain, (unsigned)nbw,      \
                   stage)
#define R4D_ARW_C(V, P, SUB)                                                                       \
    do {                                                                                           \
        if (C == 2) R4D_ARW(V, P, 2, R4dUnchained, SUB);                                           \
        else if (ch) R4D_ARW(V, P, 1, r4dchain, SUB);                                              \
        else R4D_ARW(V, P, 1, R4dUnchained, SUB);                                                  \
    } while (0)
#define R4D_ARW_S(V, P)                                                                            \
    do {                                                                                           \
        if (!hq8) R4D_ARW_C(V, P, 0);                                                              \
        else if (L.qsub == 2) R4D_ARW_C(V, P, 2);                                                  \
        else R4D_ARW_C(V, P, 1);                                                                   \
    } while (0)
    if (L.v8) { if (L.ports == 2) R4D_ARW_S(8, 2); else R4D_ARW_S(8, 1); }
    else      { if (L.ports == 2) R4D_ARW_S(1, 2); else R4D_ARW_S(1, 1); }
#undef R4D_ARW_S
#undef R4D_ARW_C
#undef R4D_ARW
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_wres_write_read_rmsnorm_4rank(
    const RadArgs* a, long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2, long my_scratch, long my_flags,
    long seq_ctrs, long slot_stride16, long max_numel, int max_blocks, int rank, int nblocks,
    int drain, int acq, int pub, long gate, long gate_ctr, long stream, int hq8) {
    constexpr int WS = 4, NPEERS = 3;
    r4d_wrn::WrnLaunch L;
    if ((hq8 ? r4d_wrn::wrn_parse_hq8(a, &L) : r4d_wrn::wrn_parse(a, &L)) != RAD_OK) return -1;
    const r4d_wrn::WrnArgs& A = L.A;
    if (!A.write || !A.u) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs || (gate && !gate_ctr)) return -1;
    if (rank < 0 || rank >= WS) return -1;
    const long ps_raw[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf_raw[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps_raw[i] || !pf_raw[i]) return -1;
        peers.scratch[i] = (int4*)ps_raw[i];
        peers.flags[i] = (unsigned int*)pf_raw[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }
    const long long M = L.rows, n = A.n;
    if (n % 8 || A.uld != n || ((uintptr_t)A.u & 15u)) return -2;
    if (M * n > max_numel || M > 0x7fffffffLL || M * (n >> 3) > slot_stride16) return -2;
    int nb = nblocks > 0 ? nblocks : (int)M;
    if (nb > M) nb = (int)M;
    if (nb > max_blocks) nb = max_blocks;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    if (nb < 1) nb = 1;
    int C = 1;
    unsigned B = 64;
    r4d_wrn::wrn_geometry(n, M, &C, &B);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64 && C == 1;
#define R4D_ARW4(V, P, CC, CH, SUB)                                                                \
    (void)R4D_EMIT((RadStream)(uintptr_t)stream, (ar_wres_wrn_wide_kernel<V, P, CC, CH, SUB>),     \
                   dim3((unsigned)nb), dim3(B), 0, A, (uint16_t*)A.u, peers,                       \
                   (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,      \
                   (int)M, (int)slot_stride16, rank, drain, acq, pub, (long long*)gate,            \
                   (unsigned int*)gate_ctr)
#define R4D_ARW4_C(V, P, SUB)                                                                      \
    do {                                                                                           \
        if (C == 2) R4D_ARW4(V, P, 2, R4dUnchained, SUB);                                          \
        else if (ch) R4D_ARW4(V, P, 1, r4dchain, SUB);                                             \
        else R4D_ARW4(V, P, 1, R4dUnchained, SUB);                                                 \
    } while (0)
#define R4D_ARW4_S(V, P)                                                                           \
    do {                                                                                           \
        if (!hq8) R4D_ARW4_C(V, P, 0);                                                             \
        else if (L.qsub == 2) R4D_ARW4_C(V, P, 2);                                                 \
        else R4D_ARW4_C(V, P, 1);                                                                  \
    } while (0)
    if (L.v8) { if (L.ports == 2) R4D_ARW4_S(8, 2); else R4D_ARW4_S(8, 1); }
    else      { if (L.ports == 2) R4D_ARW4_S(1, 2); else R4D_ARW4_S(1, 1); }
#undef R4D_ARW4_S
#undef R4D_ARW4_C
#undef R4D_ARW4
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
