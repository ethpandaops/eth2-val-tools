/*
 * vrf.cu - CUDA entry points of the VRF tree kernel.
 *
 *   subtree(pre, out, first, base, count, subh)
 *       pre    7 u64: "VRF_SECRET" | seed | le64(0) | 0x1f as little-endian lanes
 *       out    node buffer, PQVRF_NODE_LANES u64 per node
 *       Thread i < count writes the root of subtree t = first + base + i (leaves t << subh
 *       up to ((t + 1) << subh) - 1) to node base + i of out.
 *       PQVRF_BATCH_LOG <= subh <= PQVRF_MAX_SUBTREE_HEIGHT.
 *   reduce(in, out, count)
 *       Thread i < count writes SHAKE256_36(in node 2i | in node 2i + 1) to out node i.
 *       in and out must not overlap.
 *
 * Threads at or beyond count return at once, so the grid may be rounded up to the block
 * size.
 *
 * The committed fatbin is built from platform.h, vrf.h and vrf.cu: after an edit of one of
 * them run 'make kernels-docker' in the repository root and commit fatbin/.
 */
#include "platform.h"
#include "vrf.h"

extern "C" __global__ void subtree(const u64 *pre, u64 *out, u32 first, u32 base, u32 count,
                                   u32 subh) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 slot = base + i;
    u64 root[PQVRF_NODE_LANES];
    subtree_root(pre, first + slot, subh, root);
    for (int k = 0; k < PQVRF_NODE_LANES; k++) out[PQVRF_NODE_LANES * (u64)slot + k] = root[k];
}

extern "C" __global__ void reduce(const u64 *in, u64 *out, u32 count) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 l[PQVRF_NODE_LANES], r[PQVRF_NODE_LANES], o[PQVRF_NODE_LANES];
    for (int k = 0; k < PQVRF_NODE_LANES; k++) {
        l[k] = in[2 * PQVRF_NODE_LANES * (u64)i + k];
        r[k] = in[2 * PQVRF_NODE_LANES * (u64)i + PQVRF_NODE_LANES + k];
    }
    pair(l, r, o);
    for (int k = 0; k < PQVRF_NODE_LANES; k++) out[PQVRF_NODE_LANES * (u64)i + k] = o[k];
}
