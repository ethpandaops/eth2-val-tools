/*
 * vrf.cu - CUDA entry points of the VRF tree kernel.
 *
 *   subtree(pre, out, base, count, subh)
 *       pre    7 u64: "VRF_SECRET" | seed | le64(0) | 0x01 as little-endian lanes
 *       out    node buffer, 4 u64 per node
 *       Thread i < count writes the root of subtree t = base + i (leaves t << subh up to
 *       ((t + 1) << subh) - 1) to out[4 * t ..]. subh <= PQVRF_MAX_SUBTREE_HEIGHT.
 *   reduce(in, out, count)
 *       Thread i < count writes keccak256(in node 2i | in node 2i + 1) to out node i.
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

extern "C" __global__ void subtree(const u64 *pre, u64 *out, u32 base, u32 count, u32 subh) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 t = base + i;
    u64 root[4];
    subtree_root(pre, t, subh, root);
    for (int k = 0; k < 4; k++) out[4 * (u64)t + k] = root[k];
}

extern "C" __global__ void reduce(const u64 *in, u64 *out, u32 count) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u64 l[4], r[4], o[4];
    for (int k = 0; k < 4; k++) {
        l[k] = in[8 * (u64)i + k];
        r[k] = in[8 * (u64)i + 4 + k];
    }
    pair(l, r, o);
    for (int k = 0; k < 4; k++) out[4 * (u64)i + k] = o[k];
}
