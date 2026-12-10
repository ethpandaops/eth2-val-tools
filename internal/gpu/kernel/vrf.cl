/*
 * vrf.cl - OpenCL entry points of the VRF tree kernel.
 *
 * No includes: the host builds one program from the sources platform.h, vrf.h, vrf.cl,
 * passed in this order to clCreateProgramWithSource, with the option -cl-std=CL1.2.
 *
 *   subtree(pre, nodes, first, base, count, subh)
 *       pre    7 ulong: "VRF_SECRET" | seed | le64(0) | 0x1f as little-endian lanes
 *       nodes  node buffer, PQVRF_NODE_LANES ulong per node
 *       Work-item i < count writes the root of subtree t = first + base + i (leaves
 *       t << subh up to ((t + 1) << subh) - 1) to node base + i of nodes.
 *       PQVRF_BATCH_LOG <= subh <= PQVRF_MAX_SUBTREE_HEIGHT.
 *   reduce(nodes, in_off, out_off, count)
 *       Work-item i < count writes SHAKE256_36(node in_off + 2i | node in_off + 2i + 1) to
 *       node out_off + i. Offsets are node indexes, so one buffer holds every level. The
 *       ranges [in_off, in_off + 2 * count) and [out_off, out_off + count) must not
 *       overlap.
 *
 * Work-items at or beyond count return at once, so the global size may be rounded up to
 * the local size.
 *
 * This file is not part of the CUDA fatbin. An edit of platform.h, vrf.h or vrf.cu
 * requires 'make kernels-docker' in the repository root and a commit of fatbin/.
 */
__kernel void subtree(__global const ulong *pre, __global ulong *nodes, uint first, uint base,
                      uint count, uint subh) {
    u32 i = (u32)get_global_id(0);
    u32 slot;
    u64 p[7];
    u64 root[PQVRF_NODE_LANES];
    if (i >= count) return;
    slot = base + i;
    for (int k = 0; k < 7; k++) p[k] = pre[k];
    subtree_root(p, first + slot, subh, root);
    for (int k = 0; k < PQVRF_NODE_LANES; k++) nodes[PQVRF_NODE_LANES * (u64)slot + k] = root[k];
}

__kernel void reduce(__global ulong *nodes, uint in_off, uint out_off, uint count) {
    u32 i = (u32)get_global_id(0);
    u64 src;
    u64 dst;
    u64 l[PQVRF_NODE_LANES], r[PQVRF_NODE_LANES], o[PQVRF_NODE_LANES];
    if (i >= count) return;
    src = PQVRF_NODE_LANES * ((u64)in_off + 2 * (u64)i);
    dst = PQVRF_NODE_LANES * ((u64)out_off + (u64)i);
    for (int k = 0; k < PQVRF_NODE_LANES; k++) {
        l[k] = nodes[src + k];
        r[k] = nodes[src + PQVRF_NODE_LANES + k];
    }
    pair(l, r, o);
    for (int k = 0; k < PQVRF_NODE_LANES; k++) nodes[dst + k] = o[k];
}
