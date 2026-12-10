//go:build cgo

/*
 * host.c - the VRF tree kernel compiled for the host CPU, for tests.
 *
 * The two functions are the entry points of ../vrf.cu with the thread index turned into a
 * loop: what a launch of 'count' threads does on a GPU, one call does here. Everything
 * they call is the code of ../vrf.h that ships in the CUDA fatbin and the OpenCL program.
 */
#define PQVRF_HOST
#include "../platform.h"
#include "../vrf.h"

/*
 * Writes the root of subtree t = first + base + i (leaves t << subh up to
 * ((t + 1) << subh) - 1) to node base + i of out for every i < count. out is the start of
 * the node buffer.
 */
void pqvrf_host_subtree(const u64 *pre, u64 *out, u32 first, u32 base, u32 count, u32 subh) {
    for (u32 i = 0; i < count; i++) {
        u32 slot = base + i;
        u64 root[PQVRF_NODE_LANES];
        subtree_root(pre, first + slot, subh, root);
        for (int k = 0; k < PQVRF_NODE_LANES; k++) out[PQVRF_NODE_LANES * (u64)slot + k] = root[k];
    }
}

/*
 * Writes SHAKE256_36(in node 2i | in node 2i + 1) to out node i for every i < count.
 * in and out must not overlap.
 */
void pqvrf_host_reduce(const u64 *in, u64 *out, u32 count) {
    for (u32 i = 0; i < count; i++) {
        u64 l[PQVRF_NODE_LANES], r[PQVRF_NODE_LANES], o[PQVRF_NODE_LANES];
        for (int k = 0; k < PQVRF_NODE_LANES; k++) {
            l[k] = in[2 * PQVRF_NODE_LANES * (u64)i + k];
            r[k] = in[2 * PQVRF_NODE_LANES * (u64)i + PQVRF_NODE_LANES + k];
        }
        pair(l, r, o);
        for (int k = 0; k < PQVRF_NODE_LANES; k++) out[PQVRF_NODE_LANES * (u64)i + k] = o[k];
    }
}
