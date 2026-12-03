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
 * Writes the root of subtree t = base + i (leaves t << subh up to ((t + 1) << subh) - 1)
 * to out[4 * t ..] for every i < count. out is the start of the node buffer.
 */
void pqvrf_host_subtree(const u64 *pre, u64 *out, u32 base, u32 count, u32 subh) {
    for (u32 i = 0; i < count; i++) {
        u32 t = base + i;
        u64 root[4];
        subtree_root(pre, t, subh, root);
        for (int k = 0; k < 4; k++) out[4 * (u64)t + k] = root[k];
    }
}

/*
 * Writes keccak256(in node 2i | in node 2i + 1) to out node i for every i < count.
 * in and out must not overlap.
 */
void pqvrf_host_reduce(const u64 *in, u64 *out, u32 count) {
    for (u32 i = 0; i < count; i++) {
        u64 l[4], r[4], o[4];
        for (int k = 0; k < 4; k++) {
            l[k] = in[8 * (u64)i + k];
            r[k] = in[8 * (u64)i + 4 + k];
        }
        pair(l, r, o);
        for (int k = 0; k < 4; k++) out[4 * (u64)i + k] = o[k];
    }
}
