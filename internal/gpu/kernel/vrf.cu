/*
 * vrf.cu - CUDA entry points of the VRF tree kernel.
 *
 *   subtree(pre, out, base, count, subh)
 *       Generic entry point for subh in 1..16 (local-memory lvl stack).
 *   subtree_smem(sp, out, base, count, subh)
 *       Zero-stack shared-memory entry point for subh in 1..8 (blockDim.x == 128,
 *       dynamic shared memory = subh * 32 * 128 bytes). SecretPre is passed by value
 *       in the constant parameter bank (zero per-thread registers).
 *   subtree_1(sp, out, base, count)
 *       Zero-stack specialized entry point for subh == 1 (blockDim.x == 128).
 *   reduce(in, out, count)
 *       Thread i < count writes keccak256(in node 2i | in node 2i + 1) to out node i.
 *       in and out must not overlap.
 *   reduce_top_gather(nodes, out, subtrees, top, top_levels)
 *       Single-block shared-memory reduction of the top top_levels (<= 10) levels
 *       plus gather of FirstSubtree and all lower-level siblings into contiguous out:
 *         out[0]              = FirstSubtree (nodes[0])
 *         out[1 .. top]       = Siblings[0 .. top-1]
 *         out[top + 1]        = Root
 *
 * The committed fatbin is built from platform.h, vrf.h and vrf.cu: after an edit of one of
 * them run "make kernels-docker" in the repository root and commit fatbin/.
 */
#include "platform.h"

#define ROL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))
#define PAD_END     ((u64)0x8000000000000000ULL)
#define LEAF_DOMAIN ((u64)0x4641454c5f465256ULL)

static __constant__ u64 c_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

/* Precomputed block-invariant Round-0 constants for secret = keccak256(pre ^ (idx << 16)).
 * Valid for all u32 subtree indices t and subh <= 16 (leaf index < 2^48 => index >> 48 == 0).
 * Passed by value in kernel args so it lives in constant parameter memory (zero thread regs). */
struct SecretPre {
    u64 p0, p1, p3, p4, p5, p6;
    u64 d0, p0_xor_rol_p2;
    u64 b0, b2, b3, b5, b7, b9, b11, b12, b14, b18, b19, b20, b21, b23;
};

__device__ __forceinline__ void init_secret_pre(const u64 *pre, SecretPre &sp) {
    u64 p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3], p4 = pre[4], p5 = pre[5], p6 = pre[6];
    u64 c1 = p1 ^ p6 ^ PAD_END;
    u64 c2 = p2;
    u64 c3 = p3;
    u64 c4 = p4;
    u64 d0 = c4 ^ ROL64(c1, 1);
    u64 d2 = c1 ^ ROL64(c3, 1);
    u64 d3 = c2 ^ ROL64(c4, 1);
    sp.p0 = p0; sp.p1 = p1; sp.p3 = p3; sp.p4 = p4; sp.p5 = p5; sp.p6 = p6;
    sp.d0 = d0;
    sp.p0_xor_rol_p2 = p0 ^ ROL64(c2, 1);
    sp.b0  = p0 ^ d0;
    sp.b2  = ROL64(d2, 43);
    sp.b3  = ROL64(d3, 21);
    sp.b5  = ROL64(p3 ^ d3, 28);
    sp.b7  = ROL64(d0, 3);
    sp.b9  = ROL64(d2, 61);
    sp.b11 = ROL64(d2, 6);
    sp.b12 = ROL64(d3, 25);
    sp.b14 = ROL64(d0, 18);
    sp.b18 = ROL64(d2, 15);
    sp.b19 = ROL64(d3, 56);
    sp.b20 = ROL64(p2 ^ d2, 62);
    sp.b21 = ROL64(d3, 55);
    sp.b23 = ROL64(d0, 41);
}

/* 3-input XOR via single LOP3.LUT (0x96); avoids materializing d[0..4] in Theta (saves 10 LOP3/round). */
__device__ __forceinline__ u64 xor3(u64 a, u64 b, u64 c) {
    u32 al = (u32)a, ah = (u32)(a >> 32);
    u32 bl = (u32)b, bh = (u32)(b >> 32);
    u32 cl = (u32)c, ch = (u32)(c >> 32);
    u32 rl, rh;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rl) : "r"(al), "r"(bl), "r"(cl));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(rh) : "r"(ah), "r"(bh), "r"(ch));
    return ((u64)rh << 32) | rl;
}

#define KECCAK_CHI(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, rval) \
    a0  = (b0 ^ (~b1 & b2)) ^ (rval); \
    a1  = b1 ^ (~b2 & b3); a2  = b2 ^ (~b3 & b4); a3  = b3 ^ (~b4 & b0); a4  = b4 ^ (~b0 & b1); \
    a5  = b5 ^ (~b6 & b7); a6  = b6 ^ (~b7 & b8); a7  = b7 ^ (~b8 & b9); a8  = b8 ^ (~b9 & b5); a9  = b9 ^ (~b5 & b6); \
    a10 = b10 ^ (~b11 & b12); a11 = b11 ^ (~b12 & b13); a12 = b12 ^ (~b13 & b14); a13 = b13 ^ (~b14 & b10); a14 = b14 ^ (~b10 & b11); \
    a15 = b15 ^ (~b16 & b17); a16 = b16 ^ (~b17 & b18); a17 = b17 ^ (~b18 & b19); a18 = b18 ^ (~b19 & b15); a19 = b19 ^ (~b15 & b16); \
    a20 = b20 ^ (~b21 & b22); a21 = b21 ^ (~b22 & b23); a22 = b22 ^ (~b23 & b24); a23 = b23 ^ (~b24 & b20); a24 = b24 ^ (~b20 & b21);

#define KECCAK_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, rval) do { \
    u64 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20; \
    u64 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21; \
    u64 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22; \
    u64 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23; \
    u64 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24; \
    u64 rc_tmp; \
    rc_tmp = ROL64(c1, 1); \
    u64 b0  = xor3(a0,  c4, rc_tmp); u64 b7  = ROL64(xor3(a10, c4, rc_tmp), 3); u64 b14 = ROL64(xor3(a20, c4, rc_tmp), 18); u64 b16 = ROL64(xor3(a5,  c4, rc_tmp), 36); u64 b23 = ROL64(xor3(a15, c4, rc_tmp), 41); \
    rc_tmp = ROL64(c2, 1); \
    u64 b1  = ROL64(xor3(a6,  c0, rc_tmp), 44); u64 b8  = ROL64(xor3(a16, c0, rc_tmp), 45); u64 b10 = ROL64(xor3(a1,  c0, rc_tmp), 1); u64 b17 = ROL64(xor3(a11, c0, rc_tmp), 10); u64 b24 = ROL64(xor3(a21, c0, rc_tmp), 2); \
    rc_tmp = ROL64(c3, 1); \
    u64 b2  = ROL64(xor3(a12, c1, rc_tmp), 43); u64 b9  = ROL64(xor3(a22, c1, rc_tmp), 61); u64 b11 = ROL64(xor3(a7,  c1, rc_tmp), 6); u64 b18 = ROL64(xor3(a17, c1, rc_tmp), 15); u64 b20 = ROL64(xor3(a2,  c1, rc_tmp), 62); \
    rc_tmp = ROL64(c4, 1); \
    u64 b3  = ROL64(xor3(a18, c2, rc_tmp), 21); u64 b5  = ROL64(xor3(a3,  c2, rc_tmp), 28); u64 b12 = ROL64(xor3(a13, c2, rc_tmp), 25); u64 b19 = ROL64(xor3(a23, c2, rc_tmp), 56); u64 b21 = ROL64(xor3(a8,  c2, rc_tmp), 55); \
    rc_tmp = ROL64(c0, 1); \
    u64 b4  = ROL64(xor3(a24, c3, rc_tmp), 14); u64 b6  = ROL64(xor3(a9,  c3, rc_tmp), 20); u64 b13 = ROL64(xor3(a19, c3, rc_tmp), 8); u64 b15 = ROL64(xor3(a4,  c3, rc_tmp), 27); u64 b22 = ROL64(xor3(a14, c3, rc_tmp), 39); \
    KECCAK_CHI(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, rval) \
} while (0)

template<int UNROLL>
__device__ __forceinline__ void keccak_1_23(
    u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7, u64 a8, u64 a9,
    u64 a10, u64 a11, u64 a12, u64 a13, u64 a14, u64 a15, u64 a16, u64 a17, u64 a18, u64 a19,
    u64 a20, u64 a21, u64 a22, u64 a23, u64 a24, u64 out[4])
{
    constexpr u64 RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
        0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
        0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
        0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
        0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
        0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
        0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

    if constexpr (UNROLL == 22) {
        #pragma unroll
        for (int r = 1; r < 23; r++) {
            KECCAK_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, RC[r]);
        }
    } else if constexpr (UNROLL == 2) {
        #pragma unroll 1
        for (int r = 1; r < 23; r += 2) {
            KECCAK_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, c_rc[r]);
            KECCAK_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, c_rc[r+1]);
        }
    } else {
        #pragma unroll 1
        for (int r = 1; r < 23; r++) {
            KECCAK_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, c_rc[r]);
        }
    }
    /* Round 23 partial final round: only compute b0..b4 -> out[0..3] (skips 20/25 rho+pi, 21/25 chi). */
    u64 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
    u64 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
    u64 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
    u64 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
    u64 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;
    u64 b0 = xor3(a0,  c4, ROL64(c1, 1));
    u64 b1 = ROL64(xor3(a6,  c0, ROL64(c2, 1)), 44);
    u64 b2 = ROL64(xor3(a12, c1, ROL64(c3, 1)), 43);
    u64 b3 = ROL64(xor3(a18, c2, ROL64(c4, 1)), 21);
    u64 b4 = ROL64(xor3(a24, c3, ROL64(c0, 1)), 14);
    out[0] = (b0 ^ (~b1 & b2)) ^ RC[23];
    out[1] = b1 ^ (~b2 & b3);
    out[2] = b2 ^ (~b3 & b4);
    out[3] = b3 ^ (~b4 & b0);
}

template<int UNROLL>
__device__ __forceinline__ void hash_leaf(const SecretPre &sp, u64 index, u64 out[4]) {
    u64 sec[4];
    {
        u64 a5 = sp.p5 ^ (index << 16);
        u64 c0 = sp.p0 ^ a5;
        u64 d1 = a5 ^ sp.p0_xor_rol_p2;
        u64 d4 = sp.p3 ^ ROL64(c0, 1);
        u64 b0=sp.b0, b1=ROL64(sp.p6^d1,44), b2=sp.b2, b3=sp.b3, b4=ROL64(d4,14);
        u64 b5=sp.b5, b6=ROL64(d4,20), b7=sp.b7, b8=ROL64(PAD_END^d1,45), b9=sp.b9;
        u64 b10=ROL64(sp.p1^d1,1), b11=sp.b11, b12=sp.b12, b13=ROL64(d4,8), b14=sp.b14;
        u64 b15=ROL64(sp.p4^d4,27), b16=ROL64(a5^sp.d0,36), b17=ROL64(d1,10), b18=sp.b18, b19=sp.b19;
        u64 b20=sp.b20, b21=sp.b21, b22=ROL64(d4,39), b23=sp.b23, b24=ROL64(d1,2);
        u64 a0,a1,a2,a3,a4,a5r,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24;
        KECCAK_CHI(a0,a1,a2,a3,a4,a5r,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, 1ULL)
        keccak_1_23<UNROLL>(a0,a1,a2,a3,a4,a5r,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, sec);
    }
    {
        u64 s0=LEAF_DOMAIN, s1=sec[0], s2=sec[1], s3=sec[2], s4=sec[3], s5=index;
        u64 c0=s0^s5, c1=s1^(1ULL|PAD_END), c2=s2, c3=s3, c4=s4;
        u64 d0=c4^ROL64(c1,1), d1=c0^ROL64(c2,1), d2=c1^ROL64(c3,1), d3=c2^ROL64(c4,1), d4=c3^ROL64(c0,1);
        u64 b0=s0^d0, b1=ROL64(1ULL^d1,44), b2=ROL64(d2,43), b3=ROL64(d3,21), b4=ROL64(d4,14);
        u64 b5=ROL64(s3^d3,28), b6=ROL64(d4,20), b7=ROL64(d0,3), b8=ROL64(PAD_END^d1,45), b9=ROL64(d2,61);
        u64 b10=ROL64(s1^d1,1), b11=ROL64(d2,6), b12=ROL64(d3,25), b13=ROL64(d4,8), b14=ROL64(d0,18);
        u64 b15=ROL64(s4^d4,27), b16=ROL64(s5^d0,36), b17=ROL64(d1,10), b18=ROL64(d2,15), b19=ROL64(d3,56);
        u64 b20=ROL64(s2^d2,62), b21=ROL64(d3,55), b22=ROL64(d4,39), b23=ROL64(d0,41), b24=ROL64(d1,2);
        u64 a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24;
        KECCAK_CHI(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, 1ULL)
        keccak_1_23<UNROLL>(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, out);
    }
}

template<int UNROLL>
__device__ __forceinline__ void hash_pair(const u64 l[4], const u64 r[4], u64 out[4]) {
    u64 l0=l[0], l1=l[1], l2=l[2], l3=l[3], r0=r[0], r1=r[1], r2=r[2], r3=r[3];
    u64 c0=l0^r1, c1=l1^r2^PAD_END, c2=l2^r3, c3=l3^1ULL, c4=r0;
    u64 d0=c4^ROL64(c1,1), d1=c0^ROL64(c2,1), d2=c1^ROL64(c3,1), d3=c2^ROL64(c4,1), d4=c3^ROL64(c0,1);
    u64 b0=l0^d0, b1=ROL64(r2^d1,44), b2=ROL64(d2,43), b3=ROL64(d3,21), b4=ROL64(d4,14);
    u64 b5=ROL64(l3^d3,28), b6=ROL64(d4,20), b7=ROL64(d0,3), b8=ROL64(PAD_END^d1,45), b9=ROL64(d2,61);
    u64 b10=ROL64(l1^d1,1), b11=ROL64(r3^d2,6), b12=ROL64(d3,25), b13=ROL64(d4,8), b14=ROL64(d0,18);
    u64 b15=ROL64(r0^d4,27), b16=ROL64(r1^d0,36), b17=ROL64(d1,10), b18=ROL64(d2,15), b19=ROL64(d3,56);
    u64 b20=ROL64(l2^d2,62), b21=ROL64(1ULL^d3,55), b22=ROL64(d4,39), b23=ROL64(d0,41), b24=ROL64(d1,2);
    u64 a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24;
    KECCAK_CHI(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, 1ULL)
    keccak_1_23<UNROLL>(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19,a20,a21,a22,a23,a24, out);
}

__device__ __forceinline__ void store_node(u64 *out, u64 idx, const u64 n[4]) {
    uint4 *vout = (uint4 *)out;
    vout[2 * idx + 0] = make_uint4((u32)n[0], (u32)(n[0] >> 32), (u32)n[1], (u32)(n[1] >> 32));
    vout[2 * idx + 1] = make_uint4((u32)n[2], (u32)(n[2] >> 32), (u32)n[3], (u32)(n[3] >> 32));
}

__device__ __forceinline__ void load_node(const u64 *in, u64 idx, u64 n[4]) {
    const uint4 *vin = (const uint4 *)in;
    uint4 v0 = vin[2 * idx + 0];
    uint4 v1 = vin[2 * idx + 1];
    n[0] = ((u64)v0.y << 32) | v0.x;
    n[1] = ((u64)v0.w << 32) | v0.z;
    n[2] = ((u64)v1.y << 32) | v1.x;
    n[3] = ((u64)v1.w << 32) | v1.z;
}

/* Zero-stack shared-memory subtree kernel for subh in 1..8 (blockDim.x == 128).
 * Dynamic shared memory required: subh * 32 * 128 bytes (24 KB for subh == 6). */
extern "C" __global__ void __launch_bounds__(128, 5)
subtree_smem(const SecretPre sp, u64 * __restrict__ out, u32 base, u32 count, u32 subh) {
    extern __shared__ u32 smem[];
    u32 idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= count) return;
    u32 t = base + idx;
    u32 tid = threadIdx.x;
    u64 first = (u64)t << subh;
    u32 nleaves = 1u << subh;
    u64 root[4];
    for (u32 i = 0; i < nleaves; i++) {
        u64 n[4];
        hash_leaf<2>(sp, first + i, n);
        u32 j = 0;
        while (j < subh && ((i >> j) & 1)) {
            u32 b = (j * 8) * 128 + tid;
            u64 l[4] = {
                ((u64)smem[b + 1*128] << 32) | smem[b + 0*128],
                ((u64)smem[b + 3*128] << 32) | smem[b + 2*128],
                ((u64)smem[b + 5*128] << 32) | smem[b + 4*128],
                ((u64)smem[b + 7*128] << 32) | smem[b + 6*128]
            };
            u64 m[4];
            hash_pair<2>(l, n, m);
            n[0] = m[0]; n[1] = m[1]; n[2] = m[2]; n[3] = m[3];
            j++;
        }
        if (j < subh) {
            u32 b = (j * 8) * 128 + tid;
            smem[b + 0*128] = (u32)n[0]; smem[b + 1*128] = (u32)(n[0] >> 32);
            smem[b + 2*128] = (u32)n[1]; smem[b + 3*128] = (u32)(n[1] >> 32);
            smem[b + 4*128] = (u32)n[2]; smem[b + 5*128] = (u32)(n[2] >> 32);
            smem[b + 6*128] = (u32)n[3]; smem[b + 7*128] = (u32)(n[3] >> 32);
        } else {
            root[0] = n[0]; root[1] = n[1]; root[2] = n[2]; root[3] = n[3];
        }
    }
    store_node(out, (u64)t, root);
}

/* Zero-stack specialized subh == 1 kernel (2 leaves + 1 pair, 4 KB static smem, blockDim.x == 128). */
extern "C" __global__ void __launch_bounds__(128, 5)
subtree_1(const SecretPre sp, u64 * __restrict__ out, u32 base, u32 count) {
    __shared__ u32 smem[8 * 128];
    u32 idx = blockIdx.x * 128 + threadIdx.x;
    if (idx >= count) return;
    u32 t = base + idx;
    u32 tid = threadIdx.x;
    u64 n[4];
    hash_leaf<1>(sp, (u64)t * 2, n);
    smem[0*128+tid]=(u32)n[0]; smem[1*128+tid]=(u32)(n[0]>>32);
    smem[2*128+tid]=(u32)n[1]; smem[3*128+tid]=(u32)(n[1]>>32);
    smem[4*128+tid]=(u32)n[2]; smem[5*128+tid]=(u32)(n[2]>>32);
    smem[6*128+tid]=(u32)n[3]; smem[7*128+tid]=(u32)(n[3]>>32);
    hash_leaf<1>(sp, (u64)t * 2 + 1, n);
    u64 l[4] = {
        ((u64)smem[1*128+tid]<<32)|smem[0*128+tid], ((u64)smem[3*128+tid]<<32)|smem[2*128+tid],
        ((u64)smem[5*128+tid]<<32)|smem[4*128+tid], ((u64)smem[7*128+tid]<<32)|smem[6*128+tid]
    };
    u64 o[4];
    hash_pair<1>(l, n, o);
    store_node(out, (u64)t, o);
}

/* Generic subtree entry point (preserves original signature for subh in 1..16). */
extern "C" __global__ void subtree(const u64 *pre, u64 *out, u32 base, u32 count, u32 subh) {
    __shared__ SecretPre sp;
    if (threadIdx.x == 0) {
        init_secret_pre(pre, sp);
    }
    __syncthreads();

    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    u32 t = base + idx;

    u64 lvl[PQVRF_MAX_SUBTREE_HEIGHT][4];
    u64 first = (u64)t << subh;
    u32 nleaves = 1u << subh;
    u64 root[4];
    for (u32 i = 0; i < nleaves; i++) {
        u64 n[4];
        hash_leaf<2>(sp, first + i, n);
        u32 j = 0;
        while (j < subh && ((i >> j) & 1)) {
            u64 m[4];
            hash_pair<2>(lvl[j], n, m);
            n[0] = m[0]; n[1] = m[1]; n[2] = m[2]; n[3] = m[3];
            j++;
        }
        if (j < subh) {
            lvl[j][0] = n[0]; lvl[j][1] = n[1]; lvl[j][2] = n[2]; lvl[j][3] = n[3];
        } else {
            root[0] = n[0]; root[1] = n[1]; root[2] = n[2]; root[3] = n[3];
        }
    }
    store_node(out, (u64)t, root);
}

/* Vectorized full-unroll pair reduction (0B stack, 0 spills across all architectures). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define REDUCE_MIN_BLOCKS 4
#else
#define REDUCE_MIN_BLOCKS 3
#endif
extern "C" __global__ void __launch_bounds__(256, REDUCE_MIN_BLOCKS)
reduce(const u64 * __restrict__ in, u64 * __restrict__ out, u32 count) {
    u32 i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    u64 l[4], r[4], o[4];
    load_node(in, 2 * (u64)i, l);
    load_node(in, 2 * (u64)i + 1, r);
    hash_pair<22>(l, r, o);
    store_node(out, (u64)i, o);
}

/* Single-block shared-memory reduction of the top top_levels (<= 10, i.e. <= 1024 input nodes)
 * plus gather of FirstSubtree and lower-level siblings into a single contiguous output buffer:
 *   out[0]                 = FirstSubtree (nodes[first_offset])
 *   out[1 .. top]          = Siblings[0 .. top-1]
 *   out[top + 1]           = Root
 * Launched with 1 block of 512 threads (handles top_levels in 0..10).
 * Level k (0 <= k < base_levels) starts at nodes[offsets[k]] where offsets[0] = 0 and
 * offsets[k] = sum_{m=0..k-1} (subtrees >> m). start_level = top - top_levels.
 * Note: first_level is 0 for normal subh >= 1, or > 0 when using subh == 0 internally. */
extern "C" __global__ void
reduce_top_gather(const u64 * __restrict__ nodes, u64 * __restrict__ out,
                  u64 subtrees, u32 first_level, u32 top, u32 top_levels) {
    __shared__ u64 smem[1024][4];
    u32 tid = threadIdx.x;
    u32 start_level = top - top_levels;

    /* Compute starting node offset of start_level:
     * offset(L) = 2*subtrees - (subtrees >> (L-1)) for L >= 1, 0 for L == 0. */
    u64 start_off = (start_level == 0) ? 0ULL : (2ULL * subtrees - (subtrees >> (start_level - 1)));
    u32 n_in = 1u << top_levels;

    /* Thread 0 gathers FirstSubtree and lower-level siblings (k = first_level .. start_level - 1). */
    if (tid == 0) {
        u64 first_off = (first_level == 0) ? 0ULL : (2ULL * subtrees - (subtrees >> (first_level - 1)));
        u64 tmp[4];
        load_node(nodes, first_off, tmp);
        store_node(out, 0, tmp);

        u64 off = first_off;
        u64 level_len = subtrees >> first_level;
        for (u32 k = first_level; k < start_level; k++) {
            load_node(nodes, off + 1, tmp);
            store_node(out, 1 + (k - first_level), tmp);
            off += level_len;
            level_len >>= 1;
        }
    }

    /* Load the n_in (<= 1024) input nodes of start_level into shared memory (512 threads, 2 each). */
    if (tid < n_in) {
        load_node(nodes, start_off + tid, smem[tid]);
    }
    if (tid + 512 < n_in) {
        load_node(nodes, start_off + tid + 512, smem[tid + 512]);
    }
    __syncthreads();

    /* Reduce level by level in shared memory, recording sibling (node 1) at each level. */
    u32 cur_n = n_in;
    for (u32 step = 0; step < top_levels; step++) {
        u32 lvl = start_level + step;
        if (tid == 0 && lvl >= first_level) {
            store_node(out, 1 + (lvl - first_level), smem[1]);
        }
        cur_n >>= 1;
        u64 o[4];
        if (tid < cur_n) {
            hash_pair<2>(smem[2 * tid], smem[2 * tid + 1], o);
        }
        __syncthreads();
        if (tid < cur_n) {
            smem[tid][0] = o[0]; smem[tid][1] = o[1]; smem[tid][2] = o[2]; smem[tid][3] = o[3];
        }
        __syncthreads();
    }

    if (tid == 0) {
        /* If top_levels == 0 and first_level == top, out[0] was already stored above. */
        store_node(out, 1 + (top - first_level), smem[0]);
    }
}
