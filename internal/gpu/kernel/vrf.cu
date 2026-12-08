/*
 * vrf.cu - CUDA entry points of the VRF tree kernel.
 *
 *   subtree(pre, out, base, count, subh)
 *       Generic entry point for subh in 1..16 (local-memory lvl stack).
 *       pre    7 u64: "VRF_SECRET" | seed | le64(0) | 0x01 as little-endian lanes
 *       out    node buffer, 4 u64 per node
 *       Thread i < count writes the root of subtree t = base + i (leaves t << subh
 *       up to ((t + 1) << subh) - 1) to out[4 * t ..].
 *   subtree_smem(sp, out, base, count, subh)
 *       Zero-stack shared-memory entry point for subh in 1..8 (blockDim.x == 128,
 *       dynamic shared memory = subh * 32 * 128 bytes). SecretPre is passed by value
 *       in the constant parameter bank (zero per-thread registers).
 *   subtree_1(sp, out, base, count)
 *       Zero-stack specialized entry point for subh == 1 (blockDim.x == 128).
 *   subtree_16t(sp, out, base, count, subh)
 *       16-thread half-warp bit-sliced LOP3+SHFL entry point for subh in 1..8
 *       (blockDim.x == 128, 8 half-warps = 256 subtrees/block, dynamic shared memory
 *       = subh * 16 * 128 * 4 bytes). Requires base % 32 == 0 and count % 32 == 0.
 *   reduce(in, out, count)
 *       Thread i < count writes keccak256(in node 2i | in node 2i + 1) to out node i.
 *       in and out must not overlap.
 *   reduce_top_gather(nodes, out, subtrees, first_level, top, top_levels)
 *       Single-block shared-memory reduction (blockDim.x == 512) of the top
 *       top_levels (<= 10) levels plus gather of FirstSubtree and all lower-level
 *       siblings into contiguous out:
 *         out[0]                         = FirstSubtree (nodes[offset(first_level)])
 *         out[1 .. top - first_level]    = Siblings[0 .. top - first_level - 1]
 *         out[1 + (top - first_level)]   = Root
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

/* ---------- 16-thread half-warp bit-sliced Keccak-f[1600] (LOP3 + SHFL.IDX) ----------
 * Each 16-thread half-warp computes 32 consecutive subtrees in parallel. Thread lane16
 * (0..15) holds 4 bit-positions (4*lane16 + s, s in 0..3) of every 64-bit Keccak lane
 * across all 32 subtrees (bit k of u32 word = subtree hw_t_base + k). All Keccak bit
 * rotations become exact intra-word selects + 16-lane shfl.sync.idx.b32 exchanges, and
 * Theta/Chi become pure 32-bit LOP3.LUT instructions (0x96 / 0xd2). */

__device__ __forceinline__ u32 xor3_u32(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ u32 chi_u32(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xd2;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

/* 16-lane sub-warp indexed shuffle (segmask=0x10, maxLane=0x0f; equivalent to
 * __shfl_sync(0xffffffffu, v, s, 16)). All 32 warp lanes must participate. */
__device__ __forceinline__ u32 shfl16(u32 v, u32 s) {
    u32 r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x101f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(s));
    return r;
}

__device__ __forceinline__ u32 k_bit_mask(int d) {
    if (d == 0) return 0xAAAAAAAAu;
    if (d == 1) return 0xCCCCCCCCu;
    if (d == 2) return 0xF0F0F0F0u;
    if (d == 3) return 0xFF00FF00u;
    return 0xFFFF0000u;
}

struct Idx15 {
    u32 d[16];
    __device__ __forceinline__ void init(u32 l16) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) d[i] = (l16 + (16u - (u32)i)) & 15u;
    }
    template <int D> __device__ __forceinline__ u32 get() const { return d[D & 15]; }
};

template <int R, int S>
__device__ __forceinline__ u32 rol4_one(u32 i0, u32 i1, u32 i2, u32 i3, const Idx15 &li) {
    constexpr int q = R >> 2, rem = R & 3;
    constexpr int src_s = (S - rem) & 3;
    constexpr int dq = (S >= rem ? q : (q + 1)) & 15;
    u32 v = (src_s == 0) ? i0 : (src_s == 1) ? i1 : (src_s == 2) ? i2 : i3;
    if constexpr (dq == 0) return v;
    else return shfl16(v, li.get<dq>());
}

template <int R>
__device__ __forceinline__ void rol4(u32 i0, u32 i1, u32 i2, u32 i3, u32 out[4], const Idx15 &li) {
    out[0] = rol4_one<R, 0>(i0, i1, i2, i3, li);
    out[1] = rol4_one<R, 1>(i0, i1, i2, i3, li);
    out[2] = rol4_one<R, 2>(i0, i1, i2, i3, li);
    out[3] = rol4_one<R, 3>(i0, i1, i2, i3, li);
}

#define R16_LANE(a, b, idx, r_c, r_rot, R) \
    rol4<R>(xor3_u32(a[0][idx], c[0][r_c], r0[r_rot]), \
            xor3_u32(a[1][idx], c[1][r_c], c[0][r_rot]), \
            xor3_u32(a[2][idx], c[2][r_c], c[1][r_rot]), \
            xor3_u32(a[3][idx], c[3][r_c], c[2][r_rot]), b, li)

#define CHI16_SET(a, i0, i1, i2, i3, i4, b0, b1, b2, b3, b4) \
    for (int s = 0; s < 4; ++s) { \
        a[s][i0] = chi_u32(b0[s], b1[s], b2[s]); \
        a[s][i1] = chi_u32(b1[s], b2[s], b3[s]); \
        a[s][i2] = chi_u32(b2[s], b3[s], b4[s]); \
        a[s][i3] = chi_u32(b3[s], b4[s], b0[s]); \
        a[s][i4] = chi_u32(b4[s], b0[s], b1[s]); \
    }

/* Splat a 64-bit value where bits [k_shift .. k_shift+4] vary across subtree k in 0..31
 * (requires bits [k_shift .. k_shift+4] of base_val to be zero, guaranteed by base % 32 == 0). */
__device__ __forceinline__ void splat_idx16(u64 base_val, int k_shift, u32 lane16, u32 o[4]) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int b = (int)(lane16 << 2) + s;
        int d = b - k_shift;
        o[s] = (d >= 0 && d < 5) ? k_bit_mask(d) : (u32)(-(int)((base_val >> b) & 1ULL));
    }
}

/* Untranspose one 64-bit Keccak lane across 32 subtrees within a 16-thread half-warp:
 * thread lane16 receives out_lo16 (for subtree hw_t_base + lane16) and out_hi16 (for
 * subtree hw_t_base + lane16 + 16). All 32 warp lanes must participate. */
__device__ __forceinline__ void untranspose16_u64(
    const u32 v[4], u32 lane16, u32 half_id, u64 &out_lo16, u64 &out_hi16)
{
    u32 shift = half_id * 16u;
    u32 my0_a = 0, my1_a = 0, my2_a = 0, my3_a = 0;
    u32 my0_b = 0, my1_b = 0, my2_b = 0, my3_b = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        u32 b0 = (__ballot_sync(0xffffffffu, (v[0] >> k) & 1u) >> shift) & 0xffffu;
        u32 b1 = (__ballot_sync(0xffffffffu, (v[1] >> k) & 1u) >> shift) & 0xffffu;
        u32 b2 = (__ballot_sync(0xffffffffu, (v[2] >> k) & 1u) >> shift) & 0xffffu;
        u32 b3 = (__ballot_sync(0xffffffffu, (v[3] >> k) & 1u) >> shift) & 0xffffu;
        if ((int)lane16 == k) { my0_a = b0; my1_a = b1; my2_a = b2; my3_a = b3; }
        u32 c0 = (__ballot_sync(0xffffffffu, (v[0] >> (k + 16)) & 1u) >> shift) & 0xffffu;
        u32 c1 = (__ballot_sync(0xffffffffu, (v[1] >> (k + 16)) & 1u) >> shift) & 0xffffu;
        u32 c2 = (__ballot_sync(0xffffffffu, (v[2] >> (k + 16)) & 1u) >> shift) & 0xffffu;
        u32 c3 = (__ballot_sync(0xffffffffu, (v[3] >> (k + 16)) & 1u) >> shift) & 0xffffu;
        if ((int)lane16 == k) { my0_b = c0; my1_b = c1; my2_b = c2; my3_b = c3; }
    }
    u64 ra = 0, rb = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        ra |= ((u64)((my0_a >> i) & 1u) << (4 * i + 0))
            | ((u64)((my1_a >> i) & 1u) << (4 * i + 1))
            | ((u64)((my2_a >> i) & 1u) << (4 * i + 2))
            | ((u64)((my3_a >> i) & 1u) << (4 * i + 3));
        rb |= ((u64)((my0_b >> i) & 1u) << (4 * i + 0))
            | ((u64)((my1_b >> i) & 1u) << (4 * i + 1))
            | ((u64)((my2_b >> i) & 1u) << (4 * i + 2))
            | ((u64)((my3_b >> i) & 1u) << (4 * i + 3));
    }
    out_lo16 = ra;
    out_hi16 = rb;
}

/* 16-thread half-warp bit-sliced subtree kernel for subh in 1..8 (blockDim.x == 128,
 * 8 half-warps = 256 subtrees/block, dynamic smem = subh * 16 * 128 * 4 bytes).
 * Requires base % 32 == 0 and count % 32 == 0. Warp-uniform exit guard ensures all 32
 * lanes of every active warp participate in shfl16 and __ballot_sync. */
extern "C" __global__ void __launch_bounds__(128, 3)
subtree_16t(const SecretPre sp, u64 * __restrict__ out, u32 base, u32 count, u32 subh) {
    constexpr u32 BLK = 128;
    __shared__ u64 smem_sp_raw[25];
    __shared__ u32 smem_sp[25 * 64]; /* bank-conflict-free [f*64 + s*16 + lane16] */
    __shared__ u32 smem_rc[24 * 64]; /* bank-conflict-free [r*64 + s*16 + lane16] */
    extern __shared__ u32 smem_stack[];

    u32 tid = threadIdx.x;
    u32 lane16 = tid & 15u;
    u32 half_in_warp = (tid >> 4) & 1u;

    if (tid == 0) {
        smem_sp_raw[0]  = sp.p0;  smem_sp_raw[1]  = sp.p1;  smem_sp_raw[2]  = sp.p3;
        smem_sp_raw[3]  = sp.p4;  smem_sp_raw[4]  = sp.p5;  smem_sp_raw[5]  = sp.p6;
        smem_sp_raw[6]  = sp.d0;  smem_sp_raw[7]  = sp.p0_xor_rol_p2;
        smem_sp_raw[8]  = sp.b0;  smem_sp_raw[9]  = sp.b2;  smem_sp_raw[10] = sp.b3;
        smem_sp_raw[11] = sp.b5;  smem_sp_raw[12] = sp.b7;  smem_sp_raw[13] = sp.b9;
        smem_sp_raw[14] = sp.b11; smem_sp_raw[15] = sp.b12; smem_sp_raw[16] = sp.b14;
        smem_sp_raw[17] = sp.b18; smem_sp_raw[18] = sp.b19; smem_sp_raw[19] = sp.b20;
        smem_sp_raw[20] = sp.b21; smem_sp_raw[21] = sp.b23;
        smem_sp_raw[22] = LEAF_DOMAIN;
        smem_sp_raw[23] = PAD_END;
        smem_sp_raw[24] = 1ULL;
    }
    __syncthreads();

    for (u32 idx = tid; idx < 25u * 64u; idx += BLK) {
        u32 f = idx >> 6, rem = idx & 63u, s = rem >> 4, l = rem & 15u;
        smem_sp[idx] = (u32)(-(int)((smem_sp_raw[f] >> (4u * l + s)) & 1ULL));
    }
    for (u32 idx = tid; idx < 24u * 64u; idx += BLK) {
        u32 r = idx >> 6, rem = idx & 63u, s = rem >> 4, l = rem & 15u;
        smem_rc[idx] = (u32)(-(int)((c_rc[r] >> (4u * l + s)) & 1ULL));
    }
    __syncthreads();

    u32 global_half = blockIdx.x * (BLK >> 4) + (tid >> 4);
    u32 off = global_half << 5;
    /* Warp-uniform exit: both 16-lane halves of a warp enter or exit together so every
     * active warp reaches shfl16 and __ballot_sync with a full 0xffffffff mask. */
    if ((off & ~63u) >= count) return;
    u64 hw_t_base = (u64)base + (u64)off;

    Idx15 li;
    li.init(lane16);
    u32 nleaves = 1u << subh;
    u32 n[4][4];

    #define SP(f, s) smem_sp[(f) * 64 + (s) * 16 + lane16]

    for (u32 i = 0; i < nleaves; ++i) {
        u32 merges = (u32)__ffs(~i) - 1u;
        if (merges > subh) merges = subh;
        u32 total_phases = 2u + merges;

        for (u32 ph = 0; ph < total_phases; ++ph) {
            u32 a[4][25];
            u32 b0[4], b1[4], b2[4], b3[4], b4[4];

            if (ph == 0u) {
                u64 base_idx = (hw_t_base << subh) + (u64)i;
                u32 idx_sh[4];
                splat_idx16(base_idx << 16, (int)subh + 16, lane16, idx_sh);
                u32 s5[4], c0[4], d1[4], d4[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    s5[s] = SP(4, s) ^ idx_sh[s];
                    c0[s] = SP(0, s) ^ s5[s];
                    d1[s] = s5[s] ^ SP(7, s);
                }
                u32 c0r0 = shfl16(c0[3], li.get<1>());
                d4[0] = SP(2, 0) ^ c0r0;  d4[1] = SP(2, 1) ^ c0[0];
                d4[2] = SP(2, 2) ^ c0[1]; d4[3] = SP(2, 3) ^ c0[2];

                #pragma unroll
                for (int s = 0; s < 4; ++s) { b0[s] = SP(8, s); b2[s] = SP(9, s); b3[s] = SP(10, s); }
                rol4<44>(SP(5, 0) ^ d1[0], SP(5, 1) ^ d1[1], SP(5, 2) ^ d1[2], SP(5, 3) ^ d1[3], b1, li);
                rol4<14>(d4[0], d4[1], d4[2], d4[3], b4, li);
                CHI16_SET(a, 0, 1, 2, 3, 4, b0, b1, b2, b3, b4);
                /* Keccak RCs only set bits 2^j - 1 (s in {0, 1, 3}); s == 2 is always zero. */
                a[0][0] ^= smem_rc[0 * 16 + lane16];
                a[1][0] ^= smem_rc[1 * 16 + lane16];
                a[3][0] ^= smem_rc[3 * 16 + lane16];

                #pragma unroll
                for (int s = 0; s < 4; ++s) { b0[s] = SP(11, s); b2[s] = SP(12, s); b4[s] = SP(13, s); }
                rol4<20>(d4[0], d4[1], d4[2], d4[3], b1, li);
                rol4<45>(SP(23, 0) ^ d1[0], SP(23, 1) ^ d1[1], SP(23, 2) ^ d1[2], SP(23, 3) ^ d1[3], b3, li);
                CHI16_SET(a, 5, 6, 7, 8, 9, b0, b1, b2, b3, b4);

                #pragma unroll
                for (int s = 0; s < 4; ++s) { b1[s] = SP(14, s); b2[s] = SP(15, s); b4[s] = SP(16, s); }
                rol4<1>(SP(1, 0) ^ d1[0], SP(1, 1) ^ d1[1], SP(1, 2) ^ d1[2], SP(1, 3) ^ d1[3], b0, li);
                rol4<8>(d4[0], d4[1], d4[2], d4[3], b3, li);
                CHI16_SET(a, 10, 11, 12, 13, 14, b0, b1, b2, b3, b4);

                #pragma unroll
                for (int s = 0; s < 4; ++s) { b3[s] = SP(17, s); b4[s] = SP(18, s); }
                rol4<27>(SP(3, 0) ^ d4[0], SP(3, 1) ^ d4[1], SP(3, 2) ^ d4[2], SP(3, 3) ^ d4[3], b0, li);
                rol4<36>(s5[0] ^ SP(6, 0), s5[1] ^ SP(6, 1), s5[2] ^ SP(6, 2), s5[3] ^ SP(6, 3), b1, li);
                rol4<10>(d1[0], d1[1], d1[2], d1[3], b2, li);
                CHI16_SET(a, 15, 16, 17, 18, 19, b0, b1, b2, b3, b4);

                #pragma unroll
                for (int s = 0; s < 4; ++s) { b0[s] = SP(19, s); b1[s] = SP(20, s); b3[s] = SP(21, s); }
                rol4<39>(d4[0], d4[1], d4[2], d4[3], b2, li);
                rol4<2>(d1[0], d1[1], d1[2], d1[3], b4, li);
                CHI16_SET(a, 20, 21, 22, 23, 24, b0, b1, b2, b3, b4);
            } else if (ph == 1u) {
                u64 base_idx = (hw_t_base << subh) + (u64)i;
                u32 s5[4];
                splat_idx16(base_idx, (int)subh, lane16, s5);
                u32 c[4][5], d[4][5];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    c[s][0] = SP(22, s) ^ s5[s];
                    c[s][1] = xor3_u32(n[s][0], SP(24, s), SP(23, s));
                    c[s][2] = n[s][1]; c[s][3] = n[s][2]; c[s][4] = n[s][3];
                }
                u32 idx1 = li.get<1>();
                #pragma unroll
                for (int x = 0; x < 5; ++x) {
                    int xp = (x + 4) % 5, xn = (x + 1) % 5;
                    d[0][x] = c[0][xp] ^ shfl16(c[3][xn], idx1);
                    d[1][x] = c[1][xp] ^ c[0][xn];
                    d[2][x] = c[2][xp] ^ c[1][xn];
                    d[3][x] = c[3][xp] ^ c[2][xn];
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) b0[s] = SP(22, s) ^ d[s][0];
                rol4<44>(SP(24, 0) ^ d[0][1], SP(24, 1) ^ d[1][1], SP(24, 2) ^ d[2][1], SP(24, 3) ^ d[3][1], b1, li);
                rol4<43>(d[0][2], d[1][2], d[2][2], d[3][2], b2, li);
                rol4<21>(d[0][3], d[1][3], d[2][3], d[3][3], b3, li);
                rol4<14>(d[0][4], d[1][4], d[2][4], d[3][4], b4, li);
                CHI16_SET(a, 0, 1, 2, 3, 4, b0, b1, b2, b3, b4);
                a[0][0] ^= smem_rc[0 * 16 + lane16];
                a[1][0] ^= smem_rc[1 * 16 + lane16];
                a[3][0] ^= smem_rc[3 * 16 + lane16];

                rol4<28>(n[0][2] ^ d[0][3], n[1][2] ^ d[1][3], n[2][2] ^ d[2][3], n[3][2] ^ d[3][3], b0, li);
                rol4<20>(d[0][4], d[1][4], d[2][4], d[3][4], b1, li);
                rol4<3>(d[0][0], d[1][0], d[2][0], d[3][0], b2, li);
                rol4<45>(SP(23, 0) ^ d[0][1], SP(23, 1) ^ d[1][1], SP(23, 2) ^ d[2][1], SP(23, 3) ^ d[3][1], b3, li);
                rol4<61>(d[0][2], d[1][2], d[2][2], d[3][2], b4, li);
                CHI16_SET(a, 5, 6, 7, 8, 9, b0, b1, b2, b3, b4);

                rol4<1>(n[0][0] ^ d[0][1], n[1][0] ^ d[1][1], n[2][0] ^ d[2][1], n[3][0] ^ d[3][1], b0, li);
                rol4<6>(d[0][2], d[1][2], d[2][2], d[3][2], b1, li);
                rol4<25>(d[0][3], d[1][3], d[2][3], d[3][3], b2, li);
                rol4<8>(d[0][4], d[1][4], d[2][4], d[3][4], b3, li);
                rol4<18>(d[0][0], d[1][0], d[2][0], d[3][0], b4, li);
                CHI16_SET(a, 10, 11, 12, 13, 14, b0, b1, b2, b3, b4);

                rol4<27>(n[0][3] ^ d[0][4], n[1][3] ^ d[1][4], n[2][3] ^ d[2][4], n[3][3] ^ d[3][4], b0, li);
                rol4<36>(s5[0] ^ d[0][0], s5[1] ^ d[1][0], s5[2] ^ d[2][0], s5[3] ^ d[3][0], b1, li);
                rol4<10>(d[0][1], d[1][1], d[2][1], d[3][1], b2, li);
                rol4<15>(d[0][2], d[1][2], d[2][2], d[3][2], b3, li);
                rol4<56>(d[0][3], d[1][3], d[2][3], d[3][3], b4, li);
                CHI16_SET(a, 15, 16, 17, 18, 19, b0, b1, b2, b3, b4);

                rol4<62>(n[0][1] ^ d[0][2], n[1][1] ^ d[1][2], n[2][1] ^ d[2][2], n[3][1] ^ d[3][2], b0, li);
                rol4<55>(d[0][3], d[1][3], d[2][3], d[3][3], b1, li);
                rol4<39>(d[0][4], d[1][4], d[2][4], d[3][4], b2, li);
                rol4<41>(d[0][0], d[1][0], d[2][0], d[3][0], b3, li);
                rol4<2>(d[0][1], d[1][1], d[2][1], d[3][1], b4, li);
                CHI16_SET(a, 20, 21, 22, 23, 24, b0, b1, b2, b3, b4);
            } else {
                u32 j = ph - 2u;
                u32 base_sm = (j * 16u) * BLK + tid;
                u32 l[4][4];
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) l[s][w] = smem_stack[base_sm + (w * 4 + s) * BLK];
                u32 c[4][5], d[4][5];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    c[s][0] = l[s][0] ^ n[s][1];
                    c[s][1] = xor3_u32(l[s][1], n[s][2], SP(23, s));
                    c[s][2] = l[s][2] ^ n[s][3];
                    c[s][3] = l[s][3] ^ SP(24, s);
                    c[s][4] = n[s][0];
                }
                u32 idx1 = li.get<1>();
                #pragma unroll
                for (int x = 0; x < 5; ++x) {
                    int xp = (x + 4) % 5, xn = (x + 1) % 5;
                    d[0][x] = c[0][xp] ^ shfl16(c[3][xn], idx1);
                    d[1][x] = c[1][xp] ^ c[0][xn];
                    d[2][x] = c[2][xp] ^ c[1][xn];
                    d[3][x] = c[3][xp] ^ c[2][xn];
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) b0[s] = l[s][0] ^ d[s][0];
                rol4<44>(n[0][2] ^ d[0][1], n[1][2] ^ d[1][1], n[2][2] ^ d[2][1], n[3][2] ^ d[3][1], b1, li);
                rol4<43>(d[0][2], d[1][2], d[2][2], d[3][2], b2, li);
                rol4<21>(d[0][3], d[1][3], d[2][3], d[3][3], b3, li);
                rol4<14>(d[0][4], d[1][4], d[2][4], d[3][4], b4, li);
                CHI16_SET(a, 0, 1, 2, 3, 4, b0, b1, b2, b3, b4);
                a[0][0] ^= smem_rc[0 * 16 + lane16];
                a[1][0] ^= smem_rc[1 * 16 + lane16];
                a[3][0] ^= smem_rc[3 * 16 + lane16];

                rol4<28>(l[0][3] ^ d[0][3], l[1][3] ^ d[1][3], l[2][3] ^ d[2][3], l[3][3] ^ d[3][3], b0, li);
                rol4<20>(d[0][4], d[1][4], d[2][4], d[3][4], b1, li);
                rol4<3>(d[0][0], d[1][0], d[2][0], d[3][0], b2, li);
                rol4<45>(SP(23, 0) ^ d[0][1], SP(23, 1) ^ d[1][1], SP(23, 2) ^ d[2][1], SP(23, 3) ^ d[3][1], b3, li);
                rol4<61>(d[0][2], d[1][2], d[2][2], d[3][2], b4, li);
                CHI16_SET(a, 5, 6, 7, 8, 9, b0, b1, b2, b3, b4);

                rol4<1>(l[0][1] ^ d[0][1], l[1][1] ^ d[1][1], l[2][1] ^ d[2][1], l[3][1] ^ d[3][1], b0, li);
                rol4<6>(n[0][3] ^ d[0][2], n[1][3] ^ d[1][2], n[2][3] ^ d[2][2], n[3][3] ^ d[3][2], b1, li);
                rol4<25>(d[0][3], d[1][3], d[2][3], d[3][3], b2, li);
                rol4<8>(d[0][4], d[1][4], d[2][4], d[3][4], b3, li);
                rol4<18>(d[0][0], d[1][0], d[2][0], d[3][0], b4, li);
                CHI16_SET(a, 10, 11, 12, 13, 14, b0, b1, b2, b3, b4);

                rol4<27>(n[0][0] ^ d[0][4], n[1][0] ^ d[1][4], n[2][0] ^ d[2][4], n[3][0] ^ d[3][4], b0, li);
                rol4<36>(n[0][1] ^ d[0][0], n[1][1] ^ d[1][0], n[2][1] ^ d[2][0], n[3][1] ^ d[3][0], b1, li);
                rol4<10>(d[0][1], d[1][1], d[2][1], d[3][1], b2, li);
                rol4<15>(d[0][2], d[1][2], d[2][2], d[3][2], b3, li);
                rol4<56>(d[0][3], d[1][3], d[2][3], d[3][3], b4, li);
                CHI16_SET(a, 15, 16, 17, 18, 19, b0, b1, b2, b3, b4);

                rol4<62>(l[0][2] ^ d[0][2], l[1][2] ^ d[1][2], l[2][2] ^ d[2][2], l[3][2] ^ d[3][2], b0, li);
                rol4<55>(SP(24, 0) ^ d[0][3], SP(24, 1) ^ d[1][3], SP(24, 2) ^ d[2][3], SP(24, 3) ^ d[3][3], b1, li);
                rol4<39>(d[0][4], d[1][4], d[2][4], d[3][4], b2, li);
                rol4<41>(d[0][0], d[1][0], d[2][0], d[3][0], b3, li);
                rol4<2>(d[0][1], d[1][1], d[2][1], d[3][1], b4, li);
                CHI16_SET(a, 20, 21, 22, 23, 24, b0, b1, b2, b3, b4);
            }

            auto do_round16 = [&](int r) {
                u32 c[4][5];
                #pragma unroll
                for (int s = 0; s < 4; ++s)
                    #pragma unroll
                    for (int x = 0; x < 5; ++x)
                        c[s][x] = xor3_u32(xor3_u32(a[s][x], a[s][x + 5], a[s][x + 10]), a[s][x + 15], a[s][x + 20]);
                u32 r0[5];
                u32 idx1 = li.get<1>();
                #pragma unroll
                for (int x = 0; x < 5; ++x) r0[x] = shfl16(c[3][x], idx1);

                R16_LANE(a, b0, 0, 4, 1, 0);   R16_LANE(a, b1, 6, 0, 2, 44); R16_LANE(a, b2, 12, 1, 3, 43); R16_LANE(a, b3, 18, 2, 4, 21); R16_LANE(a, b4, 24, 3, 0, 14);
                CHI16_SET(a, 0, 6, 12, 18, 24, b0, b1, b2, b3, b4);
                a[0][0] ^= smem_rc[r * 64 + 0 * 16 + lane16];
                a[1][0] ^= smem_rc[r * 64 + 1 * 16 + lane16];
                a[3][0] ^= smem_rc[r * 64 + 3 * 16 + lane16];

                R16_LANE(a, b0, 3, 2, 4, 28);  R16_LANE(a, b1, 9, 3, 0, 20);  R16_LANE(a, b2, 10, 4, 1, 3);  R16_LANE(a, b3, 16, 0, 2, 45); R16_LANE(a, b4, 22, 1, 3, 61);
                CHI16_SET(a, 3, 9, 10, 16, 22, b0, b1, b2, b3, b4);
                R16_LANE(a, b0, 1, 0, 2, 1);   R16_LANE(a, b1, 7, 1, 3, 6);   R16_LANE(a, b2, 13, 2, 4, 25); R16_LANE(a, b3, 19, 3, 0, 8);  R16_LANE(a, b4, 20, 4, 1, 18);
                CHI16_SET(a, 1, 7, 13, 19, 20, b0, b1, b2, b3, b4);
                R16_LANE(a, b0, 4, 3, 0, 27);  R16_LANE(a, b1, 5, 4, 1, 36);  R16_LANE(a, b2, 11, 0, 2, 10); R16_LANE(a, b3, 17, 1, 3, 15); R16_LANE(a, b4, 23, 2, 4, 56);
                CHI16_SET(a, 4, 5, 11, 17, 23, b0, b1, b2, b3, b4);
                R16_LANE(a, b0, 2, 1, 3, 62);  R16_LANE(a, b1, 8, 2, 4, 55);  R16_LANE(a, b2, 14, 3, 0, 39); R16_LANE(a, b3, 15, 4, 1, 41); R16_LANE(a, b4, 21, 0, 2, 2);
                CHI16_SET(a, 2, 8, 14, 15, 21, b0, b1, b2, b3, b4);

                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    u32 t[25];
                    t[0]  = a[s][0];  t[1]  = a[s][6];  t[2]  = a[s][12]; t[3]  = a[s][18]; t[4]  = a[s][24];
                    t[5]  = a[s][3];  t[6]  = a[s][9];  t[7]  = a[s][10]; t[8]  = a[s][16]; t[9]  = a[s][22];
                    t[10] = a[s][1];  t[11] = a[s][7];  t[12] = a[s][13]; t[13] = a[s][19]; t[14] = a[s][20];
                    t[15] = a[s][4];  t[16] = a[s][5];  t[17] = a[s][11]; t[18] = a[s][17]; t[19] = a[s][23];
                    t[20] = a[s][2];  t[21] = a[s][8];  t[22] = a[s][14]; t[23] = a[s][15]; t[24] = a[s][21];
                    #pragma unroll
                    for (int k = 0; k < 25; ++k) a[s][k] = t[k];
                }
            };

            #pragma unroll 1
            for (int r = 1; r < 23; r += 2) {
                do_round16(r);
                do_round16(r + 1);
            }

            /* Round 23 partial final round: only output lanes 0..3. */
            {
                u32 c[4][5];
                #pragma unroll
                for (int s = 0; s < 4; ++s)
                    #pragma unroll
                    for (int x = 0; x < 5; ++x)
                        c[s][x] = xor3_u32(xor3_u32(a[s][x], a[s][x + 5], a[s][x + 10]), a[s][x + 15], a[s][x + 20]);
                u32 r0[5];
                u32 idx1 = li.get<1>();
                #pragma unroll
                for (int x = 0; x < 5; ++x) r0[x] = shfl16(c[3][x], idx1);
                R16_LANE(a, b0, 0, 4, 1, 0); R16_LANE(a, b1, 6, 0, 2, 44); R16_LANE(a, b2, 12, 1, 3, 43); R16_LANE(a, b3, 18, 2, 4, 21); R16_LANE(a, b4, 24, 3, 0, 14);
                n[0][0] = chi_u32(b0[0], b1[0], b2[0]) ^ smem_rc[23 * 64 + 0 * 16 + lane16];
                n[1][0] = chi_u32(b0[1], b1[1], b2[1]) ^ smem_rc[23 * 64 + 1 * 16 + lane16];
                n[2][0] = chi_u32(b0[2], b1[2], b2[2]);
                n[3][0] = chi_u32(b0[3], b1[3], b2[3]) ^ smem_rc[23 * 64 + 3 * 16 + lane16];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    n[s][1] = chi_u32(b1[s], b2[s], b3[s]);
                    n[s][2] = chi_u32(b2[s], b3[s], b4[s]);
                    n[s][3] = chi_u32(b3[s], b4[s], b0[s]);
                }
            }
        }
        if (merges < subh) {
            u32 base_sm = (merges * 16u) * BLK + tid;
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                #pragma unroll
                for (int s = 0; s < 4; ++s) smem_stack[base_sm + (w * 4 + s) * BLK] = n[s][w];
        }
    }
    #undef SP

    u64 out_a[4], out_b[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        u32 vw[4] = {n[0][w], n[1][w], n[2][w], n[3][w]};
        untranspose16_u64(vw, lane16, half_in_warp, out_a[w], out_b[w]);
    }
    if (off + lane16 < count) {
        store_node(out, hw_t_base + (u64)lane16, out_a);
    }
    if (off + lane16 + 16u < count) {
        store_node(out, hw_t_base + (u64)(lane16 + 16u), out_b);
    }
}

#undef R16_LANE
#undef CHI16_SET

/* Vectorized full-unroll pair reduction (128-bit uint4 loads/stores). */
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
 *   out[0]                         = FirstSubtree (nodes[offset(first_level)])
 *   out[1 .. top - first_level]    = Siblings[0 .. top - first_level - 1]
 *   out[1 + (top - first_level)]   = Root
 * Launched with 1 block of 512 threads (handles top_levels in 0..10).
 * Level k starts at nodes[offset(k)] where offset(0) = 0 and
 * offset(k) = sum_{m=0..k-1} (subtrees >> m). start_level = top - top_levels.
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
