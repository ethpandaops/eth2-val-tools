/*
 * vrf.h - the leanVRF Merkle tree on SHAKE256, shared by all kernels.
 * Requires platform.h. No includes, no compiler switches, no C++.
 *
 * All values are little-endian u64 lanes. A node is 36 bytes, held in PQVRF_NODE_LANES
 * lanes whose last 4 bytes are zero. Pointer arguments are private (stack) memory: an
 * entry point copies what it reads from a device buffer.
 *
 *   keccak_f(s)                       Keccak-f[1600] on a 25-lane state
 *   leaf(secret, index, out)          out = SHAKE256_36("VRF_LEAF" | secret | le64(index)),
 *                                     secret as PQVRF_VALUE_WORDS little-endian u32 words
 *   pair(l, r, out)                   out = SHAKE256_36(l | r)
 *   subtree_root(pre, t, subh, root)  root of the 2^subh leaves starting at leaf t << subh,
 *                                     PQVRF_BATCH_LOG <= subh <= PQVRF_MAX_SUBTREE_HEIGHT
 *
 * The secrets of the 2^PQVRF_BATCH_LOG leaves of batch b are the first 1024 * 36 bytes of
 * SHAKE256("VRF_SECRET" | seed | le64(b)), 36 bytes per leaf: subtree_root squeezes them
 * block by block and hashes each leaf as soon as its secret is read.
 *
 * pre is the 56-byte block "VRF_SECRET" | seed | le64(0) | 0x1f as 7 lanes: the padded
 * input of batch 0. The index of another batch is xored into bytes 42..49.
 *
 * The committed CUDA fatbin is built from platform.h, vrf.h and vrf.cu: after an edit of
 * one of them run 'make kernels-docker' in the repository root and commit fatbin/.
 */
#ifndef PQVRF_VRF_H
#define PQVRF_VRF_H

#define PQVRF_ROL(x, n) (((x) << (n)) | ((x) >> (64 - (n))))

/* The last byte of the SHAKE256 rate (byte 135) carries the final padding bit. */
#define PQVRF_PAD_END ((u64)0x80UL << 56)

/* The byte after a SHAKE256 input: the domain bits of SHAKE and the first padding bit. */
#define PQVRF_SHAKE_PAD ((u64)0x1fUL)

/* A node: 36 bytes, 9 u32 words, in 5 lanes of which the last holds one word. */
#define PQVRF_NODE_LANES 5
#define PQVRF_VALUE_WORDS 9
#define PQVRF_LOW_WORD ((u64)0xffffffffUL)

/* The SHAKE256 rate in u32 words, and the height of the subtree of one secret batch. */
#define PQVRF_RATE_WORDS 34
#define PQVRF_BATCH_LOG 10

/* "VRF_LEAF" as one lane. */
#define PQVRF_LEAF_DOMAIN ((u64)0x4641454c5f465256UL)

PQVRF_CONST u64 pqvrf_rc[24] = {
    (u64)0x0000000000000001UL, (u64)0x0000000000008082UL, (u64)0x800000000000808aUL,
    (u64)0x8000000080008000UL, (u64)0x000000000000808bUL, (u64)0x0000000080000001UL,
    (u64)0x8000000080008081UL, (u64)0x8000000000008009UL, (u64)0x000000000000008aUL,
    (u64)0x0000000000000088UL, (u64)0x0000000080008009UL, (u64)0x000000008000000aUL,
    (u64)0x000000008000808bUL, (u64)0x800000000000008bUL, (u64)0x8000000000008089UL,
    (u64)0x8000000000008003UL, (u64)0x8000000000008002UL, (u64)0x8000000000000080UL,
    (u64)0x000000000000800aUL, (u64)0x800000008000000aUL, (u64)0x8000000080008081UL,
    (u64)0x8000000000008080UL, (u64)0x0000000080000001UL, (u64)0x8000000080008008UL};

PQVRF_FN void keccak_f(u64 *s) {
    u64 a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4];
    u64 a5 = s[5], a6 = s[6], a7 = s[7], a8 = s[8], a9 = s[9];
    u64 a10 = s[10], a11 = s[11], a12 = s[12], a13 = s[13], a14 = s[14];
    u64 a15 = s[15], a16 = s[16], a17 = s[17], a18 = s[18], a19 = s[19];
    u64 a20 = s[20], a21 = s[21], a22 = s[22], a23 = s[23], a24 = s[24];
    for (int r = 0; r < 24; r++) {
        u64 c0 = a0 ^ a5 ^ a10 ^ a15 ^ a20;
        u64 c1 = a1 ^ a6 ^ a11 ^ a16 ^ a21;
        u64 c2 = a2 ^ a7 ^ a12 ^ a17 ^ a22;
        u64 c3 = a3 ^ a8 ^ a13 ^ a18 ^ a23;
        u64 c4 = a4 ^ a9 ^ a14 ^ a19 ^ a24;
        u64 d0 = c4 ^ PQVRF_ROL(c1, 1);
        u64 d1 = c0 ^ PQVRF_ROL(c2, 1);
        u64 d2 = c1 ^ PQVRF_ROL(c3, 1);
        u64 d3 = c2 ^ PQVRF_ROL(c4, 1);
        u64 d4 = c3 ^ PQVRF_ROL(c0, 1);
        u64 b0 = (a0 ^ d0);
        u64 b1 = PQVRF_ROL(a6 ^ d1, 44);
        u64 b2 = PQVRF_ROL(a12 ^ d2, 43);
        u64 b3 = PQVRF_ROL(a18 ^ d3, 21);
        u64 b4 = PQVRF_ROL(a24 ^ d4, 14);
        u64 b5 = PQVRF_ROL(a3 ^ d3, 28);
        u64 b6 = PQVRF_ROL(a9 ^ d4, 20);
        u64 b7 = PQVRF_ROL(a10 ^ d0, 3);
        u64 b8 = PQVRF_ROL(a16 ^ d1, 45);
        u64 b9 = PQVRF_ROL(a22 ^ d2, 61);
        u64 b10 = PQVRF_ROL(a1 ^ d1, 1);
        u64 b11 = PQVRF_ROL(a7 ^ d2, 6);
        u64 b12 = PQVRF_ROL(a13 ^ d3, 25);
        u64 b13 = PQVRF_ROL(a19 ^ d4, 8);
        u64 b14 = PQVRF_ROL(a20 ^ d0, 18);
        u64 b15 = PQVRF_ROL(a4 ^ d4, 27);
        u64 b16 = PQVRF_ROL(a5 ^ d0, 36);
        u64 b17 = PQVRF_ROL(a11 ^ d1, 10);
        u64 b18 = PQVRF_ROL(a17 ^ d2, 15);
        u64 b19 = PQVRF_ROL(a23 ^ d3, 56);
        u64 b20 = PQVRF_ROL(a2 ^ d2, 62);
        u64 b21 = PQVRF_ROL(a8 ^ d3, 55);
        u64 b22 = PQVRF_ROL(a14 ^ d4, 39);
        u64 b23 = PQVRF_ROL(a15 ^ d0, 41);
        u64 b24 = PQVRF_ROL(a21 ^ d1, 2);
        a0 = b0 ^ (~b1 & b2);
        a1 = b1 ^ (~b2 & b3);
        a2 = b2 ^ (~b3 & b4);
        a3 = b3 ^ (~b4 & b0);
        a4 = b4 ^ (~b0 & b1);
        a5 = b5 ^ (~b6 & b7);
        a6 = b6 ^ (~b7 & b8);
        a7 = b7 ^ (~b8 & b9);
        a8 = b8 ^ (~b9 & b5);
        a9 = b9 ^ (~b5 & b6);
        a10 = b10 ^ (~b11 & b12);
        a11 = b11 ^ (~b12 & b13);
        a12 = b12 ^ (~b13 & b14);
        a13 = b13 ^ (~b14 & b10);
        a14 = b14 ^ (~b10 & b11);
        a15 = b15 ^ (~b16 & b17);
        a16 = b16 ^ (~b17 & b18);
        a17 = b17 ^ (~b18 & b19);
        a18 = b18 ^ (~b19 & b15);
        a19 = b19 ^ (~b15 & b16);
        a20 = b20 ^ (~b21 & b22);
        a21 = b21 ^ (~b22 & b23);
        a22 = b22 ^ (~b23 & b24);
        a23 = b23 ^ (~b24 & b20);
        a24 = b24 ^ (~b20 & b21);
        a0 ^= pqvrf_rc[r];
    }
    s[0] = a0;
    s[1] = a1;
    s[2] = a2;
    s[3] = a3;
    s[4] = a4;
    s[5] = a5;
    s[6] = a6;
    s[7] = a7;
    s[8] = a8;
    s[9] = a9;
    s[10] = a10;
    s[11] = a11;
    s[12] = a12;
    s[13] = a13;
    s[14] = a14;
    s[15] = a15;
    s[16] = a16;
    s[17] = a17;
    s[18] = a18;
    s[19] = a19;
    s[20] = a20;
    s[21] = a21;
    s[22] = a22;
    s[23] = a23;
    s[24] = a24;
}

PQVRF_FN void leaf(const u32 *secret, u64 index, u64 *out) {
    u64 s[25];
    for (int k = 0; k < 25; k++) s[k] = 0;
    s[0] = PQVRF_LEAF_DOMAIN;
    for (int k = 0; k < 4; k++) s[1 + k] = (u64)secret[2 * k] | ((u64)secret[2 * k + 1] << 32);
    s[5] = (u64)secret[8] | (index << 32);
    s[6] = (index >> 32) | (PQVRF_SHAKE_PAD << 32);
    s[16] = PQVRF_PAD_END;
    keccak_f(s);
    for (int k = 0; k < 4; k++) out[k] = s[k];
    out[4] = s[4] & PQVRF_LOW_WORD;
}

PQVRF_FN void pair(const u64 *l, const u64 *r, u64 *out) {
    u64 s[25];
    for (int k = 0; k < 25; k++) s[k] = 0;
    for (int k = 0; k < 4; k++) s[k] = l[k];
    s[4] = l[4] | (r[0] << 32);
    for (int k = 0; k < 4; k++) s[5 + k] = (r[k] >> 32) | (r[k + 1] << 32);
    s[9] = PQVRF_SHAKE_PAD;
    s[16] = PQVRF_PAD_END;
    keccak_f(s);
    for (int k = 0; k < 4; k++) out[k] = s[k];
    out[4] = s[4] & PQVRF_LOW_WORD;
}

/*
 * Leaves are hashed in order and merged upwards as soon as a left sibling waits on the
 * same level, so only one pending node per level is kept. The secrets of a batch are
 * read word by word from the squeezed state, which is permuted again when its rate is
 * used up.
 */
PQVRF_FN void subtree_root(const u64 *pre, u32 t, u32 subh, u64 *root) {
    u64 lvl[PQVRF_MAX_SUBTREE_HEIGHT][PQVRF_NODE_LANES];
    u64 first = (u64)t << subh;
    u64 batch = (u64)t << (subh - PQVRF_BATCH_LOG);
    u32 batches = (u32)1 << (subh - PQVRF_BATCH_LOG);
    u32 i = 0;
    for (u32 b = 0; b < batches; b++) {
        u64 s[25];
        u32 pos = 0;
        for (int k = 0; k < 25; k++) s[k] = 0;
        for (int k = 0; k < 7; k++) s[k] = pre[k];
        s[5] ^= (batch + b) << 16;
        s[6] ^= (batch + b) >> 48;
        s[16] = PQVRF_PAD_END;
        keccak_f(s);
        for (u32 e = 0; e < ((u32)1 << PQVRF_BATCH_LOG); e++, i++) {
            u32 secret[PQVRF_VALUE_WORDS];
            u64 n[PQVRF_NODE_LANES];
            int stored = 0;
            for (int k = 0; k < PQVRF_VALUE_WORDS; k++) {
                if (pos == PQVRF_RATE_WORDS) {
                    keccak_f(s);
                    pos = 0;
                }
                secret[k] = (u32)(s[pos >> 1] >> (32 * (pos & 1)));
                pos++;
            }
            leaf(secret, first + i, n);
            for (u32 j = 0; j < subh; j++) {
                if (!stored) {
                    if (((i >> j) & 1) == 0) {
                        for (int k = 0; k < PQVRF_NODE_LANES; k++) lvl[j][k] = n[k];
                        stored = 1;
                    } else {
                        u64 m[PQVRF_NODE_LANES];
                        pair(lvl[j], n, m);
                        for (int k = 0; k < PQVRF_NODE_LANES; k++) n[k] = m[k];
                    }
                }
            }
            if (!stored) {
                for (int k = 0; k < PQVRF_NODE_LANES; k++) root[k] = n[k];
            }
        }
    }
}

#endif /* PQVRF_VRF_H */
