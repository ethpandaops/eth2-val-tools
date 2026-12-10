/*
 * platform.h - compiler shim of the VRF tree kernel. The only file with compiler switches.
 *
 * platform.h and vrf.h are written in the subset of C that nvcc, OpenCL C 1.2 and a host C
 * compiler accept. They never #include each other:
 *
 *   CUDA    vrf.cu includes platform.h and vrf.h (built by the Makefile into the fatbin)
 *   OpenCL  the host passes platform.h, vrf.h, vrf.cl as consecutive program sources
 *   host C  define PQVRF_HOST, then include platform.h and vrf.h (hostkernel, tests only)
 *
 * Contract of this file:
 *
 *   u64, u32                  unsigned 64 and 32 bit integers
 *   PQVRF_FN                  qualifier of every function in vrf.h
 *   PQVRF_CONST               qualifier of a file-scope constant table
 *   PQVRF_MAX_SUBTREE_HEIGHT  highest subtree height a kernel accepts, equals
 *                             gpu.MaxSubtreeHeight on the Go side. The lowest is
 *                             PQVRF_BATCH_LOG of vrf.h, gpu.MinSubtreeHeight.
 *
 * The committed CUDA fatbin is built from platform.h, vrf.h and vrf.cu: after an edit of
 * one of them run 'make kernels-docker' in the repository root and commit fatbin/.
 */
#ifndef PQVRF_PLATFORM_H
#define PQVRF_PLATFORM_H

#if defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)

typedef ulong u64;
typedef uint u32;

#define PQVRF_FN static inline
#define PQVRF_CONST __constant

#elif defined(PQVRF_HOST)

typedef unsigned long long u64;
typedef unsigned int u32;

#define PQVRF_FN static
#define PQVRF_CONST static const

#else /* CUDA */

typedef unsigned long long u64;
typedef unsigned int u32;

/* nvcc rejects a plain file-scope const array in device code: it needs __device__. */
#define PQVRF_FN __device__ __forceinline__
#define PQVRF_CONST static __device__ const

#endif

#define PQVRF_MAX_SUBTREE_HEIGHT 16

#endif /* PQVRF_PLATFORM_H */
