/*
 * launcher.h - C interface of the Metal launcher (launcher_darwin.m), used by
 * metal_darwin.go through cgo. Plain C: it can be included on any system.
 *
 * Every function that takes err writes a NUL-terminated message into it (at most
 * err_len bytes) when it fails. All functions return 0 on success and a non-zero
 * value on failure, except pqvrf_metal_device_count and pqvrf_metal_free.
 */
#ifndef PQVRF_METAL_LAUNCHER_H
#define PQVRF_METAL_LAUNCHER_H

#include <stdint.h>

/* The number of Metal devices of the machine. */
int pqvrf_metal_device_count(void);

/* Writes the name of device index into name (NUL-terminated, at most name_len
 * bytes) and the memory the device recommends to use, in bytes, into memory. */
int pqvrf_metal_device_info(int index, char *name, int name_len, uint64_t *memory);

/* Compiles the shader source on device index and stores a new worker in handle.
 * The worker must be released with pqvrf_metal_free. */
int pqvrf_metal_new(int index, const char *source, void **handle, char *err, int err_len);

/* Hashes one tree of the given depth. lanes holds the 14 interleaved 32-bit words of
 * the job prefix; subtree_height is the SUBH the shader of the worker was compiled
 * with. out receives 8 * (depth - subtree_height + 2) words: the root of the first
 * subtree, node 1 of every level above the subtrees from the bottom up, and the root
 * of the tree. Calls on one worker must not overlap. */
int pqvrf_metal_run(void *handle, const uint32_t *lanes, int depth, int subtree_height,
                    uint32_t *out, char *err, int err_len);

/* Releases a worker. handle may be NULL. */
void pqvrf_metal_free(void *handle);

#endif /* PQVRF_METAL_LAUNCHER_H */
