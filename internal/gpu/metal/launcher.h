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

/* Hashes count nodes of one layer of a tree: the roots of count << top subtrees of the
 * height the shader of the worker was compiled with, the first of them subtree
 * first_subtree of the tree, and top levels above them. lanes holds the 14 interleaved
 * 32-bit words of the job prefix. out receives 10 * count words: the count nodes in
 * order. Calls on one worker must not overlap. */
int pqvrf_metal_run(void *handle, const uint32_t *lanes, uint32_t first_subtree,
                    uint64_t count, int top, uint32_t *out, char *err, int err_len);

/* Hashes count nodes of level 10 of the tree of a leanXMSS key: the 1024 * count leaves
 * from the leaf first_leaf on, and the 10 levels above them. key holds the public
 * parameter and the seed of the key as 7 little-endian 64-bit lanes. out receives
 * 3 * count lanes: the count nodes in order, 20 bytes each in 3 lanes. Calls on one
 * worker must not overlap. */
int pqvrf_metal_xmss(void *handle, const uint64_t *key, uint32_t first_leaf, uint64_t count,
                     uint64_t *out, char *err, int err_len);

/* Releases a worker. handle may be NULL. */
void pqvrf_metal_free(void *handle);

#endif /* PQVRF_METAL_LAUNCHER_H */
