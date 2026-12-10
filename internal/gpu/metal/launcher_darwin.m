/*
 * launcher_darwin.m - the Metal side of the backend (see launcher.h).
 *
 * The shader is compiled at run time with the Metal framework of macOS, so neither
 * Xcode nor a .metallib is needed. A worker is an Objective-C object that owns the
 * device, both pipelines, the command queue and the buffers; the handle the C
 * interface hands out is a retained pointer to it. Compiled with ARC (-fobjc-arc).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include "launcher.h"

@interface PQVRFMetalWorker : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLComputePipelineState> subtreePipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> reducePipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> xmssLeavesPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> xmssReducePipeline;
@property(nonatomic, strong) id<MTLBuffer> xmssNodes;
@property(nonatomic, assign) NSUInteger xmssNodesLength;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLBuffer> nodes;
@property(nonatomic, strong) id<MTLBuffer> laneBuffer;
@property(nonatomic, assign) NSUInteger nodesLength;
@end

@implementation PQVRFMetalWorker
@end

static int fail(char *err, int err_len, NSString *message) {
    const char *text = message != nil ? message.UTF8String : NULL;
    if (text == NULL) {
        text = "unknown metal error";
    }
    if (err != NULL && err_len > 0) {
        strlcpy(err, text, (size_t)err_len);
    }
    return 1;
}

/* All devices of the machine, in the order of MTLCopyAllDevices: the device index of
 * the C interface is the position in this list. The system default device is the
 * fallback when the list is empty. */
static NSArray<id<MTLDevice>> *allDevices(void) {
    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
    if (devices != nil && devices.count > 0) {
        return devices;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        return @[];
    }
    return @[device];
}

/* The pipeline of the kernel function name of library, or nil with the reason in err. */
static id<MTLComputePipelineState> newPipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name, char *err, int err_len) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
        fail(err, err_len, [NSString stringWithFormat:@"the shader has no %@ function", name]);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) {
        fail(err, err_len, error.localizedDescription);
    }
    return pipeline;
}

int pqvrf_metal_device_count(void) {
    @autoreleasepool {
        return (int)allDevices().count;
    }
}

int pqvrf_metal_device_info(int index, char *name, int name_len, uint64_t *memory) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devices = allDevices();
        if (index < 0 || (NSUInteger)index >= devices.count) {
            return 1;
        }
        id<MTLDevice> device = devices[(NSUInteger)index];
        if (name != NULL && name_len > 0) {
            const char *text = device.name.UTF8String;
            strlcpy(name, text != NULL ? text : "", (size_t)name_len);
        }
        if (memory != NULL) {
            *memory = device.recommendedMaxWorkingSetSize;
        }
        return 0;
    }
}

int pqvrf_metal_new(int index, const char *source, void **handle, char *err, int err_len) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devices = allDevices();
        if (index < 0 || (NSUInteger)index >= devices.count) {
            return fail(err, err_len, [NSString stringWithFormat:@"no metal device %d", index]);
        }
        id<MTLDevice> device = devices[(NSUInteger)index];
        NSString *text = [NSString stringWithUTF8String:source];
        if (text == nil) {
            return fail(err, err_len, @"the shader source is not valid UTF-8");
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:text options:nil error:&error];
        if (library == nil) {
            return fail(err, err_len, error.localizedDescription);
        }
        id<MTLComputePipelineState> subtreePipeline = newPipeline(device, library, @"subtree", err, err_len);
        id<MTLComputePipelineState> reducePipeline = newPipeline(device, library, @"reduce", err, err_len);
        id<MTLComputePipelineState> xmssLeavesPipeline = newPipeline(device, library, @"xmss_leaves", err, err_len);
        id<MTLComputePipelineState> xmssReducePipeline = newPipeline(device, library, @"xmss_reduce", err, err_len);
        if (subtreePipeline == nil || reducePipeline == nil || xmssLeavesPipeline == nil || xmssReducePipeline == nil) {
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            return fail(err, err_len, @"could not create the command queue");
        }
        id<MTLBuffer> laneBuffer = [device newBufferWithLength:14 * 4 options:MTLResourceStorageModeShared];
        if (laneBuffer == nil) {
            return fail(err, err_len, @"could not allocate the prefix buffer");
        }

        PQVRFMetalWorker *worker = [[PQVRFMetalWorker alloc] init];
        worker.device = device;
        worker.subtreePipeline = subtreePipeline;
        worker.reducePipeline = reducePipeline;
        worker.xmssLeavesPipeline = xmssLeavesPipeline;
        worker.xmssReducePipeline = xmssReducePipeline;
        worker.xmssNodes = nil;
        worker.xmssNodesLength = 0;
        worker.queue = queue;
        worker.laneBuffer = laneBuffer;
        worker.nodes = nil;
        worker.nodesLength = 0;
        *handle = (__bridge_retained void *)worker;
        return 0;
    }
}

/* The size of a node in the tree buffer: 10 words. */
#define PQVRF_NODE_BYTES 40
/* The highest number of dispatches the subtrees of one job are split into, and the
 * smallest number of subtrees worth a dispatch of their own (gpu.MinPartSubtrees): a
 * dispatch takes at least as long as one thread needs for its subtree. */
#define PQVRF_SUBTREE_PARTS 16
#define PQVRF_MIN_PART_SUBTREES 16384

int pqvrf_metal_run(void *handle, const uint32_t *lanes, uint32_t first_subtree, uint64_t count, int top, uint32_t *out, char *err, int err_len) {
    @autoreleasepool {
        if (handle == NULL) {
            return fail(err, err_len, @"no metal worker");
        }
        PQVRFMetalWorker *worker = (__bridge PQVRFMetalWorker *)handle;
        id<MTLDevice> device = worker.device;
        id<MTLComputePipelineState> subtreePipeline = worker.subtreePipeline;
        id<MTLComputePipelineState> reducePipeline = worker.reducePipeline;
        id<MTLCommandQueue> queue = worker.queue;
        id<MTLBuffer> laneBuffer = worker.laneBuffer;

        /* The shader addresses the subtrees with 32 bits. */
        if (top < 0 || top > 22 || count == 0 || (count << top) > ((uint64_t)1 << 32)) {
            return fail(err, err_len, [NSString stringWithFormat:@"invalid job: %llu nodes, %d levels above the subtrees", (unsigned long long)count, top]);
        }
        NSUInteger subtrees = (NSUInteger)count << top;

        /* Level k has subtrees >> k nodes and starts at node offsets[k]. */
        NSUInteger offsets[32];
        NSUInteger total = 0;
        for (int k = 0; k <= top; k++) {
            offsets[k] = total;
            total += subtrees >> k;
        }
        NSUInteger length = total * PQVRF_NODE_BYTES;
        if (worker.nodes == nil || worker.nodesLength != length) {
            if (length > device.maxBufferLength) {
                return fail(err, err_len, [NSString stringWithFormat:@"the tree buffer needs %llu MiB, the device allows %llu MiB per buffer: raise the subtree height (--gpu-subtree-height)",
                                                                     (unsigned long long)(length >> 20), (unsigned long long)(device.maxBufferLength >> 20)]);
            }
            worker.nodes = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
            worker.nodesLength = length;
            if (worker.nodes == nil) {
                worker.nodesLength = 0;
                return fail(err, err_len, @"could not allocate the tree buffer");
            }
        }
        id<MTLBuffer> nodes = worker.nodes;
        memcpy(laneBuffer.contents, lanes, 14 * 4);

        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (commands == nil) {
            return fail(err, err_len, @"could not create the command buffer");
        }
        NSUInteger parts = MIN((NSUInteger)PQVRF_SUBTREE_PARTS, MAX((NSUInteger)1, subtrees / PQVRF_MIN_PART_SUBTREES));
        NSUInteger per = (subtrees + parts - 1) / parts;
        for (NSUInteger done = 0; done < subtrees; done += per) {
            NSUInteger n = MIN(per, subtrees - done);
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:subtreePipeline];
            [encoder setBuffer:laneBuffer offset:0 atIndex:0];
            [encoder setBuffer:nodes offset:0 atIndex:1];
            uint32_t base = (uint32_t)done;
            [encoder setBytes:&base length:4 atIndex:2];
            [encoder setBytes:&first_subtree length:4 atIndex:3];
            NSUInteger group = MIN(MIN((NSUInteger)256, subtreePipeline.maxTotalThreadsPerThreadgroup), n);
            [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder endEncoding];
        }
        for (int k = 0; k < top; k++) {
            NSUInteger n = subtrees >> (k + 1);
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:reducePipeline];
            [encoder setBuffer:nodes offset:offsets[k] * PQVRF_NODE_BYTES atIndex:0];
            [encoder setBuffer:nodes offset:offsets[k + 1] * PQVRF_NODE_BYTES atIndex:1];
            NSUInteger group = MIN(MIN((NSUInteger)256, reducePipeline.maxTotalThreadsPerThreadgroup), n);
            [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder endEncoding];
        }
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error != nil) {
            return fail(err, err_len, commands.error.localizedDescription);
        }

        const uint8_t *bytes = nodes.contents;
        memcpy(out, bytes + offsets[top] * PQVRF_NODE_BYTES, (size_t)count * PQVRF_NODE_BYTES);
        return 0;
    }
}

/* The size of a node of a leanXMSS key in its buffer: 3 lanes. */
#define PQVRF_XMSS_NODE_BYTES 24
/* The level of the nodes of a leanXMSS job, the highest number of nodes of a job
 * (gpu.MaxXMSSNodes) and the smallest number of leaves worth a dispatch of their own
 * (gpu.MinPartXMSSLeaves). */
#define PQVRF_XMSS_LEVEL 10
#define PQVRF_XMSS_MAX_NODES 4096
#define PQVRF_XMSS_MIN_PART_LEAVES 262144

int pqvrf_metal_xmss(void *handle, const uint64_t *key, uint32_t first_leaf, uint64_t count, uint64_t *out, char *err, int err_len) {
    @autoreleasepool {
        if (handle == NULL) {
            return fail(err, err_len, @"no metal worker");
        }
        PQVRFMetalWorker *worker = (__bridge PQVRFMetalWorker *)handle;
        id<MTLDevice> device = worker.device;
        id<MTLComputePipelineState> leavesPipeline = worker.xmssLeavesPipeline;
        id<MTLComputePipelineState> reducePipeline = worker.xmssReducePipeline;
        id<MTLBuffer> keyBuffer = worker.laneBuffer;

        if (count == 0 || count > PQVRF_XMSS_MAX_NODES) {
            return fail(err, err_len, [NSString stringWithFormat:@"invalid job: %llu leanXMSS nodes", (unsigned long long)count]);
        }
        NSUInteger leaves = (NSUInteger)count << PQVRF_XMSS_LEVEL;

        /* Level k has leaves >> k nodes and starts at node offsets[k]. */
        NSUInteger offsets[PQVRF_XMSS_LEVEL + 1];
        NSUInteger total = 0;
        for (int k = 0; k <= PQVRF_XMSS_LEVEL; k++) {
            offsets[k] = total;
            total += leaves >> k;
        }
        NSUInteger length = total * PQVRF_XMSS_NODE_BYTES;
        if (worker.xmssNodes == nil || worker.xmssNodesLength != length) {
            if (length > device.maxBufferLength) {
                return fail(err, err_len, [NSString stringWithFormat:@"the leanXMSS node buffer needs %llu MiB, the device allows %llu MiB per buffer",
                                                                     (unsigned long long)(length >> 20), (unsigned long long)(device.maxBufferLength >> 20)]);
            }
            worker.xmssNodes = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
            worker.xmssNodesLength = length;
            if (worker.xmssNodes == nil) {
                worker.xmssNodesLength = 0;
                return fail(err, err_len, @"could not allocate the leanXMSS node buffer");
            }
        }
        id<MTLBuffer> nodes = worker.xmssNodes;
        memcpy(keyBuffer.contents, key, 7 * 8);

        id<MTLCommandBuffer> commands = [worker.queue commandBuffer];
        if (commands == nil) {
            return fail(err, err_len, @"could not create the command buffer");
        }
        NSUInteger parts = MIN((NSUInteger)PQVRF_SUBTREE_PARTS, MAX((NSUInteger)1, leaves / PQVRF_XMSS_MIN_PART_LEAVES));
        NSUInteger per = (leaves + parts - 1) / parts;
        for (NSUInteger done = 0; done < leaves; done += per) {
            NSUInteger n = MIN(per, leaves - done);
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:leavesPipeline];
            [encoder setBuffer:keyBuffer offset:0 atIndex:0];
            [encoder setBuffer:nodes offset:0 atIndex:1];
            uint32_t base = (uint32_t)done;
            [encoder setBytes:&base length:4 atIndex:2];
            [encoder setBytes:&first_leaf length:4 atIndex:3];
            NSUInteger group = MIN(MIN((NSUInteger)256, leavesPipeline.maxTotalThreadsPerThreadgroup), n);
            [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder endEncoding];
        }
        for (int k = 0; k < PQVRF_XMSS_LEVEL; k++) {
            NSUInteger n = leaves >> (k + 1);
            uint32_t level = (uint32_t)(k + 1);
            uint32_t first = first_leaf >> (k + 1);
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:reducePipeline];
            [encoder setBuffer:keyBuffer offset:0 atIndex:0];
            [encoder setBuffer:nodes offset:offsets[k] * PQVRF_XMSS_NODE_BYTES atIndex:1];
            [encoder setBuffer:nodes offset:offsets[k + 1] * PQVRF_XMSS_NODE_BYTES atIndex:2];
            [encoder setBytes:&level length:4 atIndex:3];
            [encoder setBytes:&first length:4 atIndex:4];
            NSUInteger group = MIN(MIN((NSUInteger)256, reducePipeline.maxTotalThreadsPerThreadgroup), n);
            [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder endEncoding];
        }
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error != nil) {
            return fail(err, err_len, commands.error.localizedDescription);
        }

        const uint8_t *bytes = nodes.contents;
        memcpy(out, bytes + offsets[PQVRF_XMSS_LEVEL] * PQVRF_XMSS_NODE_BYTES, (size_t)count * PQVRF_XMSS_NODE_BYTES);
        return 0;
    }
}

void pqvrf_metal_free(void *handle) {
    @autoreleasepool {
        if (handle == NULL) {
            return;
        }
        /* The transfer hands the retained reference back to ARC, which releases the
         * worker, and with it the device objects, at the end of this scope. */
        PQVRFMetalWorker *worker = (__bridge_transfer PQVRFMetalWorker *)handle;
        worker.nodes = nil;
        worker.xmssNodes = nil;
    }
}
