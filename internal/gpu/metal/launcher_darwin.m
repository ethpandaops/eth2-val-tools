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
        id<MTLFunction> subtreeFunction = [library newFunctionWithName:@"subtree"];
        if (subtreeFunction == nil) {
            return fail(err, err_len, @"the shader has no subtree function");
        }
        id<MTLFunction> reduceFunction = [library newFunctionWithName:@"reduce"];
        if (reduceFunction == nil) {
            return fail(err, err_len, @"the shader has no reduce function");
        }
        id<MTLComputePipelineState> subtreePipeline = [device newComputePipelineStateWithFunction:subtreeFunction error:&error];
        if (subtreePipeline == nil) {
            return fail(err, err_len, error.localizedDescription);
        }
        id<MTLComputePipelineState> reducePipeline = [device newComputePipelineStateWithFunction:reduceFunction error:&error];
        if (reducePipeline == nil) {
            return fail(err, err_len, error.localizedDescription);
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
        worker.queue = queue;
        worker.laneBuffer = laneBuffer;
        worker.nodes = nil;
        worker.nodesLength = 0;
        *handle = (__bridge_retained void *)worker;
        return 0;
    }
}

int pqvrf_metal_run(void *handle, const uint32_t *lanes, int depth, int subtree_height, uint32_t *out, char *err, int err_len) {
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

        int top = depth - subtree_height;
        /* The shader addresses the subtrees with 32 bits. */
        if (top < 0 || top > 32) {
            return fail(err, err_len, [NSString stringWithFormat:@"invalid tree depth %d for subtree height %d", depth, subtree_height]);
        }
        NSUInteger subtrees = (NSUInteger)1 << top;
        NSUInteger length = 2 * subtrees * 32;
        if (worker.nodes == nil || worker.nodesLength != length) {
            if (length > device.maxBufferLength) {
                return fail(err, err_len, [NSString stringWithFormat:@"the tree buffer needs %llu MiB, the device allows %llu MiB per buffer: raise the subtree height (--gpu-subtree-height)",
                                                                     (unsigned long long)(length >> 20), (unsigned long long)(device.maxBufferLength >> 20)]);
            }
            worker.nodes = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
            worker.nodesLength = length;
            if (worker.nodes == nil) {
                return fail(err, err_len, @"could not allocate the tree buffer");
            }
        }
        id<MTLBuffer> nodes = worker.nodes;
        memcpy(laneBuffer.contents, lanes, 14 * 4);

        NSUInteger offsets[64];
        NSUInteger offset = 0;
        for (int k = 0; k <= top; k++) {
            offsets[k] = offset;
            offset += subtrees >> k;
        }

        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (commands == nil) {
            return fail(err, err_len, @"could not create the command buffer");
        }
        NSUInteger parts = subtrees >= 8 ? 8 : 1;
        NSUInteger per = subtrees / parts;
        for (NSUInteger part = 0; part < parts; part++) {
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:subtreePipeline];
            [encoder setBuffer:laneBuffer offset:0 atIndex:0];
            [encoder setBuffer:nodes offset:0 atIndex:1];
            uint32_t base = (uint32_t)(part * per);
            [encoder setBytes:&base length:4 atIndex:2];
            NSUInteger group = MIN(MIN((NSUInteger)256, subtreePipeline.maxTotalThreadsPerThreadgroup), per);
            [encoder dispatchThreads:MTLSizeMake(per, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [encoder endEncoding];
        }
        for (int k = 0; k < top; k++) {
            NSUInteger n = subtrees >> (k + 1);
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:reducePipeline];
            [encoder setBuffer:nodes offset:offsets[k] * 32 atIndex:0];
            [encoder setBuffer:nodes offset:offsets[k + 1] * 32 atIndex:1];
            [encoder dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, n), 1, 1)];
            [encoder endEncoding];
        }
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.error != nil) {
            return fail(err, err_len, commands.error.localizedDescription);
        }

        const uint32_t *words = nodes.contents;
        memcpy(out, words, 32);
        for (int k = 0; k < top; k++) {
            memcpy(out + 8 * (k + 1), words + (offsets[k] + 1) * 8, 32);
        }
        memcpy(out + 8 * (top + 1), words + offsets[top] * 8, 32);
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
    }
}
