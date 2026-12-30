// Metal bridge for tinyasr-blood. Adapted from whisper.blood src/metal_bridge.m (MIT, Hemant), itself
// copied from llama.blood. Changes: tb_ prefix, shader source passed in at runtime, serial encoder,
// no residency sets, safe math.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include "metal_bridge.h"

static _Thread_local char tb_err[4096];
static int32_t tb_fail(const char *msg) { strlcpy(tb_err, msg ? msg : "unknown error", sizeof tb_err); return -1; }
static int32_t tb_fail_ns(NSError *e, const char *fb) { return tb_fail(e ? e.localizedDescription.UTF8String : fb); }
static uint64_t tb_keep(id o) { return (uint64_t)(uintptr_t)(__bridge_retained void *)o; }
#define TB_OBJ(T, h) ((__bridge T)(void *)(uintptr_t)(h))

uint64_t tb_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(tb_err);
    memcpy(buf, tb_err, n < len ? n : len);
    return n < len ? n : len;
}
int32_t tb_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return tb_fail("no Metal device");
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!q) return tb_fail("no command queue");
        *out_dev = tb_keep(d); *out_queue = tb_keep(q);
        return 0;
    }
}
uint64_t tb_device_name(uint64_t dev, uint8_t *buf, size_t len) {
    @autoreleasepool {
        const char *s = TB_OBJ(id<MTLDevice>, dev).name.UTF8String;
        size_t n = strlen(s);
        memcpy(buf, s, n < len ? n : len);
        return n < len ? n : len;
    }
}
int32_t tb_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        id<MTLBuffer> b = [TB_OBJ(id<MTLDevice>, dev) newBufferWithLength:(len ? len : 16) options:MTLResourceStorageModeShared];
        if (!b) return tb_fail("newBufferWithLength failed");
        *out_buf = tb_keep(b);
        return 0;
    }
}
int32_t tb_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    id<MTLBuffer> b = TB_OBJ(id<MTLBuffer>, buf);
    if (off > b.length || len > b.length - off) return tb_fail("buffer write out of range");
    memcpy((uint8_t *)b.contents + off, src, len);
    return 0;
}
int32_t tb_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    id<MTLBuffer> b = TB_OBJ(id<MTLBuffer>, buf);
    if (off > b.length || len > b.length - off) return tb_fail("buffer read out of range");
    memcpy(dst, (const uint8_t *)b.contents + off, len);
    return 0;
}
int32_t tb_library_new(uint64_t dev, const uint8_t *src, size_t src_len, uint64_t *out_lib) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:src length:src_len encoding:NSUTF8StringEncoding];
        if (!s) return tb_fail("shader source is not UTF-8");
        MTLCompileOptions *o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        id<MTLLibrary> l = [TB_OBJ(id<MTLDevice>, dev) newLibraryWithSource:s options:o error:&e];
        if (!l) return tb_fail_ns(e, "shader compile failed");
        *out_lib = tb_keep(l);
        return 0;
    }
}
int32_t tb_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:name length:name_len encoding:NSUTF8StringEncoding];
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n_consts; i++) [v setConstantValue:&consts[i] type:MTLDataTypeUInt atIndex:i];
        id<MTLFunction> f = [TB_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s constantValues:v error:&e];
        if (!f) return tb_fail_ns(e, "kernel not found");
        id<MTLComputePipelineState> p = [TB_OBJ(id<MTLDevice>, dev) newComputePipelineStateWithFunction:f error:&e];
        if (!p) return tb_fail_ns(e, "pipeline failed");
        *out_pipe = tb_keep(p);
        return 0;
    }
}
int32_t tb_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [TB_OBJ(id<MTLCommandQueue>, queue) commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (!e) return tb_fail("no compute encoder");
        *out_cb = tb_keep(cb); *out_enc = tb_keep(e);
        return 0;
    }
}
int32_t tb_enc_pipeline(uint64_t enc, uint64_t pipe) {
    [TB_OBJ(id<MTLComputeCommandEncoder>, enc) setComputePipelineState:TB_OBJ(id<MTLComputePipelineState>, pipe)];
    return 0;
}
int32_t tb_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    id<MTLBuffer> b = TB_OBJ(id<MTLBuffer>, buf);
    if (!b || off >= b.length || index > 30) return tb_fail("bad buffer binding");
    [TB_OBJ(id<MTLComputeCommandEncoder>, enc) setBuffer:b offset:off atIndex:index];
    return 0;
}
int32_t tb_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    if (n == 0 || n > 1024 || index > 30) return tb_fail("bad params binding");
    [TB_OBJ(id<MTLComputeCommandEncoder>, enc) setBytes:src length:n * 4 atIndex:index];
    return 0;
}
int32_t tb_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    [TB_OBJ(id<MTLComputeCommandEncoder>, enc) dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                              threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return 0;
}
int32_t tb_cb_commit(uint64_t cb, uint64_t enc) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (__bridge_transfer id<MTLComputeCommandEncoder>)(void *)(uintptr_t)enc;
        [e endEncoding];
        [TB_OBJ(id<MTLCommandBuffer>, cb) commit];
        return 0;
    }
}
int32_t tb_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge_transfer id<MTLCommandBuffer>)(void *)(uintptr_t)cb;
        [c waitUntilCompleted];
        *t0 = (uint64_t)(c.GPUStartTime * 1e9); *t1 = (uint64_t)(c.GPUEndTime * 1e9);
        if (c.status != MTLCommandBufferStatusCompleted) return tb_fail_ns(c.error, "command buffer failed");
        return 0;
    }
}
void tb_release(uint64_t h) { if (h) { id o = (__bridge_transfer id)(void *)(uintptr_t)h; (void)o; } }
