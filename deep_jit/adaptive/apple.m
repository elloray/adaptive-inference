// Small, temporary, public-SDK probe. No offline Metal toolchain required.
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }

static NSDictionary *inventory(id<MTLDevice> gpu) {
    NSProcessInfo *info = NSProcessInfo.processInfo;
    NSMutableDictionary *metal = [@{@"available": @(gpu != nil)} mutableCopy];
    if (gpu) {
        metal[@"name"] = gpu.name;
        metal[@"max_threads_x"] = @(gpu.maxThreadsPerThreadgroup.width);
        metal[@"recommended_working_set_bytes"] = @(gpu.recommendedMaxWorkingSetSize);
        if (@available(macOS 10.15, *)) {
            metal[@"unified_memory"] = @(gpu.hasUnifiedMemory);
            metal[@"max_buffer_bytes"] = @(gpu.maxBufferLength);
        }
        if (@available(macOS 13, *))
            metal[@"metal3"] = @([gpu supportsFamily:MTLGPUFamilyMetal3]);
        if (@available(macOS 14, *))
            metal[@"architecture"] = gpu.architecture.name;
    }
    NSMutableDictionary *ane = [@{@"coreml_available": @"unknown"} mutableCopy];
    if (@available(macOS 14, *)) {
        ane[@"coreml_available"] = @NO;
        for (id device in MLModel.availableComputeDevices) {
            if ([device isKindOfClass:MLNeuralEngineComputeDevice.class]) {
                ane[@"coreml_available"] = @YES;
                ane[@"cores"] = @([(MLNeuralEngineComputeDevice *)device totalCoreCount]);
            }
        }
    }
    NSString *thermal = @"unknown";
    switch (info.thermalState) {
        case NSProcessInfoThermalStateNominal: thermal = @"nominal"; break;
        case NSProcessInfoThermalStateFair: thermal = @"fair"; break;
        case NSProcessInfoThermalStateSerious: thermal = @"serious"; break;
        case NSProcessInfoThermalStateCritical: thermal = @"critical"; break;
        default: break;
    }
    return @{@"metal": metal, @"ane": ane, @"physical_bytes": @(info.physicalMemory),
             @"thermal_state": thermal};
}

// Dyadic values make every partial sum exactly representable in FP32.
enum { N = 64, Count = N * N };
static float a(int i) { return ((i * 3 % 17) - 8) / 8.f; }
static float b(int i) { return ((i * 7 % 13) - 6) / 8.f; }

static BOOL correct(const float *out) {
    for (int i = 0; i < Count; ++i) {
        float sum = 0;
        for (int k = 0; k < N; ++k)
            sum += a(i / N * N + k) * b(k * N + i % N);
        if (out[i] != sum) return NO;
    }
    return YES;
}

static NSDictionary *cpu(int rounds) {
    float x[Count], y[Count], z[Count];
    for (int i = 0; i < Count; ++i) { x[i] = a(i); y[i] = b(i); }
    NSMutableArray *times = [NSMutableArray array];
    for (int r = 0; r <= rounds; ++r) {
        uint64_t t = now();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1, x, N, y, N, 0, z, N);
        [times addObject:@(now() - t)];
        if (!correct(z)) return @{@"error": @"sgemm mismatch"};
    }
    return @{@"requested": @"cpu", @"planned": @"Accelerate BLAS", @"actual": @"unknown",
             @"op": @"gemm", @"shape": @[@(N), @(N), @(N)], @"dtype": @"float32",
             @"flops": @(2*N*N*N), @"exact": @YES, @"ns": times};
}

static NSDictionary *metal(id<MTLDevice> gpu, BOOL half, int rounds) {
    if (!gpu) return @{@"error": @"no default Metal device"};
    NSString *code = [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void mm(device const %@ *a [[buffer(0)]], device const %@ *b [[buffer(1)]],"
         "device float *c [[buffer(2)]], uint i [[thread_position_in_grid]]) {"
         "constexpr uint n = %d; if (i >= n*n) return; float s=0;"
         "for(uint k=0;k<n;++k) s+=float(a[i/n*n+k])*float(b[k*n+i%%n]); c[i]=s;}",
         half ? @"half" : @"float", half ? @"half" : @"float", N];
    NSError *err = nil;
    uint64_t start = now();
    id<MTLLibrary> lib = [gpu newLibraryWithSource:code options:nil error:&err];
    if (!lib) return @{@"error": err.localizedDescription ?: @"library failed"};
    id<MTLComputePipelineState> pipe =
        [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mm"] error:&err];
    if (!pipe) return @{@"error": err.localizedDescription ?: @"pipeline failed"};
    uint64_t compiled = now() - start;
    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    id<MTLBuffer> buf[3];
    for (int i = 0; i < 3; ++i) {
        buf[i] = [gpu newBufferWithLength:Count*sizeof(float) options:MTLResourceStorageModeShared];
        if (!buf[i]) return @{@"error": @"shared allocation failed"};
    }
    for (int i = 0; i < Count; ++i) {
        for (int j = 0; j < 2; ++j) {
            float v = j ? b(i) : a(i);
            if (half) ((_Float16 *)buf[j].contents)[i] = v;
            else ((float *)buf[j].contents)[i] = v;
        }
    }
    NSMutableArray *times = [NSMutableArray array], *submit = [NSMutableArray array];
    NSMutableArray *wait = [NSMutableArray array], *device = [NSMutableArray array];
    for (int r = 0; r <= rounds; ++r) @autoreleasepool {
        memset(buf[2].contents, 0xff, Count*sizeof(float));
        uint64_t t = now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        for (int i = 0; i < 3; ++i) [enc setBuffer:buf[i] offset:0 atIndex:i];
        NSUInteger width = pipe.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake((Count+width-1)/width, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        uint64_t committed = now();
        [cmd waitUntilCompleted];
        uint64_t end = now();
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return @{@"error": cmd.error.localizedDescription ?: @"command failed"};
        if (!correct(buf[2].contents)) return @{@"error": @"Metal mismatch"};
        [times addObject:@(end-t)];
        [submit addObject:@(committed-t)];
        [wait addObject:@(end-committed)];
        if (cmd.GPUEndTime > cmd.GPUStartTime && cmd.GPUStartTime > 0)
            [device addObject:@((cmd.GPUEndTime-cmd.GPUStartTime)*1e9)];
    }
    return @{@"requested": @"gpu", @"planned": gpu.name, @"actual": @"gpu",
             @"op": @"gemm", @"shape": @[@(N), @(N), @(N)], @"dtype": half ? @"float16" : @"float32",
             @"accumulator": @"float32", @"output": @"float32", @"flops": @(2*N*N*N),
             @"exact": @YES, @"compile_ns": @(compiled), @"ns": times,
             @"encode_and_commit_ns": submit, @"wait_ns": wait, @"gpu_interval_ns": device};
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        NSString *mode = @(argv[1]);
        int rounds = atoi(argv[2]);
        NSDictionary *result;
        if ([mode isEqual:@"inventory"]) result = inventory(MTLCreateSystemDefaultDevice());
        else if ([mode isEqual:@"cpu"]) result = cpu(rounds);
        else result = metal(MTLCreateSystemDefaultDevice(), [mode isEqual:@"metal16"], rounds);
        NSData *data = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
        if (!data) return 1;
        fwrite(data.bytes, 1, data.length, stdout);
    }
}
