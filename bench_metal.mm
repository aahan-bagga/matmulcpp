#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "matmul.hpp"

static double rel_error(const std::vector<float>& ref, const float* got) {
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        max_diff = std::max(max_diff, (double)std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, (double)std::fabs(ref[i]));
    }
    return max_diff / max_ref;
}

static double time_gpu(id<MTLCommandQueue> queue, void (^encode)(id<MTLCommandBuffer>), int reps) {
    double best = 1e30;
    for (int r = 0; r <= reps; ++r) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encode(cb);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            std::fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
            std::exit(1);
        }
        if (r > 0) best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
    }
    return best;
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        std::fprintf(stderr, "pipeline %s failed: %s\n", name, err.localizedDescription.UTF8String);
        std::exit(1);
    }
    return p;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const uint32_t n = argc > 1 ? (uint32_t)std::atoi(argv[1]) : 4096;
        const size_t size = (size_t)n * n, bytes = size * sizeof(float);
        const double flops = 2.0 * n * n * n;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "no Metal GPU found\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@"matmul.metal" encoding:NSUTF8StringEncoding error:&err];
        if (!src) { std::fprintf(stderr, "can't read matmul.metal (run from the project folder)\n"); return 1; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { std::fprintf(stderr, "matmul.metal failed to compile:\n%s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLComputePipelineState> p_naive = make_pipeline(dev, lib, "k_naive");
        id<MTLComputePipelineState> p_coal  = make_pipeline(dev, lib, "k_coalesced");
        id<MTLComputePipelineState> p_tiled = make_pipeline(dev, lib, "k_tiled");
        id<MTLComputePipelineState> p_rb    = make_pipeline(dev, lib, "k_regblock");

        std::printf("n = %u, GPU = %s, CPU threads = %u\n\n", n, dev.name.UTF8String,
                    std::thread::hardware_concurrency());

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> A(size), B(size), ref(size);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B) x = dist(rng);

        auto c0 = std::chrono::steady_clock::now();
        matmul_threaded(A.data(), B.data(), ref.data(), n);
        const double t_cpu = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();

        id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        float* C = (float*)bC.contents;

        auto kernel = ^(id<MTLComputePipelineState> p, MTLSize groups, MTLSize threads) {
            return ^(id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bC offset:0 atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
                [enc endEncoding];
            };
        };

        const NSUInteger g16 = (n + 15) / 16, g32 = (n + 31) / 32, g64 = (n + 63) / 64;

        MPSMatrixDescriptor* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n
                                                                         rowBytes:n * sizeof(float)
                                                                         dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:desc];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:desc];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC descriptor:desc];
        MPSMatrixMultiplication* mps =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
                                                 resultRows:n resultColumns:n interiorColumns:n
                                                      alpha:1.0 beta:0.0];

        struct Stage { const char* name; void (^encode)(id<MTLCommandBuffer>); };
        const Stage stages[] = {
            {"naive",     kernel(p_naive, MTLSizeMake(g16, g16, 1), MTLSizeMake(16, 16, 1))},
            {"coalesced", kernel(p_coal,  MTLSizeMake(g16, g16, 1), MTLSizeMake(16, 16, 1))},
            {"tiled",     kernel(p_tiled, MTLSizeMake(g32, g32, 1), MTLSizeMake(32, 32, 1))},
            {"regblock",  kernel(p_rb,    MTLSizeMake(g64, g64, 1), MTLSizeMake(256, 1, 1))},
            {"mps",       ^(id<MTLCommandBuffer> cb) {
                 [mps encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
             }},
        };

        std::printf("%-12s %10s %10s %12s %10s\n", "stage", "time (ms)", "GFLOP/s", "vs CPU ref", "rel err");
        std::printf("%-12s %10.2f %10.1f %11.1fx %10s\n", "cpu threads", t_cpu * 1e3,
                    flops / t_cpu * 1e-9, 1.0, "-");

        bool all_ok = true;
        for (const auto& s : stages) {
            std::memset(C, 0xFF, bytes);
            const double t = time_gpu(queue, s.encode, 5);
            const double err_v = rel_error(ref, C);
            const bool ok = err_v < 1e-4;
            all_ok &= ok;
            std::printf("%-12s %10.2f %10.1f %11.1fx %10.1e%s\n", s.name, t * 1e3, flops / t * 1e-9,
                        t_cpu / t, err_v, ok ? "" : "  <-- WRONG");
        }
        return all_ok ? 0 : 1;
    }
}
