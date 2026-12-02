# matmulcpp

A naive matrix multiplication in Python and C++, sped up step by step:
**naive → loop reordering → cache tiling → SIMD → threads**,
then the same story again on two GPUs, the M1 Pro's own GPU (Metal) and an NVIDIA GPU (CUDA):
**naive → coalescing → shared-memory tiling → register blocking → vendor library (MPS / cuBLAS)**.

## Run it

```sh
make            # builds ./naive (3x3 demo) and ./bench (all stages)
./naive         # multiplies the two 3x3 matrices
./bench         # times every stage at n = 1024 and checks each against naive
./bench 2048    # any size; doesn't need to be a multiple of the tile size
python3 naive.py        # 3x3 demo, then pure-Python vs numpy at n = 256
```

## Files

| file | what it is |
|---|---|
| `naive.py` | Pure-Python triple loop, timed against numpy |
| `naive.cpp` | The 3x3 C++ starter, finished |
| `matmul.hpp` | Every C++ stage, each commented with *why* it's faster |
| `bench.cpp` | Times each stage and verifies its output against naive |
| `matmul.metal` | Every Apple GPU (Metal) stage, mirroring the CUDA ones |
| `bench_metal.mm` | Times each Apple GPU stage and Apple's MPS, verified against the CPU result |
| `matmul_cuda.cuh` | Every CUDA stage, each commented with *why* it's faster |
| `bench_cuda.cu` | Times each GPU stage, verifies it against the CPU result, and measures copy cost |
| `results/` | Raw `bench_cuda` output from the RTX 5090 |

## Results

Apple M1 Pro (8 performance + 2 efficiency cores), Apple clang 17, `-O3 -mcpu=native`, float32, best of 3 runs.

**n = 1024**

| stage | time | GFLOP/s | vs naive |
|---|---:|---:|---:|
| naive (i, j, k) | 1398 ms | 1.5 | 1× |
| reordered (i, k, j) | 88 ms | 24 | 16× |
| tiled (64×64×64) | 121 ms | 18 | 12× |
| SIMD (NEON 4×16 micro-kernel) | 29 ms | 74 | 48× |
| threaded (10 threads + SIMD) | 5.9 ms | 364 | **237×** |

**n = 2048:** naive takes 25.9 s and threaded takes 41.5 ms, a **625×** speedup.
Naive gets *worse* per FLOP at this size (0.66 GFLOP/s) because each column of B is now 8 KB apart in memory.

**Python, n = 256:** pure Python takes 623 ms (0.05 GFLOP/s). numpy takes 0.7 ms.
The same naive algorithm in C++ is roughly 30× faster than in Python before any optimisation.

## What each step does

1. **Naive.** The inner loop reads `B[k][j]` down a column, jumping `n` floats each step.
   Nearly every read is a cache miss.
2. **Loop reordering.** Swapping the `j` and `k` loops makes the inner loop read rows of B and C, which are contiguous.
   Every cache line is fully used, and the compiler can auto-vectorise the loop. One line changed, 16× faster.
3. **Cache tiling.** This splits the work into blocks so a piece of B is reused while it's still in cache.
   **On this machine it's slower than reordering alone.** I tried 7 tile shapes and none of them beat it.
   The M1 has very large caches (128 KB L1 per core, 12 MB L2 per performance-core cluster) and strong prefetchers, so the reordered loop wasn't limited by cache misses.
   It was limited by loading and storing `C[i][j]` on every single multiply-add.
   Tiling only pays off when combined with the next step.
4. **SIMD.** A hand-written NEON micro-kernel computes a 4×16 block of C and keeps it in 16 vector registers for a whole block of k (`KC = 256`, so the B block fits in L1).
   Per step it loads 4 vectors of B, broadcasts 4 values of A, and issues 16 fused multiply-adds (64 flops).
   C is now loaded and stored once per 256 steps instead of every step. That's 3× over reordered.
5. **Multithreading.** Rows of C are independent, so each of the 10 threads gets its own slice of rows and runs the SIMD kernel on it.
   No locks are needed. That's about 5× over single-threaded SIMD.

## Apple GPU (Metal)

Runs on the Mac itself, with nothing extra to install. `matmul.metal` is compiled when the program starts.

```sh
make bench_metal
./bench_metal           # n = 4096 (run from the project folder)
./bench_metal 1024      # any size
```

**Results:** M1 Pro, 16-core GPU, n = 4096, float32, best of 5 GPU-timed runs.
A laptop GPU varies with temperature and power state, so repeat runs land 10–20% lower or higher.

| stage | time | GFLOP/s | vs CPU threads |
|---|---:|---:|---:|
| CPU threads (reference, single run) | 886 ms | 155 | 1× |
| naive (uncoalesced) | 1885 ms | 73 | 0.5× |
| coalesced | 453 ms | 304 | 2.0× |
| threadgroup-memory tiled (32×32) | 223 ms | 616 | 4.0× |
| register-blocked (64×64 tile, 4×4 per thread) | 103 ms | 1339 | 8.6× |
| MPS `MPSMatrixMultiplication` | 34 ms | 4099 | 26× |

The stages are the same as the CUDA ones below, in Metal's vocabulary: threadgroup = block,
SIMD-group = warp, threadgroup memory = shared memory.
The M1 has unified memory, so the CPU and GPU share the same RAM and there is no copy step like `cudaMemcpy`.

## GPU (CUDA)

Needs Linux, an NVIDIA GPU and the CUDA toolkit (`nvcc`, cuBLAS). On a vast.ai box, pick a
`nvidia/cuda:12.8` or newer `-devel` image (the `-runtime` images have no `nvcc`, and an RTX 50-series card needs CUDA 12.8+).

```sh
make bench_cuda         # nvcc -arch=native: builds for the GPU in the box
./bench_cuda            # n = 4096
./bench_cuda 8192       # any size
```

Only build `bench_cuda` on the GPU box. Plain `make` builds the Mac programs (`-mcpu=native`, `std::print`),
which a typical Linux CUDA image can't compile.

The `cpu threads` row is the GPU box's own CPU. It's usually x86 with no NEON, so `matmul_threaded` falls back
to plain loops there and is slower than the M1 numbers above. To compare against the Mac, run the same size on both
(`./bench 4096` on the Mac) and compare GFLOP/s.

**Results:** NVIDIA GeForce RTX 5090 (170 SMs, CUDA 12.8, driver 580), n = 4096, float32, best of 5 runs.
Raw output for n = 1024, 4096 and 8192 is in `results/`.

| stage | time | GFLOP/s | vs CPU threads |
|---|---:|---:|---:|
| CPU threads (box's 16-thread AMD Ryzen, no NEON) | 696 ms | 197 | 1× |
| naive (uncoalesced) | 143.6 ms | 958 | 4.9× |
| coalesced | 18.0 ms | 7,653 | 39× |
| shared-memory tiled (32×32) | 14.8 ms | 9,282 | 47× |
| register-blocked (128×128 block, 8×8 per thread) | 6.4 ms | 21,367 | 108× |
| cuBLAS `sgemm` | 2.1 ms | 65,019 | 329× |

- The hand-written register-blocked kernel reaches **21.4 TFLOPS**, a 22× speedup over the naive GPU kernel
  and about a third of cuBLAS (65 TFLOPS, roughly 60% of the card's ~108 TFLOPS peak).
- At **n = 8192** it holds 21.7 TFLOPS, and cuBLAS reaches 68.7 TFLOPS.
- At **n = 1024** register blocking (7.9 TFLOPS) is slightly *slower* than shared-memory tiling (8.4 TFLOPS).
  A 128×128 tile gives only 64 blocks, too few to fill the GPU's 170 SMs.
- **Copies matter at small sizes.** At n = 1024, moving the data to and from the GPU takes 0.65 ms, 13× longer than
  cuBLAS's 0.05 ms multiply. At n = 8192 the copies (46 ms) are still about 3× the multiply (16 ms).

### What each GPU step does

1. **Naive.** One thread per element of C, but `threadIdx.x` picks the *row*, so a warp's 32 threads read A 32 rows apart.
   Each read becomes its own memory transaction.
2. **Coalescing.** Let `threadIdx.x` pick the *column* instead. A warp now reads 32 neighbouring floats of B in one transaction.
   One line changed: the GPU version of loop reordering.
3. **Shared-memory tiling.** Each block copies 32×32 tiles of A and B into shared memory once, then all 1024 threads reuse them.
   32× less global-memory traffic. Unlike on the M1, tiling clearly pays off here: GPUs have small caches and no prefetcher to hide it.
4. **Register blocking.** Each thread computes an 8×8 block of C held in 64 registers, the same idea as the NEON 4×16 micro-kernel.
   Per k step: 16 shared-memory loads feed 64 FMAs, instead of 2 loads per FMA.
5. **cuBLAS.** NVIDIA's tuned SGEMM in plain FP32 (TF32 off), as the ceiling to compare against.

`bench_cuda` also times the host↔device copies. At small n the copies take longer than the multiply,
which is why GPUs only win when the data already lives on the GPU or the matrices are large.

## Correctness

`bench` compares every stage to the naive result (max relative error must be below 1e-4) and exits non-zero if any stage is wrong.
All stages currently match exactly.
`bench_metal` and `bench_cuda` do the same for every GPU stage against the multithreaded CPU result, and fill C with NaN before each stage so a kernel that skips elements can't pass.

## Where to go next

- Pack the A and B blocks into contiguous buffers so the micro-kernel reads purely sequential memory (the BLIS/GotoBLAS approach).
- Compare against Apple Accelerate (`cblas_sgemm`), which uses the M1's AMX matrix units.
- Use a thread pool instead of spawning threads on each call. This matters for small n.
- GPU: `float4` vectorised loads, double-buffered shared memory, warp-level tiling, then tensor cores (TF32 / WMMA) to close the gap to cuBLAS.
