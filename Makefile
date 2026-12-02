CXX      ?= clang++
CXXFLAGS ?= -std=c++23 -O3 -mcpu=native -Wall -Wextra
N        ?= 1024

NVCC      ?= nvcc
NVCCFLAGS ?= -std=c++20 -O3 -arch=native -Xcompiler "-O3 -march=native -Wall -Wextra"
NCUDA     ?= 4096

all: naive bench bench_metal

naive: naive.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

bench: bench.cpp matmul.hpp
	$(CXX) $(CXXFLAGS) -pthread -o $@ bench.cpp

bench_cuda: bench_cuda.cu matmul_cuda.cuh matmul.hpp
	$(NVCC) $(NVCCFLAGS) -Xcompiler -pthread -o $@ bench_cuda.cu -lcublas

bench_metal: bench_metal.mm matmul.hpp
	$(CXX) -std=c++20 -O3 -mcpu=native -fobjc-arc -Wall -Wextra -o $@ bench_metal.mm \
		-framework Metal -framework MetalPerformanceShaders -framework Foundation

run: bench
	./bench $(N)

run_metal: bench_metal
	./bench_metal $(NCUDA)

run_cuda: bench_cuda
	./bench_cuda $(NCUDA)

clean:
	rm -rf naive bench bench_cuda bench_metal *.dSYM

.PHONY: all run run_metal run_cuda clean
