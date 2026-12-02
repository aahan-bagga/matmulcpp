CXX      ?= clang++
CXXFLAGS ?= -std=c++23 -O3 -mcpu=native -Wall -Wextra
N        ?= 1024

all: naive bench

naive: naive.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

bench: bench.cpp matmul.hpp
	$(CXX) $(CXXFLAGS) -pthread -o $@ bench.cpp

run: bench
	./bench $(N)

clean:
	rm -rf naive bench *.dSYM

.PHONY: all run clean
