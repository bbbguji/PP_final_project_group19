# CPU build (Windows: `mingw32-make`, Linux/CI: `make`).  GPU build: scripts\build_cuda.bat
#
# All CPU programs share the SAME flags so that B0, B1 and every OpenMP variant are
# bit-identical.  -ffp-contract=off forbids FMA contraction (a*b+c fused into one rounding),
# which would otherwise make results differ in the last bit between builds.
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -ffp-contract=off -std=c++17 -Wall
INC       = -Iinclude
ifeq ($(OS),Windows_NT)
  EXE = .exe
  PY ?= python
else
  EXE =
  PY ?= python3
endif

HDRS = include/kerr.h include/trace.h include/algos.h include/common.h $(wildcard include/integrators/*.h)
BIN  = bin/b0_ref$(EXE) bin/seq$(EXE) bin/omp$(EXE)

all: $(BIN)

bin:
	mkdir -p bin

bin/b0_ref$(EXE): baseline/RTKerrBH_ref.cpp | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/seq$(EXE): src/seq.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

bin/omp$(EXE): src/omp.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) $(INC) -fopenmp $< -o $@

# Debug tool: print the trajectory of one ray (see src/debug_ray.cpp).  Not part of `all`.
bin/debug_ray$(EXE): src/debug_ray.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

# Quick correctness test (also run by CI): B1 and several OpenMP variants must be
# bit-identical to B0 on a small image.
TW ?= 80
TH ?= 45
test: all
	mkdir -p results/_test
	OMP_NUM_THREADS=4 ./bin/b0_ref$(EXE) $(TW) $(TH) results/_test/b0.bin > /dev/null
	./bin/seq$(EXE) --w $(TW) --h $(TH) --out results/_test/b1.bin
	$(PY) eval/validate.py results/_test/b0.bin results/_test/b1.bin
	./bin/omp$(EXE) --w $(TW) --h $(TH) --threads 4 --unit row   --sched static  --chunk 0  --out results/_test/o1.bin
	$(PY) eval/validate.py results/_test/b0.bin results/_test/o1.bin
	./bin/omp$(EXE) --w $(TW) --h $(TH) --threads 4 --unit pixel --sched dynamic --chunk 1  --out results/_test/o2.bin
	$(PY) eval/validate.py results/_test/b0.bin results/_test/o2.bin
	./bin/omp$(EXE) --w $(TW) --h $(TH) --threads 4 --unit tile  --sched guided  --chunk 1  --out results/_test/o3.bin
	$(PY) eval/validate.py results/_test/b0.bin results/_test/o3.bin
	@echo "ALL TESTS PASSED"

# GPU correctness test (local only: CI has no GPU).  Build the CUDA programs first with
# scriptsuild_cuda.bat.  FP64 must match B1; FP32 is reported (known stuck-ray issue).
gpu-test: bin/seq$(EXE)
	$(PY) eval/test_gpu.py

# Function-level hotspots with gprof (works with MinGW g++ on any CPU; no install needed).
# -fno-inline keeps get_derivatives / rk4_step as separate functions so gprof can see them;
# this makes the program slower, so use it only for the *shares*, never for timings.
PW ?= 160
PH ?= 90
gprof: | bin
	$(CXX) -O2 -fno-inline -pg -no-pie -ffp-contract=off -std=c++17 $(INC) src/seq.cpp -o bin/seq_gprof$(EXE)
	cd bin && ./seq_gprof$(EXE) --w $(PW) --h $(PH) > /dev/null && gprof -b -p seq_gprof$(EXE) gmon.out | head -20

# Peak-FLOPS micro-benchmark (CPU).  -fno-tree-vectorize keeps the "scalar" mode scalar
# (the AVX2 mode uses intrinsics and is not affected); -ffp-contract=off keeps mul + add apart.
bin/flops_cpu$(EXE): src/micro/flops_cpu.cpp | bin
	$(CXX) -O3 -march=native -ffp-contract=off -fno-tree-vectorize -std=c++17 -Wall -fopenmp $< -o $@

clean:
	rm -f bin/*

.PHONY: all test gpu-test gprof clean
