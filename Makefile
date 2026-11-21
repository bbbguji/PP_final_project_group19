# Build with MSYS2 g++ (Windows: `mingw32-make`, Linux: `make`).
# All CPU builds share the same flags so that B0, B1 and every OpenMP variant are bit-identical.
#   -ffp-contract=off : forbid FMA contraction (otherwise -march=native may fuse a*b+c differently)
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -ffp-contract=off -std=c++17 -Wall
INC       = -Iinclude
EXE      ?= .exe

BIN = bin/b0_ref$(EXE) bin/seq$(EXE) bin/omp$(EXE)

all: $(BIN)

bin/b0_ref$(EXE): baseline/RTKerrBH_ref.cpp
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

bin/seq$(EXE): src/seq.cpp include/kerr.h include/common.h
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

bin/omp$(EXE): src/omp.cpp include/kerr.h include/common.h
	$(CXX) $(CXXFLAGS) $(INC) -fopenmp $< -o $@

clean:
	rm -f $(BIN)

.PHONY: all clean
