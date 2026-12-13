#!/bin/bash
# Run from the dfft root with the paths in benchmarks/README.md.
set -eu
: "${L:?}" "${STUDY:?}" "${KISS:?}" "${POCKET:?}" "${EIGEN_D:?}"
lib="$STUDY/local/usr/lib/x86_64-linux-gnu"
mkdir -p build
gcc -O3 -march=native -Dkiss_fft_scalar=double -c "$KISS/kiss_fft.c" -o build/kiss.o
g++ -O3 -march=native -std=c++17 -DNDEBUG -DPOCKETFFT_CACHE_SIZE=8 \
    -I"$EIGEN_D/.upstream/eigen" -I"$POCKET" -c benchmarks/reference.cpp -o build/reference.o
"$L" -O3 -release -boundscheck=on -mcpu=native -enable-inlining -d-version=External \
    -Isource -Ibenchmarks -I"$EIGEN_D/source" -I"$STUDY" -i=eigen \
    benchmarks/speed.d benchmarks/kiss.d source/dfft.d "$STUDY/dfftw3/fftw3.d" \
    build/kiss.o build/reference.o -L-lstdc++ -L-L"$lib" -L-l:libfftw3.so.3 -of=build/compare
LD_LIBRARY_PATH="$lib" taskset -c 2 build/compare
