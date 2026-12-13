# Arbitrary-length transforms · 2026-12-13

These measurements predate the [shorter Bluestein convolutions](padding.md). Use the recorded revision below to reproduce the original padding and timing comparisons.

Measured with [general.d](general.d) against native implementation `1825129` on the [0.1.0 study machine and toolchains](README.md). Windows and Ubuntu LDC 1.43.0 and DMD 2.114.0 passed DUB tests and DIP1000. Optimized LDC tests passed on both, and Ubuntu AddressSanitizer passed with leak detection disabled.

## Results

Warm double complex forward medians in microseconds, including restoring the input. Each row uses the requested DFT length. The forced run disables the mixed-radix branch in a temporary source copy to measure what Bluestein alone would cost. It leaves powers of two unchanged.

| n | Route | Windows | Ubuntu | Ubuntu forced Bluestein |
|---:|---|---:|---:|---:|
| 97 | Bluestein | 2.53 | 2.08 | 2.48 |
| 240 | Mixed | 1.89 | 1.47 | 5.68 |
| 3,000 | Mixed | 31.10 | 24.04 | 151.51 |
| 4,093 | Bluestein | 146.44 | 122.95 | 166.89 |
| 65,537 | Bluestein | 10,990.97 | 9,911.60 | 10,683.73 |

[Windows data](results/general-win.csv) · [Ubuntu data](results/general-linux.csv) · [Ubuntu forced data](results/general-bluestein.csv)

Each CSV includes both precisions, forward and inverse, real and complex, minimum and maximum timings and required scratch. One warmup batch precedes seven rotating rounds of max(3, floor(32768/n)) repetitions. A rotating result contributes to a checksum. Planning and reference work are excluded. Every timed batch verified zero D GC bytes on the executing thread. Real rows measure GeneralPlan even at 1024, where the one-off API uses the more compact RealPlan.

For n=3000 the complex plan needs 3000 scratch elements versus 8192 for Bluestein. The mixed-radix time range was 23.88–24.16 µs versus 150.77–238.63 µs. The separate runs show scheduling variation even where both paths are identical. The benefit at smooth sizes was substantial enough to keep both algorithms. At 65537 the next convolution size jumps to 262144. See [storage formulas](../notes/design.md#general-lengths-after-010).

## Numerical checks

The external Ubuntu run compares every complex forward bin against a double PocketFFT transform of the same rounded input. Across 12 lengths from 15 through 65537, maximum relative L2 discrepancies were 2.83e−7 for float and 1.03e−15 for double. Maximum absolute round-trip errors over both platforms, combining complex magnitude and real absolute errors, were below 1.23e−6 and 2.15e−15 respectively. These checks use LCG seed 4729 and a periodic imaginary component. Metrics repeat across rows for each input. A NaN in forward_l2 marks a run without the external oracle.

The [unit tests](../tests/main.d) also evaluate direct DFT sums for both directions on every bin at selected lengths through 257 and selected bins at larger lengths through 10007. Real tests check odd last-bin phase, scratch reuse, arbitrary spectral input and the packed power-of-two path. An initial exact equality test between packed and full complex real transforms was inappropriate because the arithmetic order differs. We compare with a scale-aware bound and direct sums.

A scale test with an impulse at index zero of amplitude T.max/1024 produced nonfinite output in every bin at n=1023, 4093 and 8191 in both precisions when convolution scaling followed the inverse. Pre-scaling the cached filter eliminated all six failures. The n=4093 regression checks every bin. Unscaled transforms still require headroom.

## Reproduce

Run from the package root with the compiler paths and optional checkouts in [the benchmark guide](README.md). The normal run needs only Phobos. On Windows use the same flags with the Windows LDC path and quote the output argument `'-of=build/general.exe'`.

```bash
mkdir -p build
flags=(-O3 -release -mcpu=native -enable-inlining -boundscheck=on)
"$L" "${flags[@]}" -Isource -of=build/general benchmarks/general.d source/dfft.d
taskset -c 2 build/general

# Optional differential run, only the PocketFFT entry point is called.
g++ -O3 -march=native -std=c++17 -DNDEBUG -DPOCKETFFT_CACHE_SIZE=8 \
    -I"$EIGEN_D/.upstream/eigen" -I"$POCKET" -c benchmarks/reference.cpp -o build/reference.o
"$L" "${flags[@]}" -Isource -d-version=External -of=build/general \
    benchmarks/general.d source/dfft.d build/reference.o -L-lstdc++
taskset -c 2 build/general

# Isolated control for this revision. Only the constructor dispatch changes.
sed 's/if (smooth(n))/if (false)/' source/dfft.d >build/chirp.d
"$L" "${flags[@]}" -of=build/chirp benchmarks/general.d build/chirp.d
taskset -c 2 build/chirp
```

## Packed real follow-up

[packed.d](packed.d) compares the full complex path in GeneralPlan with GeneralRealPlan. The latter packs even inputs and delegates odd lengths to the full path. For a fixed sample count and precision, both paths read the same samples and inverse bins. This is a comparison of warmed plan execution. It excludes construction, one-off allocation and initial correctness checks.

Median double times in microseconds on the same host with LDC 1.43.0. Each row lists full then packed times. See [Windows](results/packed-win.csv) and [Ubuntu](results/packed-linux.csv) for float results, minima, maxima and minimum required complex scratch counts.

| Length | Platform | Forward full / packed | Inverse full / packed |
|---:|---|---:|---:|
| 3,000 | Windows | 37.70 / 19.30 | 39.87 / 20.26 |
| 3,000 | Ubuntu | 25.92 / 13.32 | 27.58 / 14.36 |
| 8,186 | Windows | 399.24 / 175.94 | 404.41 / 179.06 |
| 8,186 | Ubuntu | 289.66 / 129.30 | 295.56 / 132.86 |

At 3,000 samples the mixed-radix forward scratch requirement fell from 6,000 complex values to 1,500. A single workspace for both directions fell to 3,000. At 8,186 the inner length 4,093 requires Bluestein. Scratch fell from 24,570 to 8,192 for forward or 12,285 for both. Length 97 is an odd control, where the two plans use the same algorithm.

One warmup and nine timed batches rotate through four operations, each with max(4, floor(65536/n)) calls. The driver consumes a rotating result and checks for zero thread-local D GC bytes. Each run uses LCG seed 4729. The largest relative L2 differences between half spectra were 3.58e−7 for float and 7.66e−16 for double. Maximum packed round-trip absolute errors were below 8.35e−7 and 1.89e−15. The unit tests independently check arbitrary inverse spectra and direct sums. They also cover a large impulse at index zero that overflowed during pair recombination before the fix.

```bash
"$L" -O3 -release -mcpu=native -enable-inlining -boundscheck=on -Isource \
    -of=build/packed benchmarks/packed.d source/dfft.d
taskset -c 2 build/packed
```

```powershell
& $L -O3 -release -mcpu=native -enable-inlining -boundscheck=on -Isource '-of=build/packed.exe' benchmarks/packed.d source/dfft.d
./build/packed.exe
```
