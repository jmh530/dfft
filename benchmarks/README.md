# Validation and performance · 2026-12-13

The [DPosterior split-chain study](splits.md) compares five workspaces with the current two-plan API and separates the effect of pairing traces from skipping FFT reordering.

The [DUB opt-in experiment](opt_in.md) exercises the paired implementation from separate consumer projects while keeping the default DPosterior build independent of dfft.

For the two-plan API, start with the [forward transform comparison against v0.2.0](api.md) and the [complex result allocation follow-up](complex_copy.md). Both drivers compare implementations in one executable. The historical setup below applies to the earlier experiments.

The native API has since been consolidated into [two plans](../README.md). The comparison drivers and ownership, allocation and UFCS prototypes in this directory measure the API from v0.2.0. They intentionally import the former type names and overloads. Reproduce those experiments against their original source from the checkout root. The [external kernel checks](#external-kernel-checks) use the current API.

## External kernel checks

The [shared check](backend_check.d) exercises the supported natural-order interface through two experimental adapters. [KissFFT](kiss.d) stores forward and inverse configurations and requires separate buffers. [PocketFFT](pocket.d) stores the length, accepts identical input and output, and delegates each call to the public C++ `c2c` function. The [bridge](pocket_bridge.cpp) copies values into live C++ complex objects, preserves the aliasing mode, and catches C++ exceptions. The D wrapper checks the returned status. These checks measure correctness. The bridge copies and per-call allocations make it unsuitable for timing the FFT alone.

From the repository root, set `KISS` and `POCKET` to the source directories at the [pinned revisions](#optional-ubuntu-experiments). Set `DC` to an absolute compiler path. Each adapter can be built independently. The checks passed on Ubuntu WSL x86-64 with GCC/G++ 13.3.0, DMD 2.114.0 (`-O`) and LDC 1.43.0 (replace `-O` with `-O3 -release -boundscheck=on`).

```sh
mkdir -p build/backends
gcc -O2 -Dkiss_fft_scalar=double -c "$KISS/kiss_fft.c" -o build/backends/kiss.o
"$DC" -O -preview=dip1000 -i -Isource -Ibenchmarks -of=build/backends/kiss_check benchmarks/kiss_check.d build/backends/kiss.o
build/backends/kiss_check

g++ -std=c++17 -O2 -Wall -Wextra -I"$POCKET" -c benchmarks/pocket_bridge.cpp -o build/backends/pocket_bridge.o
"$DC" -O -preview=dip1000 -i -Isource -Ibenchmarks -of=build/backends/pocket_check benchmarks/pocket_check.d build/backends/pocket_bridge.o -L-lstdc++
build/backends/pocket_check
```

To test both double kernels in one process, add `-version=WithKiss` (DMD) or `--d-version=WithKiss` (LDC) and `build/backends/kiss.o` to the PocketFFT link command. The additional test inverts each library's natural-order output with the other library at lengths 15, 64, 97 and 257.

KissFFT double and PocketFFT float and double passed at lengths 2, 3, 5, 8, 15, 25, 97, 240, 257 and 1,009. PocketFFT also passed at length 1. Each run compares every complex bin with a direct DFT, checks inverse normalization, and compares the real adapter with native real transforms. It exercises copied plans, input preservation, exact aliasing or rejection, short scratch, and imaginary DC and Nyquist components. The `enforce` checks remain active in release builds. Both adapters cap lengths at 2²⁰ and depend on the tested interleaved complex representation.

## Historical v0.2.0 setup

```sh
mkdir -p build/baseline-v020
git show v0.2.0:source/dfft.d > build/baseline-v020/dfft.d
ldc2 -preview=dip1000 -i -Ibuild/baseline-v020 -Ibenchmarks -run benchmarks/plan_ops_check.d
```

For the historical drivers, replace `-Isource` with `-Ibuild/baseline-v020` and any `-Jsource` with `-Jbuild/baseline-v020` in the linked commands.

Start with [the two-plan investigation](consolidation.md) and [prepared and one-off FFT calls using UFCS](plan_ops.md). Earlier post-v0.2.0 investigations cover [strided transforms and Mir views](stride.md), [FFT specifications and table ownership](ownership.md), [generic table owners](prepare.md), [static array results](static_fft.md) and one-off allocation policies for [real](real_storage.md) and [complex](complex_storage.md) transforms.

For the development version after v0.1.0, see [arbitrary-length results](general.md), [Bluestein padding](padding.md), [radix seven](seven.md), [mixed radix four](four.md), [power-of-two stage fusion](stages.md), [blocked bit reversal with updated external comparisons](reorder.md), [DPosterior diagnostics](downstream.md) and [caller-owned tables](storage.md). The rest of this page describes v0.1.0.

The [historical experiment](#historical-experiment) is separate. The following measurements use this standalone module. Single process, single-threaded transforms on an Intel Core Ultra 7 258V, x86-64, Windows build 26300 and Ubuntu 24.04.4 on WSL2 kernel 6.6.87.2. Windows scheduler unrestricted, Linux standalone times pinned to logical CPU 2. Scheduling and clock variation were visible. Results describe these runs only.

## Native results

Medians in µs for n=16,384, double. Raw nanosecond medians, minima, maxima and maximum D GC bytes per call are in [Windows](results/final-windows.csv) and [Ubuntu](results/final-linux.csv). Different benchmark mixes can change setup and execution costs considerably.

| Operation | Windows | Ubuntu |
|---|---:|---:|
| New complex plan | 73.14 | 100.98 |
| New real plan | 107.14 | 75.23 |
| Complex forward / inverse | 138.49 / 167.41 | 152.68 / 177.74 |
| In-place forward with reset | 144.60 | 183.65 |
| Unordered forward with reset | 106.35 | 113.78 |
| Real forward / inverse | 69.04 / 77.85 | 71.10 / 81.11 |
| Stride-eight gather plus real forward | 74.10 | 88.06 |
| Complex one-off forward / inverse | 233.39 / 254.11 | 263.65 / 279.83 |
| Real one-off forward / inverse | 180.23 / 182.58 | 154.43 / 167.01 |

[Driver](speed.d) uses an LCG seeded with 4729 and periodic imaginary data. One warm batch precedes seven batches in rotating order. Each batch has max(2, min(4096, floor(131072/n))) calls. A rotating output component feeds the reported combined checksum. Delegate overhead is included, particularly visible for small n. Setup rows construct fresh plans with warm runtime and allocator. They do not include process startup. One-off rows include plans, allocation and transform. In-place rows include restoring the input each time to avoid exponential growth. Out-of-place rows include whatever copy the kernel needs. The gather row explicitly copies every eighth scalar before transforming. Native APIs themselves take contiguous slices.

Every warm native path recorded zero thread-local D GC bytes. [DMD profiling](allocations.d) at 1024 found 14 allocations total across a plan of each kind, 100 repetitions of all four directions and one call to each one-off helper. Six complex root arrays, three real factor arrays, four results and one scratch array account for all 14. GC size classes exceed payload. For n≥4 both native plans retain n/2 complex elements (8n bytes for double) plus descriptors. Real inverse uses another n/2 complex elements. Separate time and half-spectrum arrays need n scalars and n/2+1 complex values. One complex in-place transform uses n complex values plus the plan. Peak RSS from `/usr/bin/time` was 120,248 KiB for the whole Ubuntu standalone sweep, including simultaneous arrays, GC pages, Phobos, one-off allocations and strided input. Foreign mallocs are invisible to the GC counter.

## External comparison

[Raw results](results/external.csv). Warm forward, complex double, natural order, distinct preallocated destinations, µs median [min, max]. Each row gets its own plans and appropriate alignment. Eigen-d uses pre-sized matrix owners. FFTW uses aligned arrays with ESTIMATE. PocketFFT includes its API's internal temporary storage and an eight-entry plan cache. C++ uses pointer calls through [reference.cpp](reference.cpp). External libraries may allocate internally. All use optimized native CPU flags. D bounds checks remain on, C/C++ are release builds.

| Implementation | 1,024 | 16,384 |
|---|---:|---:|
| dfft | 4.58 [4.55, 8.29] | 149.55 [136.34, 158.76] |
| Phobos | 18.17 [18.03, 18.70] | 370.53 [336.79, 603.95] |
| KissFFT double | 3.56 [3.53, 3.89] | 92.48 [83.20, 184.98] |
| Eigen KISS | 6.36 [6.29, 6.51] | 134.99 [127.50, 207.76] |
| eigen-d | 5.77 [5.67, 5.84] | 144.85 [127.50, 226.60] |
| PocketFFT | 4.21 [4.10, 4.27] | 166.14 [154.16, 246.14] |
| FFTW Estimate | 1.20 [1.20, 1.21] | 64.18 [60.41, 73.10] |

At 262,144 samples dfft took 5.36 ms and FFTW 2.33 ms. The direct KISS generic prime stage at 97 took 7.05 µs versus 0.90 µs for smooth length 240. Only external implementations ran those lengths. Their reference is PocketFFT. For powers of two the reference is dfft. Relative L2 differences use all bins. The largest Phobos difference was 5.41e−8 (rounded up), while each other double implementation agreed within 1e−15 on the powers of two. NaN in an error column means no separate comparison on that row. Round trips and independent sums are tested separately.

During tuning at 1024 the WSL complex forward median went from 8.99 µs with a special-case length-two butterfly to 8.38 µs after combining the two innermost stages and replacing the bit carry loop. Explicit complex loads and stores instead of generic swap plus moving the two-point case outside the loop brought it to 4.81 µs. These were exploratory runs. Large-size ranges overlapped. The reset comparison isolates the price of permutation. Real packing roughly halves the FFT work. The remaining gap to FFTW is consistent with extra passes and fewer specialized kernels. No hardware counters isolated SIMD or cache effects.

## Accuracy

[Windows](results/accuracy.csv) and [Ubuntu](results/accuracy-linux.csv) record 73 cases per precision each with optimized LDC. Signal IDs 0–6 denote deterministic random, tone, constant, alternating, sparse, large and small. The seed is 137. The large and small cases use max/1024 and 1024 times the smallest normal value through n=256. There are random long cases through 65,536. The last n=8 reuses the large scratch.

[Tests](../tests/main.d) reduce j·k modulo n before independent real-precision quadratic sums for arbitrary forward and inverse data through 256. Let s be the largest absolute real or imaginary input component (1 for all zero). Report maximum absolute bin discrepancy divided by n·s, including near cancellation, and the same scale for reflected real bins versus complex forward. Compare normalized inverse absolute errors on scale s. Round-trip L2 divides by input L2. Parseval compares spectral energy/n to time energy after scaling, avoiding squared overflow. Test tolerance is 12 ε (1+log₂ n), allowing a rounding contribution per stage. These are test bounds on these fixtures, not universal error bounds. Additional tests check nontrivial half-spectrum inversion, DC, Nyquist, linear products, alias contracts, plan reuse, and the shifted unit impulse.

| Maximum across both systems | float | double |
|---|---:|---:|
| Scaled direct forward error | 5.425e−8 | 2.307e−16 |
| Scaled half-spectrum discrepancy | 5.961e−8 | 7.901e−17 |
| Relative round-trip L2 | 2.227e−7 | 4.025e−16 |
| Relative energy discrepancy | 1.055e−7 | 2.498e−14 |

LDC real has 53 mantissa bits here on Windows and 64 on Ubuntu. The Windows energy accumulation at 65,536 contributed the largest Parseval difference. Wider reference arithmetic is platform-dependent. No portable extended-precision API is promised. Unscaled sums can overflow before the final division. Subnormals can lose precision. No special NaN or infinity propagation is specified.

[Root probe](roots.d) compares radial drift over the first half of a shifted impulse spectrum with repeated multiplication by one rounded root. At 262,144, maximum double squared-magnitude error was 1.24e−11 recurrent versus at most 1.34e−15 native. For float it was 8.12e−5 versus 6.08e−7. [Ubuntu](results/roots.csv) · [Windows](results/roots-windows.csv). The Phobos n=8 reproducer still printed 0.99999996577145822 on Windows LDC and DMD and Ubuntu LDC.

## Posterior replay

[Current results](results/posterior.csv) come from [posterior.py](posterior.py). It inserts the public unordered plan into a temporary copy of the prior paired backend and removes the redundant inverse divisor. It leaves ranking, centering, lag-64 switch for half lengths ≥512, near-zero direct rechecks, termination, driver data and FFTW calls in place. D is the original single-chain kernel, dfft the paired one. These compare application strategies as well as libraries. The script requires the retained studies, outside the package.

All 1,770 R posterior 1.5.0 cases passed at 1e−11 relative tolerance (1,767 finite, three NaNs, largest finite relative error 1.118e−12 rounded up). All 20 separate simple cases passed. Seed 10 gave 2740.077320512184 versus 2740.07732051284. This replay exercises the CmdStanD harness, not a modification to DPosterior.

Four persistent chains, 16,384 draws each, ms medians, 13 calls after two warmups rotating all four methods. Total ranges and first-use setup are in the CSV. Parsing is excluded. FFT-only columns include packing, pooling and inversion. Whole ESS calls still recorded 16/32 D GC bytes per bulk/tail call across methods.

| Method | Bulk | Tail | Bulk FFT | Tail FFT |
|---|---:|---:|---:|---:|
| Original D | 12.70 | 10.33 | 2.05 | 4.08 |
| Paired dfft | 11.55 | 7.92 | 0.88 | 1.74 |
| FFTW Estimate | 11.15 | 7.10 | 0.43 | 0.84 |
| FFTW Measure | 11.08 | 6.99 | 0.36 | 0.69 |

First-use dfft workspace setup at this size took 0.52 ms versus 2.24 and 685.50 ms for FFTW. An earlier run had lower absolute times across methods. Do not compare across runs as though CPU load were controlled. [Lag sweep](results/lags.csv) on eight centered ramps alternates direct and paired calculations for nine measurements after one warmup. Direct won through eight lags at half=512 and sixteen at 1500 and 8192. The next tested counts (16 and 32 respectively) favored the full FFT. This measures sunk work for a fixed prefix. A real ESS estimator may stop after the next pair.

## Reproduction

Run from the package root. Windows DUB 1.42.0, Ubuntu DUB 1.36.0. Both LDC paths reported 1.43.0 with DMD frontend 2.113.0 and LLVM 22.1.8. Both DMD paths reported 2.114.0. DUB build/test and DIP1000 passed on both systems with both compilers. A separate path-dependency consumer and the two-worker immutable-plan smoke test passed on both with LDC. DMD generated Ddoc. Ubuntu ASan passed with leak detection disabled. Ubuntu GDC 16.2.0 also passed unit tests.

```powershell
$L = 'C:/Program Files/LDC 1.43/bin/ldc2.exe'
$D = 'C:/D/dmd2/windows/bin64/dmd.exe'
foreach ($dc in $L,$D) {
    & $dc --version
    dub build --skip-registry=all --compiler="$dc"
    dub test --skip-registry=all --compiler="$dc"
    & $dc -preview=dip1000 -unittest -Isource '-of=build/dip.exe' tests/main.d source/dfft.d
    ./build/dip.exe
}
& $L -Isource '-of=build/basic.exe' examples/basic.d source/dfft.d
./build/basic.exe
& $L -O3 -release -enable-inlining -mcpu=native -boundscheck=on -Isource '-of=build/speed.exe' benchmarks/speed.d source/dfft.d
./build/speed.exe
Push-Location build
& $D '-profile=gc' '-I../source' '-of=allocations.exe' ../source/dfft.d ../benchmarks/allocations.d
./allocations.exe
Get-Content profilegc.log
Pop-Location
```

```bash
L=/home/jhall/dlang/ldc2-1.43.0-linux-x86_64/bin/ldc2
D=/home/jhall/dlang/dmd-2.114.0/linux/bin64/dmd
for dc in "$L" "$D"; do
    "$dc" --version
    dub build --skip-registry=all --compiler="$dc"
    dub test --skip-registry=all --compiler="$dc"
done
flags=(-O3 -enable-inlining -mcpu=native -boundscheck=on -Isource)
"$L" "${flags[@]}" -release -of=build/speed benchmarks/speed.d source/dfft.d
/usr/bin/time -v taskset -c 2 build/speed
for t in roots lags; do
    "$L" "${flags[@]}" -preview=dip1000 -of=build/$t benchmarks/$t.d source/dfft.d
    taskset -c 2 build/$t
done
"$L" "${flags[@]}" -preview=dip1000 -unittest -d-version=Report -of=build/accuracy tests/main.d source/dfft.d
build/accuracy   # data rows, add the header from results/accuracy-linux.csv
"$L" -O1 -g -fsanitize=address -unittest -Isource -of=build/asan tests/main.d source/dfft.d
ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1 build/asan
G=/home/jhall/dlang/ce-gcc-16.2.0/bin/gdc
"$G" --version
"$G" -O2 -funittest -Isource tests/main.d source/dfft.d -o build/gdc-tests
LD_LIBRARY_PATH=/home/jhall/dlang/ce-gcc-16.2.0/lib64 build/gdc-tests
```

For the Windows accuracy and root probes use the same LDC flags with Windows paths and quoted output arguments. The recorded Windows root probe omitted DIP1000. Run [phobos_power.d](phobos_power.d) with the chosen compiler and `-run`.

## Optional Ubuntu experiments

See [licensing](../notes/licensing.md) before linking. No optional source or binary is bundled. Use the following revisions with GCC/G++ 13.3.0, C++17, single-threaded, no fast-math. [Build script](external.sh) specifies all flags. The retained FFTW 3.3.10-1ubuntu3 double runtime is deliberately reused for comparability. [Upstream](https://www.fftw.org/) reports 3.3.11. [Planning](https://www.fftw.org/fftw3_doc/Planner-Flags.html) can overwrite buffers, so fill after setup. FFTW transforms are unnormalized. The caller destroys each plan and releases separately aligned buffers. New arrays must respect [layout and alignment](https://www.fftw.org/fftw3_doc/New_002darray-Execute-Functions.html). Serialize planning and destruction, and use [concurrent execution](https://www.fftw.org/fftw3_doc/Thread-safety.html) with independent arrays. Separate float, double, long double and some quad builds have distinct symbols. The study compiles the retained dfftw3 file directly.

```bash
export L
export KISS=build/study/kiss2 POCKET=build/study/pocket EIGEN_D=../eigen-d
export STUDY=/mnt/c/Users/ss4jo/.codex/visualizations/2026/12/12/01a26ae5-73ee-7830-ab0b-f35f9bb894b8/fftw-study
bash benchmarks/external.sh
python3 benchmarks/posterior.py "$STUDY" "$L"
```

- [KissFFT 131.2.0](https://github.com/mborgerding/kissfft/tree/7bce4153c6bc8aba2db0e889e576f9d00505cbe1) `7bce4153c6bc8aba2db0e889e576f9d00505cbe1`. Default scalar is float. Use the double define above, without fixed-point, SIMD or OpenMP switches.
- [PocketFFT cpp](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d`. Its FFTPACK-derived code uses specialized small factors, phase reduction and Bluestein for large prime factors. DUCC tag ducc0_0_42_0 at `42ce8ab5c5d79e0e2fd9af4a09c2ea4693520e1b` was surveyed only.
- Eigen 5.0.1 `bc3b39870ecb690a623a3f49149a358b95c5781d` in `$EIGEN_D/.upstream/eigen`. Local eigen-d foundation `c91a60fe6854aba20c42fbb8879c0d2d9095691e` with uncommitted changes, FFT module SHA256 `9ee2ed74d7e9820f46cce4239f4edb2b9c43a36cd57fdcbc31f3350c536996f7`. Exact replay requires that working tree.
- Retained dfftw3/fftw3.d SHA256 `f5049f1620ec30f58db17d720391e17c93564e0a18b4b5bd046ca6ef99b2a673`. Upstream HEAD `057c00cb7c687c935775d74bfce7fdaf21d64bb1` was inspected separately. The replay uses sibling tail-review/{valid,simple}.txt from their R scripts (seeds 8297 and 1–20) and tail-ess/.dub/refs generated by rhat_reference.R (seed 781, special seed 10). It needs the original pairedfft.d, compare.d, purefft.d, externalfft.d and validate.d. Large fixtures remain external.

## Historical experiment

[comparison.csv](comparison.csv) records the historical CmdStanD posterior experiment. These are timings of the original ESS implementations, not the standalone dfft interface. The ESS implementation can skip reordering the intermediate bins before inversion. The standalone transforms return natural order.

Four chains on Ubuntu under WSL, Intel Core Ultra 7 258V, LDC 1.43.0, single-threaded FFTW 3.3.10. Each of five processes rotated the four implementations and took 13 timed calls after two warmup calls. The data came from the R posterior 1.5.0 reference fixtures. Parsing and column lookup were outside the timing.

- `D` transformed each real split chain separately. `paired` placed two splits into one complex input. The real part of the resulting autocorrelation sums their autocorrelations.
- `estimate` and `measure` used FFTW’s two planning modes with real transforms via [dfftw3](https://github.com/henrygouk/dfftw3).
- `ms`, `min` and `max` summarize the five process medians in milliseconds. `fft` times the pooled FFT calculation. A zero indicates the direct lag loop stopped early. `setup` records first-use transform setup, zero on reuse. `gc` is warm D GC bytes per call, excluding native allocations.

[phobos_power.d](phobos_power.d) reproduces the precision issue with the original Phobos implementation. For the shifted impulse the theoretical squared magnitude is one. DMD 2.114.0 and LDC 1.43.0 on Windows returned 0.99999996577145822.
