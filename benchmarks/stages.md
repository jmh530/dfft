# Fusing power-of-two stages

[Windows batches](results/stages-win.csv) · [Ubuntu batches](results/stages-linux.csv) · [PocketFFT errors](results/stages-pocket.csv) · [Driver](stages.d)

The kernel at `7c00c19` fused just the final four-point transform. The new loop combines each remaining pair of stages in one pass over the buffer. For odd log₂ n, one binary stage operates on groups of eight. The inverse visits these stages in reverse. With w = exp(−2πij/span) and v = w², the four output groups carry residues 0, 2, 1 and 3. Their rotations are 1, v, w and w·v. This keeps the binary bit reversal used by both ordinary transforms and convolution.

The first prototype multiplied both odd differences by w before combining them. On Ubuntu, float forward at 1,024 rose from 7.11 to 14.05 µs. Disassembly showed scalar stores followed by a combined reload from the stack inside the butterfly. The retained version combines the differences with a quarter turn before applying w. It avoids the observed regression. This changes rounding and the range of intermediate values. Allow headroom for unscaled sums as before.

## Paired measurements

Each cell is the median of current/previous time ratios, giving each length and precision equal weight. Lower is faster. The first two operations and setup include 4,093 and 65,537 in addition to 256, 512, 1,024, 8,192, 16,384 and 65,536. The others cover only those six powers of two.

| Operation | Windows | Ubuntu |
|---|---:|---:|
| Complex forward | 0.802 | 0.854 |
| Complex inverse | 0.744 | 0.806 |
| Unordered forward + inverse | 0.723 | 0.819 |
| Packed real forward | 0.846 | 0.901 |
| Packed real inverse | 0.787 | 0.840 |
| Bit reversal alone | 1.002 | 1.010 |
| GeneralPlan construction | 0.995 | 0.998 |

For double at 16,384, forward medians fell from 246 to 210 µs on Windows and 243 to 210 µs on Ubuntu. Bit reversal alone took about 67 and 71 µs respectively. The unordered pair fell from 398 to 289 µs and 375 to 277 µs. At 65,537, double forward fell from 4.60 to 3.13 ms and 4.05 to 2.74 ms. The Bluestein setup itself uses a forward transform. At this size it fell from 4.49 to 3.73 ms and 3.96 to 3.00 ms.

All measured warm transform medians improved. The unchanged permutation varied by up to 8%, and some transform ranges overlap. These are single-process runs on one host with variable clock speed. Compare adjacent rows within each CSV. Absolute times from older studies can differ substantially.

Native power-of-two plans still retain n/2 complex roots and need no complex scratch. Packed real plans here retain n/2 complex elements in total and need zero forward and n/2 inverse scratch. Bluestein retains n + 3m/2 and needs m scratch, where m is 8,192 or 131,072 here. Every timed warm batch recorded zero D GC bytes.

## Validation and reproduction

The driver uses LCG seed 4729 and a periodic imaginary component. Ubuntu compared every forward bin with double PocketFFT using the same rounded inputs. Relative L2 differences were below 2.97e−7 for float and 1.11e−15 for double. Both builds check inversion. The unit suite also checks independent forward and inverse sums, real endpoints, shifted impulses, pooled autocovariance and direct circular convolution of two distinct complex sequences.

Windows and Ubuntu passed DUB and DIP1000 tests with DMD 2.114.0 and LDC 1.43.0, plus optimized LDC accuracy tests. The Windows DMD allocation profile for 100 repeated calls showed only setup and one-off allocation sites. The independent Ubuntu double KissFFT check passed.

With heap buffers in the new convolution test, Ubuntu LDC AddressSanitizer failed in the existing endpoint test with stack-use-after-return detection enabled. The convolution test now reuses fixed stack buffers. The full suite passed at -O1 once with that option off and twice with it on. The [existing sanitizer caveat](four.md#addresssanitizer-and-plan-lifetime) still applies.

Use the [main study's host and compiler paths](README.md) for LDC 1.43.0. Run at the repository root. The wrapper exposes the private bit reversal only in the benchmark copies. Each operation alternates implementation order, discards one warmup and records eleven batches. Each batch runs max(2, floor(131072/n)) calls or max(1, floor(4096/n)) constructions. Complex calls include a copy into the destination, unordered pairs include one reset and real calls use separate preallocated buffers. The CSV reports nanoseconds per call, maximum batch-average D GC bytes and a combined checksum.

```powershell
$b = 'build/stages-study'
New-Item -ItemType Directory -Force $b | Out-Null
(git show 7c00c19:source/dfft.d) -replace '^module dfft;', 'module previous;' | Set-Content $b/previous.d
(Get-Content source/dfft.d) -replace '^module dfft;', 'module current;' | Set-Content $b/current.d
foreach ($file in 'previous','current') {
 Add-Content "$b/$file.d" 'void permute(T)(Complex!T[] x) { Radix2!T.reorder(x); }'
}
& $L -O3 -release -enable-inlining -mcpu=native -boundscheck=on "-I$b" "-of=$b/stages.exe" benchmarks/stages.d $b/current.d $b/previous.d
& "$b/stages.exe"
```

```bash
b=build/stages-study
mkdir -p "$b"
git show 7c00c19:source/dfft.d | sed 's/^module dfft;/module previous;/' > "$b/previous.d"
sed 's/^module dfft;/module current;/' source/dfft.d > "$b/current.d"
for file in previous current; do
    echo 'void permute(T)(Complex!T[] x) { Radix2!T.reorder(x); }' >> "$b/$file.d"
done
flags=(-O3 -release -enable-inlining -mcpu=native -boundscheck=on -I$b)
files=(benchmarks/stages.d $b/current.d $b/previous.d)
"$L" "${flags[@]}" -of=$b/stages "${files[@]}"
taskset -c 2 $b/stages
# Optional oracle using the checkouts pinned in README.md
g++ -O3 -march=native -std=c++17 -DNDEBUG -DPOCKETFFT_CACHE_SIZE=8 \
    -I../eigen-d/.upstream/eigen -Ibuild/study/pocket -c benchmarks/reference.cpp -o $b/reference.o
"$L" "${flags[@]}" -d-version=External -of=$b/check "${files[@]}" $b/reference.o -L-lstdc++
$b/check
```

## Posterior replay after stage fusion

The [Ubuntu replay](results/stages-posterior.csv) checked 1,770 tail ESS cases including three expected NaNs. Maximum finite relative error was 1.12e−12 rounded up. All 20 simple cases passed. Seed 10 gave 2740.077320512184 against 2740.07732051284, a relative difference of 2.40e−13 rounded up.

For four persistent chains of 16,384 draws, the paired dfft median was 11.20 ms for bulk ESS and 8.75 ms for tail ESS. FFTW Estimate took 10.91 and 8.14 ms. The respective autocovariance kernels alone took 0.70 and 1.63 ms with dfft versus 0.44 and 0.94 ms with Estimate. The whole calculations recorded 16 and 32 D GC bytes respectively. These figures include the downstream implementation and its adaptive crossover. See the [original comparison](README.md) for the workload and external prerequisites.

The original tail-ess checkout was no longer available. The driver now accepts an optional third argument pointing at the corresponding R fixtures. Set STUDY and L as in the [Ubuntu experiments](README.md#optional-ubuntu-experiments), then run

```bash
python3 benchmarks/posterior.py "$STUDY" "$L" "$STUDY/../mean-mcse/.dub/refs"
```
