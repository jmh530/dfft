# Blocked bit reversal

[Windows](results/reorder-win.csv) · [Ubuntu](results/reorder-linux.csv) · [PocketFFT](results/reorder-pocket.csv) · [Paired driver](stages.d)

Ordinary power-of-two transforms use a separate permutation. The previous pass walked one side of each swap sequentially and accessed the other side in bit-reversed order. Large buffers made this pass expensive. At 65,536 complex double samples it took 271 µs in isolation on Windows, compared with 621 µs for a complete forward transform including the input copy.

## Indexing

Write R for reversal of a fixed-width bit field. For n ≥ 64, split the index into three high bits, the middle bits and three low bits. Then

```text
R( R(a) | i | b ) = R(b) | R(i) | a
```

The vertical bars denote concatenation. As a and b run from 0 through 7 this exchanges two 8×8 blocks, transposing them. Skip i > R(i) to process each pair once. When i equals R(i), swap only a < b. The middle field can be empty at 64. The carry rule from the original pass advances the reversed middle index in units of eight. For n < 64 use the original pass directly.

The inner loop is unrolled. The outer row loop keeps the code smaller than spelling out 64 swaps. Exploratory comparisons of widths 2, 4 and 8 favored eight for large arrays on this host. The final version uses an eight-byte static lookup table, no per-plan storage and no extra scratch. The unordered path and Bluestein convolutions skip this permutation.

## Execution

The following ratios compare median times with `de1d653`. Each column takes the median of the 12 ratios across both precisions and six lengths from 16,384 to 1,048,576. Lower is faster.

| Operation | Windows | Ubuntu |
|---|---:|---:|
| Bit reversal | 0.276 | 0.214 |
| Complex forward | 0.755 | 0.712 |
| Complex inverse | 0.737 | 0.748 |
| Packed real forward | 0.769 | 0.767 |
| Packed real inverse | 0.798 | 0.805 |
| Unordered pair (control) | 1.003 | 1.002 |

At 65,536, double permutation time fell to 40 µs on Windows and from 224 to 41 µs on Ubuntu. Complete forward time fell to 390 µs on Windows and from 597 to 395 µs on Ubuntu. At 1,048,576 the corresponding forward times were 28.59 → 21.59 ms and 26.23 → 22.92 ms.

All measured complex and real transform medians improved at lengths above 128. At 128, packed double inverse went from 210 to 221 ns on Ubuntu, and the unchanged unordered pair varied by up to 8% across the study. These measurements on one host have overlapping ranges for some cases. They do not establish a universal crossover. Warm execution allocated zero D GC bytes throughout.

## Validation

The unit test checks each destination against explicit bit-by-bit reversal at every power of two through 32,768. Both platforms passed DUB and DIP1000 tests with LDC 1.43.0 and DMD 2.114.0. Optimized LDC accuracy reports matched the previous revision on each platform. Ubuntu LDC AddressSanitizer passed at -O1 with leak detection disabled.

At all 13 benchmark lengths, both precisions matched the original permutation and forward spectrum exactly. Applying the permutation twice recovered the input. Maximum relative L2 differences from double PocketFFT across all forward bins were below 1.75e−7 for float and 4.89e−16 for double.

## Reproduction

Follow the [stage comparison](stages.md#validation-and-reproduction) on the same host with these changes.

- Generate the previous module from `de1d653:source/dfft.d`. Use a fresh build directory.
- Add `-d-version=Permutation` to both LDC builds including the optional `-d-version=External` comparison.
- The driver selects 32, 64, 128, 256, 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, 131,072, 262,144 and 1,048,576. It alternates implementations over one warmup and eleven measured batches.

## Ubuntu external comparison

[Full results and ranges](results/reorder-external.csv). Medians in µs for warm double complex forward transforms from one slice into another. The updated [speed driver](speed.d) includes a GeneralPlan with preallocated scratch for the four non-power lengths, including the input copy. The other dfft rows use ComplexPlan. The dash means the Phobos trial was skipped.

| n | dfft | Phobos | KissFFT | Eigen | eigen-d | PocketFFT | FFTW Estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 97 | 1.20 | — | 7.18 | 8.92 | 9.62 | 3.96 | 1.42 |
| 240 | 1.11 | — | 0.93 | 0.90 | 1.21 | 0.81 | 0.25 |
| 343 | 1.68 | — | 5.00 | 9.62 | 6.60 | 1.21 | 0.61 |
| 1024 | 4.09 | 18.38 | 3.73 | 6.60 | 5.92 | 4.84 | 1.24 |
| 3000 | 21.22 | — | 14.84 | 16.51 | 22.25 | 12.59 | 6.61 |
| 4096 | 19.17 | 85.51 | 16.79 | 27.81 | 27.62 | 18.52 | 8.02 |
| 16384 | 93.55 | 349.89 | 84.11 | 134.21 | 142.49 | 155.93 | 55.94 |
| 262144 | 2607.50 | 7649.25 | 3480.85 | 3932.35 | 4530.70 | 3175.55 | 2338.00 |

FFTW Estimate led most lengths. At 97 dfft used a preplanned Bluestein convolution and had the lowest median here. At 343 the dedicated radix-seven path beat generic KISS butterflies, while FFTW and PocketFFT remained faster. The large power-of-two improvement brings dfft closer to FFTW at 262,144. At 1,024 FFTW still took about one-third of dfft’s time. Comparisons apply to this machine and benchmark mix.

Use the [optional Ubuntu commands and pinned dependencies](README.md#optional-ubuntu-experiments) through `bash benchmarks/external.sh`. The recorded run redirected build outputs to a fresh ignored directory. The [comparison methodology](README.md#external-comparison) still applies. The reference for non-power lengths is PocketFFT. Power-of-two rows use dfft for relative errors, with an independent PocketFFT check above. Preserve the [private benchmark boundary](../notes/licensing.md).
