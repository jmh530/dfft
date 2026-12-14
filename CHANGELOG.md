# Changelog

## Unreleased

- Added `RealPlan!T.supports(n)` for power-of-two real transforms. With contracts enabled, real transforms now reject overlap between real samples and complex bins, scratch or caller-owned tables.
- Added allocation-free `requirements(n)` queries on all native plan types. Complex and real layouts support caller-owned tables, workspace and data, including stack storage. General plans now allocate their retained tables as one array and reject lengths that cannot fit that array. A one-sample GeneralRealPlan no longer needs scratch.
- Reordered power-of-two transforms in blocks of eight rows to improve locality without adding workspace.
- Combined adjacent power-of-two FFT stages, speeding up complex, packed real and Bluestein transforms on the tested host. Bin order, normalization and storage requirements are unchanged. Floating-point results can differ in the last bits.
- Fused pairs of binary stages in mixed-radix transforms without changing plan or scratch sizes.
- Added radix seven to mixed-radix transforms. Lengths such as 49 and 210 now need only one complex scratch element per sample.
- Reduced Bluestein scratch and table sizes by sharing the two outermost chirp offsets and allowing three equal power-of-two blocks. Existing larger workspaces remain valid.
- Added `GeneralRealPlan!T` and packed even-length execution in `rfft` and `irfft`. Recombination now avoids intermediate overflow for large finite pairs while preserving equal subnormal values.
- Extended `fft`, `inverseFft`, `rfft` and `irfft` to arbitrary positive lengths. Odd real spectra retain the final bin's imaginary component.
- Added `GeneralPlan!T` with reusable caller scratch, mixed-radix butterflies for factors 2, 3 and 5, and Bluestein convolution for other lengths. The original power-of-two plans retain their storage contracts.

## 0.1.0 (2026-12-13)

The first release supports one-dimensional transforms of positive power-of-two lengths. The backend interface and unordered operations are experimental.

- Generalized the extracted double-precision FFT to float and double complex plans. `FftPlan` and `Sample` remain double aliases.
- Added `fft`, `inverseFft`, `rfft` and `irfft`, separate packed real plans, and disjoint complex destinations.
- Added an optional unordered transform pair for pointwise spectral products. Fused the four-point butterfly and simplified bit reversal.
- Added independent numerical tests, DUB consumer examples, reproducible performance studies and a local double KissFFT backend experiment. The default package requires only Phobos.
- Documented ownership, scaling, downstream use, provenance and the provisional release boundary.
