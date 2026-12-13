# Changelog

## 0.1.0 (2026-12-13)

The first release supports one-dimensional transforms of positive power-of-two lengths. The backend interface and unordered operations are experimental.

- Generalized the extracted double-precision FFT to float and double complex plans. `FftPlan` and `Sample` remain double aliases.
- Added `fft`, `inverseFft`, `rfft` and `irfft`, separate packed real plans, and disjoint complex destinations.
- Added an optional unordered transform pair for pointwise spectral products. Fused the four-point butterfly and simplified bit reversal.
- Added independent numerical tests, DUB consumer examples, reproducible performance studies and a local double KissFFT backend experiment. The default package requires only Phobos.
- Documented ownership, scaling, downstream use, provenance and the provisional release boundary.
