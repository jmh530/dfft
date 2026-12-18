# Changelog

## Unreleased

- Native plan constructors now throw `FftException` for unsupported lengths. Use `FftRealPlan!T.tryCreate(n)` or `FftComplexPlan!T.tryCreate(n)` to check the status. `prepareFft` now throws for invalid specifications and short table storage. Replace zero-length plan checks with `tryPrepareFft!Owner(spec)` and check `result.status`.
- RC and custom allocator transforms now throw `FftException` for invalid arguments, and `make` transforms also throw it for short allocations. Replace empty-result checks with `tryRcRfft` or `tryMakeRfft` and compare `status` with `FftStatus.success`. All four transform directions have these variants. Exceptions from custom allocators still propagate.
- Native array transforms now throw `FftException` on runtime validation failures. Use `tryFft`, `tryIfft`, `tryRfft` and `tryIrfft` for a nonthrowing `FftResult` with `status` and `value`. These also accept contiguous Mir inputs through `dfft_mir`.
- Destination transforms now return `void` and throw `FftException` on invalid buffers. To handle failures without exceptions, replace boolean checks with an explicit comparison such as `plan.tryRfftInto(x, bins, work) == FftStatus.success`. The exception's `status` carries the same failure code.
- Specifications now check `initialize` and return a boolean. Replace `forward` and `inverse` with `fftInto` and `ifftInto` for complex samples or `rfftInto` and `irfftInto` for real samples. Pass tables first, then input, output and explicit scratch. Each operation also has a `try` variant.
- All prepared plans expose `spec` and `forwardScratchLength`. Complex plans with custom table owners also expose `hasUnordered`, `fftUnordered` and `ifftUnordered`.
- All four `dfft_mir` RC transforms now return `RCArray`, including prepared calls with Mir slice inputs. Use `bins.asSlice` for a Mir vector that shares ownership. Only use `bins[]` while an owner remains alive. The native module still builds with Phobos alone.
- Accept contiguous Mir vectors and `RCArray` directly in one-off and prepared transforms when both modules are imported. The `Into` functions also accept Mir destinations and workspace.
- Added fixed-array results for one-off and prepared transforms, including `irfft!N` and `plan.irfft!N` for a known real length. Pass slices to `fft`, `ifft` and `rfft` for dynamic results. `plan.irfft(bins)` still returns a dynamic array.
- Use `makeFft`, `makeIfft`, `makeRfft` and `makeIrfft` with a Phobos allocator. Choose reusable table storage separately with `prepareFft!Owner`.
- Consolidated the native plans into `FftComplexPlan!T` and `FftRealPlan!T`. Their `requirements(n)` queries return `FftComplexSpec!T` and `FftRealSpec!T`. Powers of two use radix two internally.
- Replaced `inverseFft` with `ifft`. Use `plan.fftInto(x, x, scratch)` for in-place complex execution or `plan.fftInto(x, bins, scratch)` for a separate result. All four transforms have one-off and prepared allocating and checked destination forms.
- For real data on a complex plan, use `realBins` and `realScratchLength`. Its `bins` now counts the full complex spectrum.
- Check `hasUnordered` before using `fftUnordered` and `ifftUnordered`. Moved custom kernel integration to the experimental `dfft_backend.BackendPlan` adapter.

## 0.2.0 (2026-12-14)

The one-off transforms now accept arbitrary positive lengths that fit the required storage. For repeated transforms, use the new general plans or supply your own tables and workspace. The original power-of-two plans retain their length and storage contracts. The backend interface and unordered operations remain experimental.

### API and storage

- Extended `fft`, `inverseFft`, `rfft` and `irfft` beyond powers of two. Odd real spectra retain the final bin's imaginary component.
- Added `GeneralPlan!T` and `GeneralRealPlan!T` with reusable caller scratch. Even-length real transforms use a half-length complex transform.
- Added `RealPlan!T.supports(n)` for power-of-two real transforms. With contracts enabled, real transforms now reject overlap between real samples and complex bins, scratch or caller-owned tables.
- Added allocation-free `requirements(n)` queries on all native plan types. Complex and real layouts support caller-owned tables, workspace and data, including stack storage. General plans allocate their retained tables as one array and reject lengths that cannot fit that array. A one-sample `GeneralRealPlan` needs no scratch.

### Algorithms and accuracy

- Added mixed-radix transforms for lengths with prime factors drawn from 2, 3, 5 and 7. Other non-power-of-two lengths use Bluestein convolution.
- Improved real spectrum recombination to avoid intermediate overflow for large finite pairs while preserving equal subnormal values.
- Reordered power-of-two transforms in blocks of eight rows to improve locality without adding workspace.
- Combined adjacent power-of-two FFT stages, speeding up complex, packed real and Bluestein transforms on the tested host. Bin order, normalization and storage requirements are unchanged. Floating-point results can differ in the last bits.
- Fused pairs of binary stages in mixed-radix transforms without changing plan or scratch sizes.
- Reduced Bluestein scratch and table sizes by sharing the two outermost chirp offsets and allowing three equal power-of-two blocks.

### Validation

- Added a [regression runner](tests/run.d) for unit tests, allocation checks, all examples and direct DFT comparisons for lengths 1 through 513.

## 0.1.0 (2026-12-13)

The first release supports one-dimensional transforms of positive power-of-two lengths. The backend interface and unordered operations are experimental.

- Generalized the extracted double-precision FFT to float and double complex plans. `FftPlan` and `Sample` remain double aliases.
- Added `fft`, `inverseFft`, `rfft` and `irfft`, separate packed real plans, and disjoint complex destinations.
- Added an optional unordered transform pair for pointwise spectral products. Fused the four-point butterfly and simplified bit reversal.
- Added independent numerical tests, DUB consumer examples, reproducible performance studies and a local double KissFFT backend experiment. The default package requires only Phobos.
- Documented ownership, scaling, downstream use, provenance and the provisional release boundary.
