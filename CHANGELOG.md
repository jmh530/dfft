# Changelog

## 0.4.0 (2026-12-23)

This release brings the optional modules into the `dfft` package and adds a compile-time check for discarded status codes. The FFT algorithms are unchanged.

### Highlights

- Browse the [documentation site](https://jmh530.github.io/dfft/) for guides, API reference tables and examples. The site tracks `master`. You can also [build the documentation locally](site/README.md) from a release checkout.
- Import `dfft.mir` for Mir buffers and results or `dfft.backend` for the low-level backend adapter. Native transforms still need only `import dfft;`.
- The compiler now catches discarded `FftStatus` values, just as it does for `FftResult`. See [error handling](docs/errors.md) for examples.

### Migrating from v0.3.0

The optional modules now belong to the `dfft` package. Update imports and qualified names using the table below. The old module names have been removed.

| Use | v0.3.0 | v0.4.0 |
| --- | --- | --- |
| Native transforms | `import dfft;` | `import dfft;` |
| Mir buffers and results | `import dfft_mir;` | `import dfft.mir;` |
| Low-level backend adapter | `import dfft_backend;` | `import dfft.backend;` |

For Mir transforms, keep `import dfft;` alongside `import dfft.mir;`. Applications that select a kernel through `FftRealPlan` or `FftComplexPlan` still need only `import dfft;`.

If you list source files explicitly, replace `source/dfft.d`, `source/dfft_mir.d` and `source/dfft_backend.d` with `source/dfft/package.d`, `source/dfft/mir.d` and `source/dfft/backend.d`, respectively. Keep `source/` as the import directory. Native transforms still work with the single file `source/dfft/package.d` and Phobos.

The compiler now rejects calls that discard an `FftStatus`. If you previously called `plan.tryRfftInto(x, bins, scratch)` without checking the result, compare it with `FftStatus.success` before using `bins`, or use `plan.rfftInto(x, bins, scratch)` to throw on failure.

## 0.3.0 (2026-12-19)

This release replaces the separate power-of-two and general plans with two plans. Choose one based on your data. If you process a stream of real signals, create `FftRealPlan!double(n)` once and reuse it for each frame. Use `FftComplexPlan!double(n)` when you also need complex transforms.

**Upgrading from v0.2.0 requires code changes for plan users.** The [migration guide](#migrating-from-v020) covers renamed methods, changes to bin counts and fixed-array results, and error handling.

### Highlights

- Use D's `real` type for real and complex transforms, including Mir buffers and compatible external kernels. [Check your compiler and target](docs/usage.md#choose-a-precision) for extra precision. `Sample` remains an alias for `Complex!double`.
- Reuse a plan whether you want a new array on each call or prefer to [supply your own buffers](docs/storage.md).
- Choose between exceptions and [explicit status checks](docs/errors.md). With caller-supplied workspace, native `try` transforms can run in `nothrow @nogc` code.
- Use [Mir slices and reference-counted results](docs/mir.md) without adding Mir to applications that only use the native API.
- Select an [external FFT kernel](docs/backends.md) for either plan. Natural-order transforms are supported. Unordered transforms remain experimental.

The [usage guide](docs/usage.md) compares the available calls and shows three ways to transform the same signal.

### Migrating from v0.2.0

If you're upgrading directly to v0.4.0, follow this guide first, then check the [module renames and status handling changes](#migrating-from-v030). The examples below use the module names from v0.3.0.

Choose `FftRealPlan!T` for real samples or `FftComplexPlan!T` for complex samples. Both plans select the algorithm from the transform length, including powers of two.

Two changes can affect existing code even after it compiles.

- **Check the bin count.** For eight samples, `GeneralPlan!double(8).bins` used to return 5. Its replacement, `FftComplexPlan!double(8).bins`, returns 8. Use `plan.realBins` for the five bins of a real transform.
- **Check the result type.** Passing a fixed array now returns a fixed array for `fft`, `ifft` and `rfft`. With `double[8] x`, `rfft(x)` returns `Sample[5]`. Use `rfft(x[])` to keep the previous `Sample[]` result. For the inverse, `irfft(bins, 8)` still returns `double[]`. Use `irfft!8(bins)` with fixed bins for a `double[8]` result.

#### Rename types and functions

| v0.2.0 | Replacement |
| --- | --- |
| `FftPlan` | `FftComplexPlan!double` |
| `ComplexPlan!T`, `GeneralPlan!T` | `FftComplexPlan!T` |
| `RealPlan!T`, `GeneralRealPlan!T` | `FftRealPlan!T` |
| `ComplexLayout!T` | `FftComplexSpec!T` |
| `RealLayout!T` | `FftRealSpec!T` |
| `ComplexPlan!(T, Backend)` | `FftComplexPlan!(T, Backend)` for the new API or `dfft_backend.BackendPlan!(T, Backend)` for the original method names |
| `inverseFft(bins)` | `ifft(bins)` |

#### Update plan and layout calls

- Replace `forward` and `inverse` with `fftInto` and `ifftInto` for complex data or `rfftInto` and `irfftInto` for real data. For an in-place complex transform, pass the same buffer twice, as in `plan.fftInto(x, x, scratch)`.
- For real data on a complex plan, replace `forwardReal` and `inverseReal` with `rfftInto` and `irfftInto`. Use `realBins` and `realScratchLength`. The complex plan's `bins` counts the full spectrum.
- For caller-owned tables, check the boolean returned by `spec.initialize(tables)`. Pass tables first, then input, output and explicit scratch, as in `spec.fftInto(tables, x, x, null)` when no scratch is needed.
- For native unordered transforms, check `plan.hasUnordered` and replace `forwardUnordered` and `inverseUnordered` with `fftUnordered` and `ifftUnordered`. Both return `false` without writing on unsupported plans or incorrect buffer lengths. The lower-level external backend adapter retains the previous method names.
- External kernels must return `void` from both directions of `execute` and any optional `unordered` methods. Wrap foreign status codes and throw on failure. Previous adapters could silently discard a return code.

#### Handle validation failures

Native plan constructors and ordinary native transforms throw `FftException` on validation failure. Its `status` field carries the same code returned by the corresponding `try` call. Destination calls return `void` on success. In nonthrowing code, check the status directly, as in `plan.tryRfftInto(x, bins, work) == FftStatus.success`.

See [error handling and result ownership](docs/errors.md) for examples.

### New APIs

- Both `FftComplexPlan!(T, Backend)` and `FftRealPlan!(T, Backend)` support the [external complex kernel interface](docs/backends.md) for prepared transforms in natural order. Check `Plan.inPlace` before overwriting complex input. The real adapter uses full-length complex transforms. The experimental KissFFT and PocketFFT adapters used for testing are separate from this release.
- Use `FftRealPlan!T.tryCreate(n)` or `FftComplexPlan!T.tryCreate(n)` for plan construction and `tryFft`, `tryIfft`, `tryRfft` or `tryIrfft` for array results. Each returns an `FftResult`. Check `result.status == FftStatus.success` before using `result.value`.
- Reuse initialized coefficients with prepared allocating transforms. Fixed-array inputs follow the same rules as one-off calls. Use `plan.irfft!N(bins)` for a fixed real result or `plan.irfft(bins)` for a dynamic array.
- Use `prepareFft!Owner(spec)` or `tryPrepareFft!Owner(spec)` to choose coefficient storage. All native prepared plans expose `spec` and `forwardScratchLength`. The throwing form reports invalid specifications or short storage with `FftException`. Both forms propagate owner exceptions.
- Allocate results with a Phobos allocator using `makeFft`, `makeIfft`, `makeRfft` or `makeIrfft`. Use the corresponding `tryMake` variants to check validation and short allocation failures by status. Allocator exceptions propagate through both forms.
- Import `dfft_mir` alongside `dfft` to use contiguous Mir vectors and `RCArray` as inputs, destinations or workspace. The optional `rcFft`, `rcIfft`, `rcRfft` and `rcIrfft` calls return an `RCArray` and have matching `tryRc` variants. Use `bins.asSlice` to share ownership. Keep an owner alive while using `bins[]`. The native module still builds with Phobos alone.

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
