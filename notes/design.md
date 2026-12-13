# Design review · 2026-12-13

## Why a separate package?

The target is a slice of scalar samples, one known length and a caller who may need guaranteed allocation-free execution. The core has no runtime planner, global cache, matrix representation, C binding or statistical estimator. The original CmdStanD extraction already had the most important kernel property for pooled autocovariance. Forward decimation in frequency (DIF) and inverse decimation in time (DIT) agree on a permuted intermediate spectrum. Applying the same permutation to both operands commutes with pointwise products. A frequency-selective mask still needs the correct bin order.

[Phobos](https://dlang.org/phobos/std_numeric.html) accepts ranges and destinations and its Fft class supports smaller sizes. The tested sources use a float sine table even with double output. [Precision issue #11190](https://github.com/dlang/phobos/issues/11190), [allocation issue #10798](https://github.com/dlang/phobos/issues/10798) and [PR #10799](https://github.com/dlang/phobos/pull/10799) were all open at inspection. The PR proposes a noncopyable struct with malloc or supplied storage behind the old class. Review discusses lifetime, attribute promises and confusing names. Avoid depending on a merge. Here setup deliberately uses GC storage, and caller-supplied execution scratch needs no lifetime beyond one call.

The DUB search for fft found [Dplug](https://github.com/AuburnSounds/Dplug/tree/master/fft/dplug/fft) (dplug:fft 16.5.6, in-place helpers, reusable power-of-two FFT and SIMD work, dependencies on core, dsp and intel-intrinsics), dfftw3 1.0.1, clfft 0.1.1, derelict-cufft 0.0.6 and client-web-algos 0.1.7. GPU bindings and audio frameworks serve different deployment needs. GitHub also surfaced small experiments such as [YINS-FFT-DLANG](https://github.com/kerdemdemir/YINS-FFT-DLANG) and finite-field FFTs. This survey establishes alternatives, not package-name availability.

## API and implementation choices

[NumPy](https://numpy.org/doc/stable/reference/routines.fft.html) and [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html) provide familiar one-off calls with sign and scaling conventions used here. SciPy also exposes workers, axes and norm options. Restricting this interface to a single axis and one scale makes composition predictable. There is no implicit float promotion. Full spectra use complex inputs with zero imaginary components. The real plan always returns half spectra. Explicit n on irfft distinguishes odd and even lengths that have the same bin count. Only complex plans support in-place execution. Real in-place conventions would require padded scalars, aliasing and extra safety rules.

The original double spelling survives as an alias. `ComplexPlan!float` and `RealPlan!float` separate precision from data layout. Exact D slices expose length and mutation, avoid instantiating kernels for each range and allow safe stack borrowing. A separate workspace object adds little for a single scratch slice. Nothing stores a borrowed pointer. Native copies and assignments share GC tables. A move transfers the descriptor, and a moved-from plan needs reinitialization. Concurrent callers can use an immutable plan and separate buffers as in [shared.d](../examples/shared.d). No special alignment beyond that of T and Complex!T is required. GC setup remains unsuitable for a completely heap-free application.

The private native kernel stores n/2 forward roots. It evaluates a quadrant in double, reflects the rest, fixes the axes and conjugates for inversion. A repeated multiplication experiment showed accumulated radial drift. Two adjacent radix-two stages collapse into one four-point butterfly with a quarter turn. The bit-reversal counter toggles a prefix using a trailing-zero count. The separate permutation handles natural order for ordinary operations. A copy followed by in-place computation keeps out-of-place code small. A fused gather or Stockham autosort might reduce traffic for some sizes, at the cost of a separate path or ping-pong buffer. Timings still show cache costs for large arrays.

For n=2m, pack adjacent samples into z[j]=x[2j]+i x[2j+1]. With Z its m-point transform, let A=Z[k] and B=conj(Z[m−k]) with indices modulo m. Then E=(A+B)/2 and iO=(A−B)/2. Store E+W O at k and conj(E−W O) at m−k, where W=exp(−2πik/n). Inversion conjugates the factor −iW. DC and Nyquist use the sum and difference of the two packed DC components. A normalized m-point inverse finishes the reconstruction. The pair reads precede writes, so the forward half buffer holds Z directly. The singleton bypasses packing.

## Backend experiment

[Eigen](https://libeigen.gitlab.io/eigen/docs-nightly/unsupported/group__FFT__Module.html) combines a configurable implementation type with default-selection macros for KISS, FFTW, MKL, PocketFFT and DUCC. Here each plan selects a concrete type. For example `ComplexPlan!(double, KissDouble)(97)` needs only [kiss.d](../benchmarks/kiss.d) and its matching C object. Multiple types coexist in the same binary. A DUB configuration forcing a global choice would obscure transitive dependencies. Runtime switching can wrap a finite set of plans at application level. Keep backend-specific factories or planning options there until there is another tested need.

A complex backend provides the following provisional contract.

- `static bool supports(size_t n) @safe pure nothrow @nogc` and `this(size_t n)`. Accept only representable lengths. Fail creation on setup errors.
- `enum inPlace` and `execute!inverse(const(Z)[] input, Z[] output) const`, with scoped slices, Z = Complex!T. Both sums are unscaled, negative sign forward, natural order. Preserve disjoint input. If inPlace is true support exact alias too.
- Optionally `unordered!inverse(Z[] buffer) const` with matched internal order. The facade supplies inverse normalization and exposes `hasUnordered`. Execution attributes follow the kernel. A C call has no implied purity or memory guarantees.
- The Kiss experiment queries storage twice for two direction-specific configurations. GC-owned double-aligned buffers avoid manual destruction. It intentionally omits in-place execution because KISS allocates a temporary and has no useful execution status for allocation failure. Generic radices can still allocate C scratch. It assumes the tested two-double ABI. Validate and constrain the ABI before distributing any adapter. It is outside the DUB package's compilation paths. RealPlan is native-only until an external real layout and scratch contract have been tested.

## Independent Eigen comparison

The local eigen-d FFT at foundation commit `c91a60fe6854aba20c42fbb8879c0d2d9095691e` is in a dirty tree. The [benchmark record](../benchmarks/README.md) pins its actual module. Its Eigen 5.0.1 translation recursively factors 4, 2 and odd divisors, specializes 2/3/4/5 and uses largest-factor scratch for general butterflies. It separately caches the most recent forward, inverse and real tables. Copies duplicate these buffers. Packed real work applies to multiples of four. Other lengths can use full-signal temporaries. It handles negative strides, aliases, expression evaluation, spectral resize with midpoint compensation, optional scaling, GC/native policies and pre-sized owning destinations. The local benchmark times fresh owning results. Our comparison uses distinct preallocated matrix owners instead. The differential driver compares Eigen and long-double sums under both policies, including resize fixtures. Its test strategy informed our independent oracle.

Keep that implementation as the compatibility reference. An optional eigen-d adapter could route contiguous power-of-two cases through dfft after reconciling allocator policy, empty/singleton rules, flag semantics, resizing, scratch and copying. Retain eigen-d fallbacks and its differential suite. Sharing performance data and mathematical tests is easier than sharing the implementation. No other checkout was changed.

## Applications and limits

- For eight centered splits of length h, pad each to a power of two n ≥ 2h−1. Pack two splits as real and imaginary parts, accumulate squared magnitudes of four unordered transforms and invert once. The real part sums individual linear autocorrelations. Divide by total retained observations for biased pooled autocovariance. The normalized inverse already removed n. Pairing cannot recover individual covariances from the pooled result.
- DPosterior uses 24 bytes per draw on x86-64 in McmcWorkspace. Preserve its offset centering, per-chain boundaries, dropped middle, ranks for bulk, inclusive indicators for quantile/tail, raw data for mean ESS, and MCSE's pooled standard deviation. Reuse centered scores. Provision an optional side workspace before entering @nogc code with a plan, one n-complex buffer and n real powers (32n bytes total for double including roots). Reuse sequentially across parameters of the same size and both tails. This costs additional capacity. Reinterpreting live ordered pairs as complex scratch would create aliasing risks. Direct sums still win when Geyer's pairs stop early. Recheck near-zero truncation decisions directly. No ESS rule belongs in the kernel.
- CmdStanD's Phobos-only policy and DStan's TinyStan storage can remain intact. For borrowed strided rows, gather just the selected parameter into the ranking or centering pass. Mir's covariance views and histogram accumulator distinguish borrowed storage from allocating factories. A future optional adapter could accept rank-one ndslices and gather non-unit strides into an existing buffer. Measure against the stride-eight benchmark before adding layout machinery.
- Cross-correlation uses X times conjugate(Y). Convolution uses X times Y. Pad to at least a+b−1 for linear filtering, probability mass convolution or gridded KDE. Otherwise the result wraps. Grid spacing, kernel centering, boundary bias and density normalization stay downstream. For a periodogram divide squared magnitude by the chosen window energy and sampling rate, double only interior one-sided bins and average segments for spectral estimates. Time-series lag normalization and detrending are application choices.

## General lengths after 0.1.0

The one-off functions dispatch automatically. The original fixed-storage plans keep their size restrictions so that callers can rely on the same allocation and unordered-bin guarantees. `GeneralPlan!T` takes explicit scratch instead. It is a native plan, independent of the experimental backend protocol. Both precisions use the following rules. Sizes count complex elements and exclude descriptors, output and the O(log n) recursion stack.

| n | Path | Retained | Complex scratch |
|---|---|---:|---:|
| Power of two | Existing DIF/DIT | floor(n/2) | 0 |
| Other products of 2, 3 and 5 | Mixed-radix DIT | n | n |
| Any remaining factor | Bluestein | n + m + m/2 | m |

Here m is the smallest power of two ≥ 2n−1. Real operations add n complex scratch values for Hermitian expansion or promotion to complex input. Only DC and an even-length Nyquist bin are necessarily real. Use `RealPlan` at powers of two for tighter memory bounds. Passing a longer scratch slice is allowed. Its contents need no initialization. All arrays passed to one operation must be disjoint.

The mixed path transforms residue classes modulo r recursively, then combines their corresponding bins with r-point butterflies. Twiddle exponents are scaled by the input stride. For r=3 and 5, conjugate root pairs share sums and differences. The separate destination lets the strided reads finish before writing the original signal. Recursion stops at one sample per child. Radix selection uses integer divisibility and never sends a large prime into a quadratic butterfly.

Bluestein uses 2jk = j² + k² − (j−k)². Multiply by exp(−πij²/n), convolve with the reflected positive chirp and multiply by the negative chirp again. Only the inner convolution is padded. Integer odd differences keep the phase index modulo 2n. The plan caches the permuted kernel spectrum scaled by 1/m to avoid amplifying intermediate values in the unnormalized convolution inverse. Both non-power paths invert by conjugation and a final 1/n factor. This does not guarantee overflow or underflow protection for every finite input.

The formulas are independently implemented in D. The separate [general-length study](../benchmarks/general.md) compares the strategies and checks output against PocketFFT.

## Further options

Rader needs primitive-root permutations and a useful factorization of p−1. Split radix, wider codelets, SIMD, tiled transposes, batching and multiple axes increase code and validation surface. Defer them until representative workloads justify separate paths. Zero padding changes frequency spacing and cannot replace an exact arbitrary-length DFT.
