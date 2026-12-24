# Choosing a dfft transform

[Back to dfft](../README.md) · [Worked example](#one-signal-three-ways) · [Function lookup](#function-lookup) · [Workspace sizes](#workspace-sizes)

If you have a real signal and want to see its frequency content, start with `auto bins = rfft(samples);`. Keep the sample count if you want to recover the signal. When you start processing many signals of the same length, create a plan once.

## FFT terminology

| Term | Meaning |
| --- | --- |
| Sample | One value of the input signal, such as a voltage reading. |
| Bin | One complex value in the spectrum. Its magnitude and phase describe a frequency component. |
| DC component | The zero-frequency bin, `bins[0]`. For a real signal, its real part is the sum of the samples. Divide by the sample count to get the mean. |
| Plan | An object you can reuse to transform signals of the same length. |
| Coefficient tables | Values calculated during setup and reused by the FFT. |
| Scratch | Temporary storage that a transform may overwrite on each call. |
| Workspace | The space you supply for a computation. For a one-off native transform it holds tables and scratch. A native plan already owns the tables, so you supply only scratch. |

## Which approach fits my application?

The table uses real samples `x`. Follow a link for a working example.

| I want to… | Start with | What changes |
| --- | --- | --- |
| [Transform one signal](../examples/basic.d) | `rfft(x)` | dfft handles setup and returns the bins. |
| [Keep the result size fixed](../examples/results.d) | `rfft(x)` with `double[8] x` | The result is a `Sample[5]`. Pass `x[]` for a dynamic array instead. |
| [Process successive frames](#one-signal-three-ways) | `plan.rfft(x)` | The plan reuses its coefficients. Each call returns a result. |
| [Reuse the output buffer](errors.md#write-into-an-existing-buffer) | `plan.rfftInto(x, bins)` | You supply the output. dfft can allocate temporary storage. |
| [Avoid allocation in the loop](../examples/periodogram.d) | `plan.tryRfftInto(x, bins, scratch)` | Supply both buffers to a native plan and check the status. |
| [Control storage during setup too](storage.md) | `spec.tryRfftInto(tables, x, bins, scratch)` | You initialize and retain the coefficient tables. |
| [Use a Phobos allocator](errors.md#check-a-custom-allocation) | `makeRfft(allocator, x)` | Dispose of the result with the same allocator. |
| [Share a result by reference counting](mir.md) | `rcRfft(x)` | The result is a Mir `RCArray`. |
| [Use another FFT library](../examples/backend.d) | `FftRealPlan!(double, Kernel)(n)` | Supply a dedicated real kernel or reuse a complex kernel for real transforms. |

## Choose a precision

Start with `double` for general use. The **kind of signal** determines whether you use `rfft` or `fft`. The **scalar type** determines the precision of each sample component. For instance, `FftRealPlan!double` takes a real-valued signal stored as doubles, while `FftComplexPlan!real` takes complex samples with two `real` components each.

| Scalar type | Complex bins and scratch | When to use it |
| --- | --- | --- |
| `float` | `Complex!float` | Single precision is sufficient and you want smaller buffers. |
| `double` | `Complex!double` (also called `Sample`) | You want double precision across platforms. |
| `real` | `Complex!real` | Your target offers extra precision and the calculation benefits from it. |

Check `real.mant_dig > double.mant_dig` to see whether `real` has more precision on your compiler and target. On x86-64 we measured 64 significand bits with DMD 2.114.0 on Windows and Ubuntu and with LDC 1.43.0 on Ubuntu. Windows LDC 1.43.0 gave 53 bits, the same as `double`. Extended precision can cost considerably more time and memory.

This example keeps the signal, bins and reconstructed samples at the same precision. The `L` suffix makes each fractional literal a `real` from the start.

```d
import dfft;
import std.complex : Complex;
import std.math : abs;

void main() @safe
{
    real[4] x = [0.1L, 0.2L, 0.3L, 0.4L];
    auto plan = FftRealPlan!real(x.length);
    auto bins = plan.rfft(x);
    static assert(is(typeof(bins) == Complex!real[3]));
    auto back = plan.irfft!4(bins);
    foreach (i, value; back)
        assert(abs(value - x[i]) < 8 * real.epsilon);
}
```

## Choose the direction and data type

Import `dfft` for the native API and `std.complex : Complex` when you need to name the complex type explicitly. If you also import `std.numeric`, qualify calls such as `dfft.fft(x)`.

For a positive sample count `n`, the real spectrum has `m = n / 2 + 1` bins using integer division.

| Operation | Call | Input | Result |
| --- | --- | --- | --- |
| Real signal to spectrum | `rfft(x)` | n real samples | m complex bins |
| Spectrum to real signal | `irfft(bins, n)` | m complex bins | n real samples |
| Complex signal to spectrum | `fft(z)` | n complex samples | n complex bins |
| Spectrum to complex signal | `ifft(bins)` | n complex bins | n complex samples |

The forward transform uses exp(−2πijk/n) and puts the sum of the samples in bin zero (DC). The inverse uses the opposite sign and divides by `n`. For a real signal the negative frequencies follow by conjugation. The real inverse ignores the imaginary part of the DC bin.

**Why does `irfft` need the length?** Eight and nine samples both produce five bins. For eight samples the last bin is the Nyquist frequency and its imaginary part is ignored. For nine samples that imaginary part matters. A plan remembers the original length. An `irfftInto` call takes it from the output buffer.

## One signal, three ways

This program computes the same spectrum three times. The samples add up to 15, so the first bin should be 15 each time.

```d
import dfft;
import std.math : isClose;

int main() @safe
{
    double[5] x = [1, 2, 3, 4, 5];

    // One signal. The slice requests a dynamic result.
    auto once = rfft(x[]);

    // Many signals of the same length. Keep the plan.
    auto plan = FftRealPlan!double(x.length);
    auto planned = plan.rfft(x[]);

    // Reuse the output and scratch buffers as well.
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    double[5] restored;
    if (plan.tryRfftInto(x, bins, scratch) != FftStatus.success) return 1;
    if (plan.tryIrfftInto(bins, restored, scratch) != FftStatus.success) return 1;

    foreach (spectrum; [once, planned, bins])
        assert(isClose(spectrum[0].re, 15.0, 1e-12, 1e-12));
    foreach (i, value; restored)
        assert(isClose(value, x[i], 1e-12, 1e-12));
    return 0;
}
```

For a stream of frames, put just the two `try` calls in the processing loop. Consume the bins before the next forward call overwrites them. If you only need the spectrum, omit the inverse and size scratch with `plan.forwardScratchLength`.

## What does each plan support?

| Capability | One-off call | Real plan | Complex plan |
| --- | --- | --- | --- |
| Real forward and inverse | Yes | Yes | Yes |
| Complex forward and inverse | Yes | No | Yes |
| Reuse coefficients | No | Yes | Yes |
| Supply output and workspace | Yes | Yes | Yes |
| Choose an external kernel | No | Yes | Yes |
| Experimental unordered pair | No | No | Check `plan.hasUnordered` |

Choose `FftRealPlan!T(n)` for real signals. For even lengths the native real plan packs pairs of samples into a half-length complex FFT. Choose `FftComplexPlan!T(n)` if you need complex transforms or want one plan for both kinds of data. On a complex plan, `bins` counts the full spectrum and `realBins` counts the real signal's spectrum.

For an in-place complex transform, pass the same buffer twice, as in `plan.fftInto(z, z, scratch)`. With an external complex plan, check `plan.inPlace` first. Keep all other buffers disjoint. Partial overlap is invalid.

### Experimental unordered transforms

For convolution, you can multiply corresponding bins without looking up their frequencies. If `plan.hasUnordered` is true, use `plan.fftUnordered(buffer)` and `plan.ifftUnordered(buffer)` as a pair on the same plan. Both return `false` without writing for unsupported lengths or an incorrect buffer size. Use ordinary transforms for plotting or saving spectra. Never mix unordered and ordinary bins.

## How dfft chooses an algorithm

The native implementation selects an algorithm from the complex transform length. It never pads or crops your input signal. For even real signals, the native real plan and one-off functions first pack pairs of samples into a complex signal of half the length.

| Complex transform length | Algorithm |
| --- | --- |
| Power of two | Radix 2 |
| Other lengths with prime factors drawn from 2, 3, 5 and 7 | Mixed radix |
| All other lengths | Bluestein's algorithm |

## Function lookup

Choose a column for the transform and a row for the result. Each cell gives the ordinary function followed by its status-returning equivalent.

| Result | Complex forward | Complex inverse | Real forward | Real inverse |
| --- | --- | --- | --- | --- |
| Native array | `fft` / `tryFft` | `ifft` / `tryIfft` | `rfft` / `tryRfft` | `irfft` / `tryIrfft` |
| Existing buffer | `fftInto` / `tryFftInto` | `ifftInto` / `tryIfftInto` | `rfftInto` / `tryRfftInto` | `irfftInto` / `tryIrfftInto` |
| Phobos allocator | `makeFft` / `tryMakeFft` | `makeIfft` / `tryMakeIfft` | `makeRfft` / `tryMakeRfft` | `makeIrfft` / `tryMakeIrfft` |
| Mir owner | `rcFft` / `tryRcFft` | `rcIfft` / `tryRcIfft` | `rcRfft` / `tryRcRfft` | `rcIrfft` / `tryRcIrfft` |

Use the same names with a plan. For example, `makeIrfft(allocator, bins, n)` becomes `plan.makeIrfft(allocator, bins)`. Import both `dfft` and `dfft.mir` for Mir buffers or results. A Mir input alone does not select a reference-counted result.

**Fixed arrays.** With `double[8] x`, `auto bins = rfft(x);` produces a `Sample[5]`. Use `irfft!8(bins)` or `plan.irfft!8(bins)` for a `double[8]` result. Fixed results can still use the garbage collector for temporary storage above 32 KiB.

**Errors.** Ordinary calls in the table throw `FftException` on validation failure. A `try` call that writes into an existing buffer returns `FftStatus` directly. Other `try` calls in the table return an `FftResult`. Check `result.status == FftStatus.success` before using `result.value`. Exceptions from a kernel or allocator can still propagate. See [handling errors](errors.md).

## Workspace sizes

Count workspace in complex elements, even for a real signal. A one-off call needs room for coefficients and temporary calculations. A prepared native plan holds the coefficients, so you only supply scratch.

| Call | One-off workspace | Real plan scratch | Complex plan scratch |
| --- | --- | --- | --- |
| `fftInto`, `ifftInto` | `fftWorkspaceLength!T(n)` | Unavailable | `plan.scratchLength` |
| `rfftInto` | `rfftWorkspaceLength!T(n)` | `plan.forwardScratchLength` | `plan.realScratchLength` |
| `irfftInto` | `irfftWorkspaceLength!T(n)` | `plan.scratchLength` | `plan.realScratchLength` |

One-off workspace queries return `size_t.max` for invalid or overflowing lengths. A single sample needs zero workspace. If you reuse a buffer for both directions, size it for the inverse. See [reusing buffers](storage.md#reuse-buffers-across-frames) for worked examples.

Omitting the workspace permits allocation. Passing `null` supplies zero elements. For native execution in `nothrow @nogc` code, use the status-returning destination calls with explicit workspace. [External kernels](backends.md) can allocate internally.

## Who owns the coefficients?

Result storage and coefficient storage are independent. For example, a plan with garbage-collected coefficients can write into a stack array.

| Setup | Who keeps the coefficients? | How to check setup |
| --- | --- | --- |
| `FftRealPlan!T(n)` or `FftComplexPlan!T(n)` | The native plan, using the garbage collector | Check `Plan.supports(n)` or use `Plan.tryCreate(n)` |
| `prepareFft!Owner(spec)` | The plan, using your chosen owner | Check the status from `tryPrepareFft!Owner(spec)` |
| `spec.initialize(tables)` | You keep the tables alive and unchanged | Check the returned boolean |
| `FftComplexPlan!(T, Kernel)(n)` or `FftRealPlan!(T, Kernel)(n)` | The external kernel manages its own storage | Check `Plan.supports(n)` and handle kernel setup exceptions |

Here `Plan` means the plan type you selected. To obtain a native specification, call `Plan.requirements(n)` and check that `spec.length` is nonzero. A valid plan can require zero table elements. See [supplying your own storage](storage.md) for complete examples.

## Signal and statistics examples

- [One-sided periodogram](../examples/periodogram.d) reuses a forward-only workspace and checks the power in the last bin for both odd and even sample counts.
- [Histogram smoothing](../examples/smoothing.d) uses zero padding to keep both tails of a linear convolution. It converts probability mass to density and checks the integral.

Run either example from the package root with DMD, for example `dmd -i -Isource -run examples/periodogram.d`.
