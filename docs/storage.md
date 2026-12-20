# Supplying your own FFT storage

[Back to dfft](../README.md) · [Result types](#choose-the-result-and-workspace) · [Storage requirements](#query-storage-requirements) · [Allocation options](#choose-how-to-allocate)

## What storage do I need?

Start with three questions.

1. **Where does the result go?** Use `rfft(x)` to get a new spectrum or `rfftInto(x, bins)` to fill an existing array.
2. **What can I reuse?** A plan keeps the coefficient tables for a particular length. You can also reuse the output and scratch buffers between calls.
3. **What can the next call overwrite?** Read or save the output before reusing its buffer. Scratch holds intermediate values that you can discard immediately. Keep the coefficient tables unchanged.

For example, a native `FftRealPlan!double(8)` needs five `Sample` values for the spectrum. The forward transform needs no scratch. The inverse needs four more `Sample` values for scratch, separate from the spectrum and the eight real samples.

## Reuse buffers across frames

If you process many signals of the same length, create a plan once. It stores the coefficients used by the FFT. Allocate the output and a temporary buffer (scratch) once too. The loop below transforms three signals without allocating again.

Use `FftRealPlan!double` for real samples or `FftComplexPlan!double` for complex samples. Substitute `float` or `real` to match your sample type. The plan chooses an algorithm for the length you give it.

```d
import dfft;
import std.math : abs;

int main() @safe
{
    enum n = 22;
    auto plan = FftRealPlan!double(n);
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    double[n] x;
    foreach (j; 0 .. 3)
    {
        x[] = 0;
        x[j] = 1;
        plan.rfftInto(x, bins, scratch);
        plan.irfftInto(bins, x, scratch);
        assert(abs(x[j] - 1) < 1e-12);
    }
    return 0;
}
```

For a forward-only loop, use `plan.forwardScratchLength`. The [workspace table](usage.md#workspace-sizes) lists the counts for each transform. A double-precision plan with `scratchLength == 4` needs four `Sample` values.

### Use a complex plan for real data

A [complex plan](../examples/general.d) can also reuse its full-length coefficients for real data. Use `plan.realBins` and `plan.realScratchLength` for both real operations on this plan. Its `plan.bins` always equals the full complex length.

For the same eight real samples, a native complex plan needs eight scratch elements for either real transform, even though its complex transforms need none.

```d
import dfft;
import std.math : abs;

int main() @safe
{
    auto plan = FftComplexPlan!double(8);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = new Sample[plan.realBins];
    auto work = new Sample[plan.realScratchLength];
    plan.rfftInto(x, bins, work);
    double[8] back;
    plan.irfftInto(bins, back, work);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
    return 0;
}
```

### Powers of two

For power-of-two lengths, native complex transforms and packed real forward transforms need zero scratch. A packed real inverse needs `n / 2` complex elements. Here `null` supplies zero scratch and the inverse runs in place.

```d
import dfft;

int main() @safe
{
    auto plan = FftComplexPlan!double(1024);
    Sample[1024] a, b;
    a[] = Sample(1, 0);
    plan.fftInto(a, b, null); // preserves a
    plan.ifftInto(b, b, null); // in place
    assert(a == b);
    return 0;
}
```

Copies of GC plans share read-only coefficients. Custom plans follow the table owner's copy and move semantics. Use separate mutable buffers per concurrent call and share an [immutable plan](../examples/shared.d). No call retains sample storage.

## Choose the result and workspace

| Operation | One-off | With a plan |
| --- | --- | --- |
| Fixed result for `double[8] x` | `rfft(x)` | `plan.rfft(x)` |
| New GC result for a slice | `rfft(x[])` | `plan.rfft(x[])` |
| Phobos allocator | `makeRfft(allocator, x)` | `plan.makeRfft(allocator, x)` |
| Optional Mir `RCArray` result | `rcRfft(x)` | `plan.rcRfft(x)` |
| Existing destination | `rfftInto(x, bins)` | `plan.rfftInto(x, bins)` |
| All temporary storage supplied | `rfftInto(x, bins, work)` | `plan.rfftInto(x, bins, scratch)` |

The same forms exist for `fft`, `ifft` and `irfft`. For an allocating real inverse, use `irfft(bins, n)` or `plan.irfft(bins)`. The plan knows the original length. For `irfftInto(bins, output)`, the output length specifies the sample count. For `plan.irfftInto(bins, output)`, it must equal `plan.length`.

With `double[8] x`, both `rfft(x)` and `plan.rfft(x)` return `Sample[5]`. A dynamic array or a slice of a fixed array produces `Sample[]`. If `x` is already dynamic, just pass `x`. The complex transforms `fft` and `ifft` follow the same rule and keep the input length.

For five fixed bins, `irfft!8(bins)` and `plan.irfft!8(bins)` return `double[8]`. Omit the template argument on a plan to get a dynamic result, even with fixed bins. The plan checks the requested length at runtime and throws on a mismatch, including when two lengths have the same bin count.

Fixed results use local storage for up to 32 KiB of temporary workspace and the GC above that limit. One-off calls count tables and scratch together. Prepared calls count only scratch. The limit excludes input and result arrays. Native `try` transforms with explicit workspace guarantee `nothrow @nogc` execution.

The [fixed array and Mallocator example](../examples/results.d) shows both round trips. `makeFft`, `makeIfft`, `makeRfft` and `makeIrfft` request the result first, then one temporary buffer if needed. A plan already owns its tables, so it only needs temporary storage for scratch. Each call releases temporary storage before returning. Dispose the result with the same allocator. Invalid dimensions or short allocations throw `FftException`.

See [error handling](errors.md) for status-returning calls and [Mir integration](mir.md) for reference-counted results.

## Query storage requirements

Count bins, coefficients and scratch in `Complex!T` elements. If your allocator takes bytes, multiply each count by `Complex!T.sizeof` and allow for `Complex!T.alignof` when positioning the buffer. The size of `Complex!real` depends on the target. For example, five bins require 160 bytes on x86-64 Ubuntu with DMD 2.114.0, plus any padding needed to align the start.

Call `FftRealPlan!T.requirements(n)` for an `FftRealSpec!T` or `FftComplexPlan!T.requirements(n)` for an `FftComplexSpec!T`. Use the specification to budget memory before constructing a plan or to supply every buffer yourself. It works at compile time and at runtime. Check `layout.length != 0` for a supported size. A valid transform can have zero table or scratch elements.

```d
import dfft;

int main() @safe pure nothrow @nogc
{
    enum layout = FftRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] work;
    Sample[layout.bins] bins;
    double[layout.length] x;
    x[] = 0;
    x[1] = 1;

    if (!layout.initialize(tables)) return 1;
    if (layout.tryRfftInto(tables, x, bins, work) != FftStatus.success) return 1;
    if (layout.tryIrfftInto(tables, bins, x, work) != FftStatus.success) return 1;
    assert(x[1] > 0.999999999999);
    return 0;
}
```

The specification (`layout` in this example) records sizes and the algorithm. Initialize the tables once, then pass them unchanged to each transform. Each call borrows disjoint slices. The caller owns their memory and can release it after the last use. You can copy the specification without copying the buffers. Count `tableLength`, `bins`, `forwardScratchLength` and `scratchLength` in `Complex!T` elements. The last count is sufficient for both directions. At n = 22 the example needs 52 table elements, 12 bins and 35 scratch elements, or 24 scratch elements for forward only.

Specification calls take native slices and require an explicit scratch argument. Pass `null` when no scratch is needed. The checks run in release builds and cannot tell whether the coefficients were initialized correctly. Keep the tables separate from every other buffer and reinitialize them whenever the specification changes.

For complex data, use distinct input and output buffers to preserve the input, or pass the same buffer twice for in-place execution. Here the forward transform preserves `x` and the inverse overwrites `bins`.

```d
import dfft;
import std.complex : abs;

int main() @safe pure nothrow @nogc
{
    enum spec = FftComplexPlan!double.requirements(7);
    Sample[spec.tableLength] tables;
    Sample[spec.scratchLength] work;
    Sample[spec.length] x, bins;
    foreach (i, ref v; x) v = Sample(i, 1);
    if (!spec.initialize(tables)) return 1;
    if (spec.tryFftInto(tables, x, bins, work) != FftStatus.success) return 1;
    if (spec.tryIfftInto(tables, bins, bins, work) != FftStatus.success) return 1;
    foreach (i, v; bins) assert(abs(v - x[i]) < 1e-12);
    return 0;
}
```

To reuse these complex tables for real signals, use `spec.rfftInto` and `spec.irfftInto` with `spec.realBins` bins and `spec.realScratchLength` scratch elements. The complex spectrum still has `spec.bins == spec.length` elements.

## Choose how to allocate

If you already have a native plan, `plan.spec` gives you its storage requirements. To reuse the same sizes with a different owner, call `prepareFft!RCArray(plan.spec)` with Mir's `RCArray`, for example. This creates new coefficient tables. See [choosing a table owner](errors.md#choose-who-owns-the-coefficient-tables).

For repeated transforms at one length, start with a GC-managed plan and allocate the buffers once. If you need control over table storage too, use a layout. Each example calls the FFT from an `@nogc` function.

| Storage choice | Runnable example |
| --- | --- |
| GC-managed plan and buffers | [Reuse one real plan across frames](../examples/packed.d) or [allocate only forward scratch](../examples/periodogram.d) |
| Small fixed-size stack arrays | [Compute counts at compile time and keep setup and execution `@nogc`](../examples/storage.d) |
| Phobos `std.experimental.allocator` | [Pass either `Mallocator.instance` or an `InSituRegion` to the same complex FFT helper](../examples/allocators.d) |
| C `malloc` and `free` | [Allocate real and complex arrays separately](../examples/malloc.d) or [split one allocation for a complex FFT](../examples/allocators.d) |
| Existing buffers shared across lengths | [Size each buffer once and rebuild tables when the length changes](../examples/workspace.d) |

For several lengths, take the maximum of **each** count across the specifications. A shorter transform can need more scratch than a longer power of two.

Run any example from the repository root with DMD or LDC.

```sh
dmd -i -Isource -run examples/malloc.d
ldc2 -i -Isource -run examples/allocators.d
```
