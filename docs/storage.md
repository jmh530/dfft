# Supplying your own FFT storage

[Back to dfft](../README.md)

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
