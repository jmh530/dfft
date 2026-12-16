# Preparing an FFT with a caller-selected owner

The [experimental factory](prepare.d) imports dfft and Phobos only. The [consumer tests](prepare_check.d) supply an inline array, a move-only C heap owner and optionally Mir's RCArray and RC slices. This is a follow-up to the [ownership comparison](ownership.md). All of these files stay outside the native source archive.

## Which object do I need?

| Object | What it holds | Where the tables live |
| --- | --- | --- |
| `FftRealSpec!T`, `FftComplexSpec!T` | Lengths used to calculate buffer sizes and select the transform | The caller supplies them to each operation |
| `FftRealPlan!T`, `FftComplexPlan!T` | The spec and one owner of initialized tables | The plan keeps them alive |

The spec names alias the released `RealLayout` and `ComplexLayout`. The plan names identify the prepared types in this experiment. Use `FftRealPlan!double(n)` when the length is already known. Use `FftRealPlan!double.requirements(n)` first to check the sizes or supply storage yourself. Passing that spec to `prepareFft` produces the same type as direct construction.

## A complete example

The plan and three buffers are allocated once before the loop. The same code works with a runtime length.

```d
import dfft;
import prepare : FftRealPlan;
import std.math : abs;

void main() @safe
{
    auto plan = FftRealPlan!double(22);
    assert(plan.spec.length == 22);
    auto signal = new double[plan.spec.length];
    auto bins = new Sample[plan.spec.bins];
    auto work = new Sample[plan.spec.scratchLength];

    foreach (j; 0 .. 3)
    {
        signal[] = 0;
        signal[j] = 1;
        plan.forward(signal, bins, work);
        plan.inverse(bins, signal, work);
        assert(abs(signal[j] - 1) < 1e-12);
    }
}
```

## Choosing an owner without repeating the precision

For RC storage, import `mir.rc.array : RCArray` and use `auto plan = FftRealPlan!(double, RCArray)(22);`. If you already have a spec, use `prepareFft!RCArray(spec)`. The factory supplies the complex table element type. It uses the same rule for real and complex transforms, including the zero-table case.

| Specification | Inferred table owner |
| --- | --- |
| `FftRealPlan!float.requirements(n)` or `FftComplexPlan!float.requirements(n)` | `RCArray!(Complex!float)` |
| `FftRealPlan!double.requirements(n)` or `FftComplexPlan!double.requirements(n)` | `RCArray!(Complex!double)` |

Here is the same calculation in both precisions. The application imports Mir, and the factory has no Mir-specific code. Only the coefficients use RC storage. The signal, spectrum and scratch live on the stack. Preparing the RC owner can allocate on the C heap even under `@nogc`.

```d
import dfft;
import prepare : FftRealPlan, prepareFft;
import mir.rc.array : RCArray;
import std.complex : Complex;
import std.math : abs;

private void run(T)() @safe @nogc
{
    enum spec = FftRealPlan!T.requirements(22);
    auto plan = prepareFft!RCArray(spec);
    assert(plan.spec.length == spec.length);
    T[spec.length] signal;
    Complex!T[spec.bins] bins;
    Complex!T[spec.scratchLength] work;
    foreach (j; 0 .. 3)
    {
        signal[] = 0;
        signal[j] = 1;
        plan.forward(signal, bins, work);
        plan.inverse(bins, signal, work);
        assert(abs(signal[j] - 1) < 100 * T.epsilon);
    }
}

void main() @safe @nogc
{
    run!float();
    run!double();
}
```

The shorter spelling and the explicit `prepareFft!(RCArray!(Complex!T))(spec)` instantiate the same prepared type. Selection happens at compile time. There is no extra runtime dispatch or conversion. A template like the test's move-only `HeapTables` works the same way. The factory expects an owner type or a factory returning an owner, so a bare allocator such as `Mallocator` is insufficient.

The concrete type form remains useful for owners with extra parameters. For example, the test's inline array accepts both an element type and a capacity. Use `prepareFft!(InlineTables!(Sample, 52))(spec)` for that exact capacity and precision, or bind just the capacity with `alias Tables(Z) = InlineTables!(Z, spec.tableLength());` and call `prepareFft!Tables(spec)`. For an existing arena, use the caller-buffer path below.

## Using Mir RC slices directly

Table ownership and the choice of buffers are independent. This example uses a one-dimensional RC slice for each allocation. The result is a Mir slice that the caller can keep after the plan goes out of scope.

```d
import dfft;
import prepare : FftRealPlan, prepareFft;
import mir.ndslice.allocation : rcslice;
import std.math : abs;

void main() @safe @nogc
{
    enum spec = FftRealPlan!double.requirements(22);
    auto plan = prepareFft!rcslice(spec);
    assert(plan.spec.length == spec.length);
    auto signal = rcslice!double(spec.length);
    auto bins = rcslice!Sample(spec.bins);
    auto work = rcslice!Sample(spec.scratchLength);

    foreach (j; 0 .. 3)
    {
        foreach (i; 0 .. spec.length) signal[i] = double(i == j);
        plan.forward(signal, bins, work);
        assert(abs(bins[0].re - 1) < 1e-12);
        plan.inverse(bins, signal, work);
        foreach (i; 0 .. spec.length)
            assert(abs(signal[i] - double(i == j)) < 1e-12);
    }
}
```

For length 22 this requests four RC allocations before the loop, one each for tables, signal, spectrum and scratch. The calls borrow the existing vectors. Replacing the work declaration with `Sample[spec.scratchLength] work;` removes one heap allocation and leaves both calls unchanged.

Mir's `rcslice!T(n)` wraps an RCArray in a slice with shape and iterator information. An existing RCArray can also be passed directly or viewed using `array.asSlice` without copying the payload. For private tables, RCArray has the smaller handle (8 bytes versus 24 for the 1D slice on the tested x64 build). For results, a slice supports subviews that retain the allocation. The prototype accepts contiguous one-dimensional views, including offset subviews. Multidimensional and strided views need separate handling.

## Requesting a fresh result

The following experimental free functions take a prepared plan, input and scratch. Each call creates one result. The caller can keep it after releasing the plan. Real transforms write directly into the new result. Complex transforms first copy the input into the new result and transform it in place. Neither path creates additional tables or scratch.

This example keeps the tables in an RCArray and returns two RC slices. The caller can change either result independently. Scratch stays on the stack.

```d
import dfft : Sample;
import prepare;
import mir.ndslice.allocation : rcslice;
import mir.rc.array : RCArray;
import std.math : abs;

void main() @safe @nogc
{
    enum FftRealSpec!double spec = FftRealPlan!double.requirements(22);
    auto plan = prepareFft!RCArray(spec);
    assert(plan.spec.length == spec.length);
    Sample[spec.scratchLength] work;
    double[spec.length] signal;
    signal[] = 0;
    signal[2] = 1;

    auto bins = rfft!rcslice(plan, signal, work);
    auto back = irfft!rcslice(plan, bins, work);
    foreach (i; 0 .. spec.length)
        assert(abs(back[i] - signal[i]) < 1e-12);
}
```

This complex example uses only dfft and Phobos. Omitting the template argument requests a native GC array. The inverse spells out the equivalent result type explicitly.

```d
import dfft : Sample;
import prepare;
import std.complex : abs;

void main() @safe
{
    enum FftComplexSpec!double spec = FftComplexPlan!double.requirements(7);
    auto plan = prepareFft(spec);
    assert(plan.spec.length == spec.length);
    Sample[spec.scratchLength] work;
    Sample[spec.length] signal;
    signal[] = Sample(0, 0);
    signal[2] = Sample(1, -1);

    auto bins = fft(plan, signal, work);
    static assert(is(typeof(bins) == Sample[]));
    auto back = ifft!(Sample[])(plan, bins, work);
    foreach (i; 0 .. spec.length)
        assert(abs(back[i] - signal[i]) < 1e-12);
}
```

The default stays the same for native and Mir inputs. A borrowed view gives no indication of which allocator the caller wants for a new result. Explicit `!rcslice` and `!RCArray` also work with native inputs under `@nogc`. Use an owner that returns exactly the requested length. A fallible owner can return a short buffer, in which case the transform is skipped and the caller must check the length. For repeated calls with no new allocations, use the supplied-buffer methods above.

Use selective imports as shown or qualify the experimental functions when both modules are imported in full. For example, `prepare.irfft!(double[])(plan, bins, work)` avoids instantiating the released `dfft.irfft` with an array as its scalar type.

## What the plan actually holds

The returned value contains a copy of the specification and one private owner. Preparation constructs the owner with the complex element count and initializes its writable slice once. Each execution borrows the owner's current const slice. Keeping a cached slice into an inline buffer would leave a copy pointing back into its original object.

For this example the real specification occupies 24 bytes on x86-64, and the 52 table entries require 832 bytes. The caller separately supplies 176 bytes of input, 192 bytes of bins and 560 bytes of scratch. The input doubles as the inverse destination. Forward-only callers can reduce scratch to 384 bytes.

| Table storage | What preparation requests | What happens on a plan copy |
| --- | --- | --- |
| Default GC | One array of 52 complex doubles | Both plans retain the same array |
| Mir RCArray | One C allocation for the payload and a 32-byte header on the tested build | Both retain a reference until the last release |
| Mir rcslice | Same allocation as RCArray | Both slices retain the same backing array |
| InlineTables | 52 elements inside the plan, no separate heap request | The entire table is copied |
| HeapTables | One 832-byte malloc request | Ordinary copying fails to compile. Moving transfers responsibility for free |

The sizes exclude allocator rounding, stack frames and temporary values. Preparation itself does not allocate a second container for the plan. The owner can perform its own allocations. For larger arrays, avoid passing inline or RC plans by value in a loop.

## Where to use a separate specification

An existing buffer or a stateful allocator such as a region already owned by the caller has a lifetime independent of the plan. Keep that lifetime explicit. The following example uses only the released API.

```d
import dfft;
import std.math : abs;

void main() @safe pure nothrow @nogc
{
    enum spec = GeneralRealPlan!double.requirements(22);
    Sample[spec.tableLength] tables;
    Sample[spec.bins] bins;
    Sample[spec.scratchLength] work;
    double[spec.length] signal;
    spec.initialize(tables[]);
    foreach (j; 0 .. 3)
    {
        signal[] = 0;
        signal[j] = 1;
        spec.forward(tables[], signal[], bins[], work[]);
        spec.inverse(tables[], bins[], signal[], work[]);
        assert(abs(signal[j] - 1) < 1e-12);
    }
}
```

The same calls work with slices from [a region or Mallocator](../examples/allocators.d) or [C malloc](../examples/malloc.d). The caller must keep all storage alive, disjoint and properly sized and release it using the matching mechanism. A managed table owner changes neither output ownership nor workspace requirements.

## Limits discovered

- A constructor taking a count and an indexing operation cannot establish ownership by themselves. A custom type must keep the same storage alive, preserve it on moves, implement safe copies or disable them, and release it correctly. The factory accepts no existing raw slice. It cannot certify arbitrary user-written owners. Owners requiring a live allocator argument need a separate lifetime design.
- Invalid lengths and short buffers produce a zero-length plan specification. Check that value before executing. A singleton can legitimately use zero table elements. Exceptions from the owner's constructor propagate.
- Typed slice parameters matter. The earlier variadic benchmark wrapper could pass static arrays by value and leave caller output unchanged. That driver now requires explicit slices. This prototype accepts static arrays directly and tests that their contents change. Native dfft already used typed slices.
- This wrapper delegates the operations provided by each layout. It does not replace the additional real operations of GeneralPlan or the specialized backend interface. Naming, factory error handling and inclusion in the library remain open.

## Checks

Run from the checkout root with assertions enabled. The first command needs only dfft and Phobos. For the second, set a and c to the source directories for mir-algorithm 3.22.5 and mir-core 1.7.4. LDC warns about the deprecated LLVM_version in mir-core. DMD uses `-version=MirRC`.

```sh
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/prepare_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -I"$a" -I"$c" -d-version=MirRC -run benchmarks/prepare_check.d
```

The tests compare complex bins with the native FFT, check real and complex round trips and verify unchanged thread-local GC byte counts during repeated execution. They also check short storage, zero-sized tables, returning and copying owners, destruction of an original RC owner and one allocation and one release across a heap-owner move. Run with and without DIP1000 to exercise both compiler modes.
