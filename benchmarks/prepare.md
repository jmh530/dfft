# Preparing an FFT with a caller-selected owner

The [experimental factory](prepare.d) imports dfft and Phobos only. The [consumer tests](prepare_check.d) supply an inline array, a move-only C heap owner and optionally Mir's RCArray. This is a follow-up to the [ownership comparison](ownership.md). All of these files stay outside the native source archive.

## A complete example

The existing layout serves as the specification. Only the preparation line chooses ownership. Forward and inverse always use caller-provided results and scratch.

```d
import dfft;
import prepare : prepareFft;
import std.math : abs;

void main() @safe
{
    enum spec = GeneralRealPlan!double.requirements(22);
    auto plan = prepareFft(spec);
    assert(plan.spec.length == 22);
    double[spec.length] signal;
    Sample[spec.bins] bins;
    Sample[spec.scratchLength] work;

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

For RC storage, import `mir.rc.array : RCArray` in the application and replace the preparation line with `auto plan = prepareFft!RCArray(spec);`. The factory supplies the complex table element type. It uses the same rule for real and complex transforms, including the zero-table case.

| Specification | Inferred table owner |
| --- | --- |
| `GeneralRealPlan!float.requirements(n)` or `GeneralPlan!float.requirements(n)` | `RCArray!(Complex!float)` |
| `GeneralRealPlan!double.requirements(n)` or `GeneralPlan!double.requirements(n)` | `RCArray!(Complex!double)` |

Here is the same calculation in both precisions. The application imports Mir, and the factory has no Mir-specific code. Only the coefficients use RC storage. The signal, spectrum and scratch live on the stack. Preparing the RC owner can allocate on the C heap even under `@nogc`.

```d
import dfft;
import prepare : prepareFft;
import mir.rc.array : RCArray;
import std.complex : Complex;
import std.math : abs;

private void run(T)() @safe @nogc
{
    enum spec = GeneralRealPlan!T.requirements(22);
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

The shorter spelling and the explicit `prepareFft!(RCArray!(Complex!T))(spec)` instantiate the same prepared type. Selection happens at compile time. There is no extra runtime dispatch or conversion. A template like the test's move-only `HeapTables` works the same way. The factory expects a storage owner, so a bare allocator such as `Mallocator` is insufficient.

The concrete type form remains useful for owners with extra parameters. For example, the test's inline array accepts both an element type and a capacity. Use `prepareFft!(InlineTables!(Sample, 52))(spec)` for that exact capacity and precision, or bind just the capacity with `alias Tables(Z) = InlineTables!(Z, spec.tableLength());` and call `prepareFft!Tables(spec)`. For an existing arena, use the caller-buffer path below.

## What the plan actually holds

The returned value contains a copy of the specification and one private owner. Preparation constructs the owner with the complex element count and initializes its writable slice once. Each execution borrows the owner's current const slice. Keeping a cached slice into an inline buffer would leave a copy pointing back into its original object.

For this example the real specification occupies 24 bytes on x86-64, and the 52 table entries require 832 bytes. The caller separately supplies 176 bytes of input, 192 bytes of bins and 560 bytes of scratch. The input doubles as the inverse destination. Forward-only callers can reduce scratch to 384 bytes.

| Table storage | What preparation requests | What happens on a plan copy |
| --- | --- | --- |
| Default GC | One array of 52 complex doubles | Both plans retain the same array |
| Mir RCArray | One C allocation for the payload and a 32-byte header on the tested build | Both retain a reference until the last release |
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
