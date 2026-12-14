# dfft

One-dimensional Fourier transforms for D, using Phobos only. The development version accepts **any positive transform length** that fits the required storage and preserves `float` or `double` precision. The [0.1.0 release](CHANGELOG.md) supports powers of two. The backend interface and unordered operations remain experimental.

## Try it

```d
import dfft;
import std.stdio : writeln;

void main() @safe
{
    double[4] x = [1, 2, 3, 4];
    auto bins = rfft(x[]);
    writeln(bins); // [10+0i, -2+2i, -2+0i]
    assert(irfft(bins, x.length) == x[]);
}
```

Use `fft` and `inverseFft` on slices of `std.complex.Complex!T` for full spectra. All four functions preserve their inputs, build a plan and allocate a new result. Qualify names with `dfft.` if you also import `std.numeric`.

Run `dub build` and `dub test` from this directory. For a local consumer add `"dependencies": {"dfft": {"path": "../dfft"}}` to a sibling package's dub.json. [Complete example](examples/basic.d) and [tested compiler commands](benchmarks/README.md).

## Reuse storage at arbitrary lengths

For repeated real transforms use [`GeneralRealPlan!T`](examples/packed.d). Allocate `plan.bins` complex outputs and `plan.scratchLength` complex values for scratch. Call `plan.forward(samples, bins, scratch)` and `plan.inverse(bins, restored, scratch)`. A forward-only caller can use the smaller `plan.forwardScratchLength`. Even lengths use a half-length complex transform. Odd lengths use the full length and preserve both parts of the last bin.

`GeneralPlan!T` handles real and complex data with a fixed sample count. For complex data call `plan.forward(buffer, scratch)` or `plan.inverse(buffer, scratch)`. These overwrite the n-element buffer and require at least `plan.scratchLength` separate complex values. Real operations take a half spectrum and require `plan.realScratchLength` complex values. For odd n, keep both components of the last bin.

```d
import dfft;
import std.math : abs;

void main() @safe
{
    double[7] x = [1, 0, 2, 0, -1, 0, 3];
    auto plan = GeneralPlan!double(x.length);
    auto scratch = new Sample[plan.realScratchLength];
    auto bins = new Sample[plan.bins];
    double[7] restored;
    plan.forwardReal(x[], bins, scratch);
    plan.inverseReal(bins, restored[], scratch);
    foreach (i, v; restored) assert(abs(v - x[i]) < 1e-12);
}
```

The general plan uses radix two for powers of two, mixed radix for other lengths with prime factors drawn from 2, 3, 5 and 7, and Bluestein convolution otherwise. The one-off functions select the same algorithms and automatically use the packed real path for every even length.

## Plan memory without allocating

All four native plan types provide `requirements(n)`. Use it to budget memory before constructing a plan or to supply every buffer yourself. It works at compile time and at runtime. Check `layout.length != 0` for a supported size. A valid transform can have zero table or scratch elements.

```d
import dfft;

void main() @safe pure nothrow @nogc
{
    enum layout = GeneralRealPlan!double.requirements(22);
    static assert(layout.length == 22);
    Sample[layout.tableLength] tables;
    Sample[layout.scratchLength] work;
    Sample[layout.bins] bins;
    double[layout.length] x;
    x[] = 0;
    x[1] = 1;

    layout.initialize(tables[]);
    layout.forward(tables[], x[], bins[], work[]);
    layout.inverse(tables[], bins[], x[], work[]);
    assert(x[1] > 0.999999999999);
}
```

The layout holds sizes only. Initialize the tables once, then pass them unchanged to each transform. Each call borrows disjoint slices. The caller owns their memory and can release it after the last use. A copied layout keeps no pointers into those buffers. Count `tableLength`, `bins`, `forwardScratchLength` and `scratchLength` in `Complex!T` elements. The last count is sufficient for both directions. At n = 22 the example needs 52 table elements, 12 bins and 35 scratch elements, or 24 scratch elements for forward only.

For complex data use `GeneralPlan!T.requirements(n)`, then `layout.forward(tables, buffer, work)` and `layout.inverse(tables, buffer, work)` in place. `ComplexLayout.bins` counts all n complex bins. On the owning `GeneralPlan`, use `plan.length` for complex transforms and `plan.bins` for the half spectrum used by `forwardReal` and `inverseReal`. For example, at n = 8 the complex buffer holds 8 values and the real transform produces 5 bins.

### Choose how to allocate

For repeated transforms at one length, start with a GC-managed plan and allocate the buffers once. If you need control over table storage too, use a layout. Each example calls the FFT from an `@nogc` function.

| Storage choice | Runnable example |
| --- | --- |
| GC-managed plan and buffers | [Reuse one real plan across frames](examples/packed.d) or [allocate only forward scratch](examples/periodogram.d) |
| Small fixed-size stack arrays | [Compute counts at compile time and keep setup and execution `@nogc`](examples/storage.d) |
| Phobos `std.experimental.allocator` | [Pass either `Mallocator.instance` or an `InSituRegion` to the same complex FFT helper](examples/allocators.d) |
| C `malloc` and `free` | [Allocate real and complex arrays separately](examples/malloc.d) or [split one allocation for a complex FFT](examples/allocators.d) |
| Existing buffers shared across lengths | [Size each buffer once and rebuild tables when the length changes](examples/workspace.d) |

For several lengths, take the maximum of **each** count across the layouts. A shorter transform can need more scratch than a longer power of two. See [storage costs](benchmarks/storage.md) for measured examples.

Run any example from the repository root with DMD or LDC.

```sh
dmd -i -Isource -run examples/malloc.d
ldc2 -i -Isource -run examples/allocators.d
```

## Reuse storage at powers of two

```d
import dfft;

void main() @safe
{
    auto plan = RealPlan!double(1024);
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.scratchLength];
    double[1024] x;
    x[] = 0;
    x[1] = 1;
    plan.forward(x[], bins);
    plan.inverse(bins, x[], scratch);

    auto complexPlan = FftPlan(1024);
    Sample[1024] a, b;
    a[] = Sample(1, 0);
    complexPlan.forward(a[], b[]); // preserves a
    complexPlan.inverse(b[]);     // in place
    assert(a == b);
}
```

`Sample` aliases `Complex!double` and `FftPlan` aliases `ComplexPlan!double`. Use `ComplexPlan!float` or `RealPlan!float` for single precision. Plans own GC-managed tables. Native copies share those read-only tables. Execution is `@safe pure nothrow @nogc`, with no heap allocation. Use separate mutable buffers per concurrent call and share an immutable plan. No calls retain sample storage.

The forward sum uses exp(−2πijk/n) with DC first. Inversion uses the opposite sign and divides by n. A real spectrum has `floor(n/2)+1` bins. Negative frequencies follow by conjugation. Imaginary DC and Nyquist components are ignored on inverse. `RealPlan` uses the forward destination as workspace and needs `floor(n/2)` complex values for inversion. Native `ComplexPlan` requires no separate scratch.

Pass exact contiguous shapes and disjoint slices to multi-buffer calls. Only the single-buffer complex overloads allow aliasing. Check `GeneralPlan!T.supports(n)` or `ComplexPlan!T.supports(n)` before construction for dynamic lengths. Unsupported lengths and inconsistent one-off inverse shapes throw `Exception`. Reusable plan shape and overlap requirements are preconditions. Contract checks can disappear in release builds. Validate untrusted sizes before slicing. There is no implicit padding, cropping or range conversion.

For a convolution or power spectrum that never indexes by frequency, use `ComplexPlan` with `forwardUnordered` and `inverseUnordered` together with the same plan. Never serialize that bin order or mix it with ordinary bins. See [paired autocovariance](benchmarks/lags.d). Inputs need enough headroom for unscaled intermediate sums.

## Signal and statistics examples

- [One-sided periodogram](examples/periodogram.d) reuses a forward-only workspace and checks the power in the last bin for both odd and even sample counts.
- [Histogram smoothing](examples/smoothing.d) uses zero padding to keep both tails of a linear convolution. It converts probability mass to density and checks the integral.

Run either example from the package root with DMD, for example `dmd -i -Isource -run examples/periodogram.d`.

## Run the regression suite

From the repository root, pass one or more compiler names or quoted executable paths to the [test runner](tests/run.d). For example, with both compilers on PATH run

```sh
dmd -run tests/run.d dmd ldc2
```

For each compiler the runner executes the unit tests with default settings and with `-preview=dip1000`. It keeps DIP1000 enabled for the optimized [direct DFT comparison](tests/sweep.d) and every D program in `examples/`. The first failed build or check stops the run with a nonzero exit status.

The comparison checks every real and complex forward bin and the normalized round trip for lengths 1 through 513 in both precisions. It reports the largest forward error divided by length and the largest absolute round-trip error. Both must stay below 100 times the scalar type's epsilon for these signals.

The unit tests check that initializing caller-owned tables and reusing plans and layouts leave the current thread's GC allocation count unchanged. This counter excludes C heap allocations. The [allocator example](examples/allocators.d) also exhausts a small region during setup and verifies that a subsequent transform can reuse the space.

## Status and provenance

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

- [Design, extension contract and downstream usage](notes/design.md)
- [Accuracy, timings and reproduction](benchmarks/README.md)
- [Licensing and provenance](notes/licensing.md) · [decisions and roadmap](notes/decisions.md) · [changelog](CHANGELOG.md)

The original [CmdStanD bulk ESS commits](notes/cmdstand-messages.txt) used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling. External experiments live outside `source/` and require separate local builds.
