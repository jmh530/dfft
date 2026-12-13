# dfft

One-dimensional Fourier transforms for D, using Phobos only. The native implementation accepts **positive powers of two**, including 1, and preserves `float` or `double` precision. In [0.1.0](CHANGELOG.md), the backend interface and unordered operations are experimental.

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

## Reuse storage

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

The forward sum uses exp(−2πijk/n) with DC first. Inversion uses the opposite sign and divides by n. A real spectrum has `floor(n/2)+1` bins. Negative frequencies follow by conjugation. Imaginary DC and Nyquist components are ignored on inverse. Forward real execution uses the destination as workspace. Inverse needs at least `floor(n/2)` caller-supplied complex elements. Complex execution requires no separate scratch.

Pass exact contiguous shapes and disjoint slices to multi-buffer calls. Only the single-buffer complex overloads allow aliasing. Check `ComplexPlan!T.supports(n)` before construction for dynamic lengths. Unsupported lengths and inconsistent one-off inverse shapes throw `Exception`. Reusable plan shape and overlap requirements are preconditions. Contract checks can disappear in release builds. Validate untrusted sizes before slicing. There is no implicit padding, cropping or range conversion.

For a convolution or power spectrum that never indexes by frequency, use `forwardUnordered` and `inverseUnordered` together with the same plan. Never serialize that bin order or mix it with ordinary bins. See [paired autocovariance](benchmarks/lags.d). Inputs need enough headroom for unscaled intermediate sums.

## Status and provenance

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

- [Design, extension contract and downstream usage](notes/design.md)
- [Accuracy, timings and reproduction](benchmarks/README.md)
- [Licensing and provenance](notes/licensing.md) · [decisions and roadmap](notes/decisions.md) · [changelog](CHANGELOG.md)

The original [CmdStanD bulk ESS commits](notes/cmdstand-messages.txt) used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling. External experiments live outside `source/` and require separate local builds.
