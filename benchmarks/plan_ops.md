# Option C for prepared transforms with UFCS

This experiment uses the [v0.2.0 source setup](README.md). See the [current API](../README.md) for the native two-plan implementation.

Import [plan_ops](plan_ops.d) for one-off and prepared calls. Add [plan_rc](plan_rc.d) for reference counting. The optional module is the only one of the two that imports Mir. Use selective imports for other dfft names such as Sample to avoid mixing competing overload sets from the experiments.

D's uniform function call syntax (UFCS) lets a free function take the plan as its first argument. The expressions `plan.fftInto(x, bins, work)` and `fftInto(plan, x, bins, work)` resolve to the same operation. The plan is borrowed by const reference. The existing `forward` and `inverse` members still perform the transform.

| Call | One-off | Prepared |
| --- | --- | --- |
| Default | `rfft(x)` | `plan.rfft(x)` |
| RC | `rcRfft(x)` | `plan.rcRfft(x)` |
| Allocator | `makeRfft(a, x)` | `plan.makeRfft(a, x)` |
| Destination | `rfftInto(x, bins)` | `plan.rfftInto(x, bins)` |
| Destination and workspace | `rfftInto(x, bins, work)` | `plan.rfftInto(x, bins, scratch)` |

The same five forms exist for fft, ifft and irfft. A real inverse that returns a result gets the original length from the plan. For instance, the one-off `irfft(bins, n)` becomes `plan.irfft(bins)`.

## Compare the two Into calls

At length seven the one-off complex transform uses 14 complex elements for tables and scratch. The prepared version uses seven scratch elements with seven more elements in the plan. Both paths can execute without allocating inside the loop. Only the prepared version reuses the initialized coefficients.

```d
import dfft : Sample;
import plan_ops;
import std.complex : abs;

int main() @safe
{
    enum n = 7;
    enum spec = FftComplexPlan!double.requirements(n);
    auto plan = prepareFft(spec);
    if (!plan.spec.length) return 1;

    Sample[n] x, once, bins;
    Sample[fftWorkspaceLength!double(n)] work;
    Sample[spec.scratchLength] scratch;
    foreach (j; 0 .. n)
    {
        x[] = Sample(0, 0);
        x[j] = Sample(1, -1);

        if (!fftInto(x, once, work)) return 1;
        if (!plan.fftInto(x, bins, scratch)) return 1;
        assert(once == bins);

        if (!plan.ifftInto(bins, bins, scratch)) return 1;
        foreach (i, v; x) assert(abs(bins[i] - v) < 1e-12);
    }
    return 0;
}
```

Complex input and destination can be identical or disjoint. Keep the real buffers disjoint and supply separate scratch. Invalid plans, wrong sizes and short scratch return false without modifying the destination. Omitting scratch permits GC allocation. Use spec.forwardScratchLength for forward calls alone or spec.scratchLength for both directions.

## Using an existing plan

The prototype also accepts the four native plan types from dfft. Existing coefficients stay in the original plan. No conversion or second preparation is needed.

| Plan | Operations | Forward scratch | Inverse scratch |
| --- | --- | --- | --- |
| Native `ComplexPlan!T` including `FftPlan` | fft, ifft | None | None |
| `RealPlan!T` | rfft, irfft | None | `scratchLength` |
| `GeneralPlan!T` | fft, ifft | `scratchLength` | `scratchLength` |
| Same `GeneralPlan!T` | rfft, irfft | `realScratchLength` | `realScratchLength` |
| `GeneralRealPlan!T` | rfft, irfft | `forwardScratchLength` | `scratchLength` |

All counts are complex elements. A general plan's `bins` property counts only the nonnegative frequencies for real operations. Its complex result needs `length` elements. The two operations can share one workspace sized for the larger real requirement when calls are sequential.

```d
import dfft : GeneralPlan, Sample;
import plan_ops : fftInto, ifftInto, rfftInto, irfftInto;
import std.complex : abs;
import std.math : abs;

int main() @safe
{
    enum n = 7;
    auto plan = GeneralPlan!double(n);
    auto scratch = new Sample[plan.realScratchLength];
    auto bins = new Sample[plan.bins];
    double[n] realData = [1, 2, 3, 4, 5, 6, 7];
    double[n] back;
    if (!plan.rfftInto(realData, bins, scratch)) return 1;
    if (!plan.irfftInto(bins, back, scratch)) return 1;
    foreach (i, v; realData) assert(abs(back[i] - v) < 1e-12);

    Sample[n] data, spectrum;
    foreach (i, v; realData) data[i] = Sample(v, -v);
    if (!plan.fftInto(data, spectrum, scratch)) return 1;
    if (!plan.ifftInto(spectrum, spectrum, scratch)) return 1;
    foreach (i, v; data) assert(abs(spectrum[i] - v) < 1e-12);
    return 0;
}
```

Omitting scratch permits a GC allocation if execution needs one. An explicit `null` means zero available scratch. This lets an `@nogc` caller use a general plan with zero scratch and get false if the selected length requires more. The native power-of-two complex plan always needs zero scratch, so both directions allow the short form in `@nogc` code.

```d
import dfft : FftPlan, Sample;
import plan_ops : fftInto, ifftInto;
import std.complex : abs;

bool roundTrip(ref const FftPlan plan, Sample[] x) @safe pure nothrow @nogc
{
    return plan.fftInto(x, x) && plan.ifftInto(x, x);
}

int main() @safe
{
    auto plan = FftPlan(8);
    Sample[8] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    if (!roundTrip(plan, x[])) return 1;
    assert(abs(x[1] - Sample(1, -1)) < 1e-12);
    return 0;
}
```

### Migration recommendation

Use the Into forms when a checked destination and boolean failure result are useful. Keep the original methods available. Existing code can retain shorter in-place calls such as `plan.forward(data)`, and the original methods remain necessary for custom backends and unordered operations. A mechanical rename of `GeneralPlan.forward(data, scratch)` to `fftInto(data, scratch)` would interpret scratch as the destination. The equivalent in-place call is `plan.fftInto(data, data, scratch)`.

## Default results

The prepared default uses a static result for a static input to fft, ifft or rfft. The real inverse uses a dynamic result because a runtime plan can specify either eight or nine samples for five bins. Other input containers also produce native dynamic arrays. Nonempty scratch uses the GC even when the result is static. Use Into with scratch to control both allocations.

```d
import dfft : Sample;
import plan_ops;
import std.math : abs;

int main() @safe
{
    auto plan = FftRealPlan!double(9);
    if (!plan.spec.length) return 1;
    double[9] x = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    auto bins = plan.rfft(x);
    auto back = plan.irfft(bins);
    static assert(is(typeof(bins) == Sample[5]));
    static assert(is(typeof(back) == double[]));
    foreach (i, v; x) assert(abs(back[i] - v) < 1e-12);

    if (!plan.rfftInto(x, bins)) return 1;
    if (!plan.irfftInto(bins, back)) return 1;
    foreach (i, v; x) assert(abs(back[i] - v) < 1e-12);
    return 0;
}
```

## Custom allocator

The table owner and the execution allocator are independent. The region here holds two results and one scratch block. Its peak payload is 336 bytes. The comparable [one-off example](complex_storage.md) needs 448 bytes because it puts the coefficients in the same region. The prepared plan stores these 112 bytes separately. Dispose results in reverse order.

```d
import dfft : Sample;
import plan_ops;
import std.complex : abs;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;

int main() @system
{
    auto plan = FftComplexPlan!double(7);
    if (!plan.spec.length) return 1;
    InSituRegion!(336, Sample.alignof) a;
    Sample[7] x;
    x[] = Sample(0, 0);
    x[1] = Sample(1, -1);
    auto bins = plan.makeFft(a, x);
    if (!bins.length) return 1;
    scope(exit) a.dispose(bins);
    auto back = plan.makeIfft(a, bins);
    if (!back.length) return 1;
    scope(exit) a.dispose(back);
    foreach (i, v; x) assert(abs(back[i] - v) < 1e-12);
    return 0;
}
```

## Optional RC results

Native arrays and RCArrays produce RCArrays. Contiguous Mir vectors produce RC slices. Both use temporary RC storage for nonempty scratch.

```d
import plan_ops;
import plan_rc;
import mir.rc.array : RCArray;
import mir.ndslice.allocation : rcslice;
import std.math : abs;

int main() @safe @nogc
{
    auto plan = FftRealPlan!(double, RCArray)(22);
    if (!plan.spec.length) return 1;
    auto x = rcslice!double(22);
    foreach (i; 0 .. 22) x[i] = double(i == 3);
    auto bins = plan.rcRfft(x);
    if (bins.length != 12) return 1;
    auto back = plan.rcIrfft(bins);
    static assert(is(typeof(back) == typeof(x)));
    if (back.length != 22) return 1;
    foreach (i; 0 .. 22) assert(abs(back[i] - x[i]) < 1e-12);
    return 0;
}
```

## Implementation and limits

One operation template selects the direction and real or complex layout. All policies share validation and execution. The allocator path reuses the one-off cleanup helper. The RC aliases supply the owner type from the optional module. The extra public names are aliases, with no new plan fields or runtime dispatch. Alias-heavy compiler diagnostics and generated API documentation need review before promotion.

Default allocating calls throw on invalid lengths, custom allocation returns null, and RC calls return empty owners. Allocator exceptions propagate. This prototype keeps the earlier [owner experiment](prepare.md) separate. Import plan_ops for this interface. The released dfft package is unchanged.

## Reproduce

Run the [prepared plan checks](plan_ops_check.d) and [native plan comparison](native_plan_check.d) with assertions enabled. For the optional RC checks set a and c to the source directories of mir-algorithm and mir-core. DMD uses `-version=MirRC`.

```sh
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/plan_ops_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -I"$a" -I"$c" -d-version=MirRC -run benchmarks/plan_ops_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/native_plan_check.d
ldc2 -preview=dip1000 -i -Isource -Ibenchmarks -I"$a" -I"$c" -d-version=MirRC -run benchmarks/native_plan_check.d
```
