import dfft;
import std.exception : enforce;
import std.math : abs;
import std.complex : abs;

// DIP1008 caught exceptions are scoped. Inspect them inside the catch.
private FftStatus failureOf(T)(scope lazy T expression) @safe
{
    try { cast(void) expression; }
    catch (FftException e) { return e.status; }
    return FftStatus.success;
}

private void checkExternal() @safe
{
    static struct OutOfPlace
    {
        enum inPlace = false;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 2; }
        this(size_t n) @safe { enforce(n == 2); }
        void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y) const @safe
        {
            enforce(false, "Invalid buffers reached the backend");
        }
    }
    alias Plan = FftComplexPlan!(double, OutOfPlace);
    enforce(failureOf(Plan(3)) == FftStatus.unsupportedLength);
    auto plan = Plan(2);
    Sample[3] a = [Sample(1, 0), Sample(2, 0), Sample(3, 0)];
    auto saved = a;
    enforce(plan.tryFftInto(a[0 .. 2], a[1 .. 3], null) == FftStatus.overlap);
    enforce(failureOf(plan.ifftInto(a[0 .. 2], a[0 .. 2], null)) == FftStatus.overlap);
    enforce(plan.tryFftInto(a, a, null) == FftStatus.lengthMismatch);
    double[2] x = [1, 2];
    enforce(plan.tryRfftInto(x, a[0 .. 2], null) == FftStatus.insufficientWorkspace);
    enforce(a == saved);
}

private void checkRealFailure() @safe
{
    static struct Failing
    {
        alias RealKernel = Failing;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 5; }
        this(size_t n) @safe { enforce(n == 5); }
        void forward(scope const(double)[] input, scope Sample[] output) const @safe
        {
            output[] = Sample(99, 0);
            throw new Exception("forward");
        }
        void inverse(scope const(Sample)[] input, scope double[] output) const @safe
        {
            output[] = 99;
            throw new Exception("inverse");
        }
    }
    auto plan = FftRealPlan!(double, Failing)(5);
    double[5] x = [1, 2, 3, 4, 5];
    Sample[3] bins = Sample(7, 2), work;
    auto saved = bins;
    enforce(plan.tryRfftInto(x, bins, work[1 .. $]) == FftStatus.insufficientWorkspace);
    enforce(plan.tryIrfftInto(bins, x, work[1 .. $]) == FftStatus.insufficientWorkspace);
    enforce(plan.tryRfftInto(x, bins, bins) == FftStatus.overlap);
    enforce(plan.tryIrfftInto(bins, x, bins) == FftStatus.overlap);
    try { cast(void) plan.tryRfftInto(x, bins, work); enforce(false); }
    catch (Exception e) { enforce(e.msg == "forward"); }
    try { cast(void) plan.tryIrfftInto(bins, x, work); enforce(false); }
    catch (Exception e) { enforce(e.msg == "inverse"); }
    enforce(bins == saved && x == [1.0, 2, 3, 4, 5]);
}

// Run with contracts disabled so that failure checks cannot depend on assertions.
void main() @safe
{
    checkExternal();
    checkRealFailure();
    auto realPlan = FftRealPlan!double(7);
    auto complexPlan = FftComplexPlan!double(7);
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = realPlan.rfft(x);
    auto back = realPlan.irfft(bins);
    foreach (i, v; x) enforce(abs(back[i] - v) < 1e-12);
    auto realBins = complexPlan.rfft(x);
    foreach (i, v; realBins) enforce(abs(v - bins[i]) < 1e-12);
    auto fromComplex = complexPlan.irfft(bins);
    foreach (i, v; x) enforce(abs(v - fromComplex[i]) < 1e-12);

    Sample[7] z, outBins, work;
    foreach (i, v; x) z[i] = Sample(v, -v);
    auto full = complexPlan.fft(z);
    auto restored = complexPlan.ifft(full);
    foreach (i, v; z) enforce(abs(restored[i] - v) < 1e-12);
    enforce(complexPlan.tryFftInto(z, outBins, work) == FftStatus.success);
    enforce(outBins[] == full);
    enforce(complexPlan.tryFftInto(z, outBins, null) == FftStatus.insufficientWorkspace);
    enforce(complexPlan.tryFftInto(z, outBins, outBins) == FftStatus.overlap);
    enforce(!complexPlan.fftUnordered(outBins));
    enforce(outBins[] == full);
    enforce(complexPlan.tryIfftInto(outBins, outBins) == FftStatus.success);
    foreach (i, v; z) enforce(abs(outBins[i] - v) < 1e-12);
    enforce(realPlan.tryRfftInto(x, bins) == FftStatus.success);
    enforce(realPlan.tryIrfftInto(bins, back) == FftStatus.success);
    enforce(realPlan.tryIrfftInto(bins, back, null) == FftStatus.insufficientWorkspace);
    static assert(FftStatus.sizeof == 1);
    static assert(FftStatus.init == FftStatus.uninitialized);
    static assert(!__traits(compiles, { tryRfftInto(x, bins, null); }));
    static assert(!__traits(compiles, { realPlan.tryRfftInto(x, bins); }));
    static assert(__traits(compiles, { cast(void) realPlan.tryRfftInto(x, bins); }));
    static assert(__traits(compiles, { if (tryRfftInto(x, bins, null) == FftStatus.success) {} }));
    static assert(!__traits(compiles, { if (tryRfftInto(x, bins, null)) {} }));
    static assert(!__traits(compiles, { if (!realPlan.tryIrfftInto(bins, back, null)) {} }));
    foreach (i, v; x) enforce(abs(back[i] - v) < 1e-12);

    auto old = outBins;
    Sample[fftWorkspaceLength!double(7)] combined;
    enforce(tryFftInto(z, outBins, combined[1 .. $]) == FftStatus.insufficientWorkspace);
    enforce(tryIfftInto(z, outBins, combined[0 .. 1]) == FftStatus.insufficientWorkspace);
    enforce(outBins == old);
    enforce(tryFftInto(z, outBins, combined) == FftStatus.success);
    enforce(outBins[] == full);
    enforce(tryIfftInto(outBins, outBins) == FftStatus.success);
    foreach (i, v; z) enforce(abs(v - outBins[i]) < 1e-12);
    auto saved = bins.dup;
    enforce(tryRfftInto(x, bins, combined[0 .. 2]) == FftStatus.insufficientWorkspace);
    enforce(tryRfftInto(x, bins[1 .. $]) == FftStatus.lengthMismatch);
    enforce(bins == saved);
    enforce(tryIrfftInto(bins, back, combined[0 .. 2]) == FftStatus.insufficientWorkspace);
    enforce(tryRfftInto(x, bins) == FftStatus.success);
    enforce(tryIrfftInto(bins, back) == FftStatus.success);
    foreach (i, v; x) enforce(abs(v - back[i]) < 1e-12);
    Sample[8] overlapping;
    overlapping[] = Sample(1, 0);
    enforce(tryFftInto(overlapping[0 .. 7], overlapping[1 .. 8], combined) == FftStatus.overlap);
    enforce(complexPlan.tryFftInto(overlapping[0 .. 7], overlapping[1 .. 8], work) == FftStatus.overlap);
    foreach (v; overlapping) enforce(v == Sample(1, 0));
    enforce(!FftComplexPlan!double.init.hasUnordered);
    enforce(!complexPlan.hasUnordered);
    enforce(!complexPlan.ifftUnordered(z));
    auto eight = FftComplexPlan!double(8);
    enforce(failureOf(eight.fft(z)) == FftStatus.lengthMismatch);
    enforce(failureOf(eight.ifft(full)) == FftStatus.lengthMismatch);
    auto realEight = FftRealPlan!double(8);
    enforce(failureOf(realEight.rfft(x)) == FftStatus.lengthMismatch);
    Sample[5] five;
    five[] = Sample(0, 0);
    enforce(failureOf(realEight.irfft!9(five)) == FftStatus.lengthMismatch);
    enforce(failureOf(eight.irfft!9(five)) == FftStatus.lengthMismatch);
    enforce(realEight.irfft(five).length == 8);
    enforce(eight.hasUnordered);
    enforce(!eight.fftUnordered(z));
    enforce(eight.fftUnordered(overlapping));
    enforce(eight.ifftUnordered(overlapping));
    foreach (v; overlapping) enforce(v == Sample(1, 0));
    checkResults();
    checkComplexCopies();
    checkPreparation();
    checkSpecifications();
    checkThrowing();
}

private void checkPreparation() @safe
{
    import std.meta : AliasSeq;
    static foreach (Plan; AliasSeq!(FftRealPlan!double, FftComplexPlan!float))
    {{
        foreach (n; [size_t(0), size_t.max])
        {
            auto failed = Plan.tryCreate(n);
            enforce(failed.status == FftStatus.unsupportedLength && !failed.value.length);
            enforce(failureOf(Plan(n)) == failed.status);
            auto invalid = Plan.requirements(n);
            auto result = tryPrepareFft(invalid);
            enforce(result.status == FftStatus.invalidPlan && !result.value.length);
            enforce(failureOf(prepareFft(invalid)) == result.status);
        }
        foreach (n; [1, 7, 8])
        {
            const spec = Plan.requirements(n);
            auto created = Plan.tryCreate(n);
            auto prepared = tryPrepareFft(spec);
            static assert(is(typeof(prepared.value) == Plan));
            enforce(created.status == FftStatus.success && created.value.spec == spec);
            enforce(prepared.status == FftStatus.success && prepared.value.spec == spec);
            enforce(prepared.orThrow().spec == spec);
            enforce(prepared.status == FftStatus.success && prepared.orThrow().spec == spec);
            enforce(prepareFft(spec).spec == Plan(n).spec);
        }
    }}
}

// Dynamic complex transforms may overwrite their result, never the caller's input.
private void checkComplexCopies() @safe
{
    foreach (n; [1, 8, 15, 17])
    {
        auto plan = FftComplexPlan!double(n);
        auto input = new Sample[n];
        foreach (i, ref z; input) z = Sample(i + 1, 0.5 - i);
        const saved = input.dup;
        auto bins = plan.tryFft(input).orThrow();
        enforce(input == saved && bins.ptr !is input.ptr);
        const spectrum = bins.dup;
        auto back = tryIfft(bins).orThrow();
        enforce(bins == spectrum && back.ptr !is bins.ptr);
        foreach (i, z; back) enforce(abs(z - saved[i]) < 1e-12);
    }
}

private void checkResults() @safe
{
    double[] empty;
    auto invalid = FftRealPlan!double.init;
    auto p = FftRealPlan!double(8);
    auto cp = FftComplexPlan!double(8);
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    Sample[8] data;
    data[] = Sample(1, 0);
    auto fixed = p.tryRfft(x);
    static assert(is(typeof(fixed.value) == Sample[5]));
    enforce(fixed.status == FftStatus.success && fixed.value == rfft(x));
    auto dynamic = tryRfft(x[]);
    static assert(is(typeof(dynamic.value) == Sample[]));
    enforce(dynamic.status == FftStatus.success && dynamic.value == fixed.value[]);
    auto complexBins = cp.tryRfft(x[]);
    enforce(complexBins.status == FftStatus.success);
    foreach (i, v; dynamic.value) enforce(abs(complexBins.value[i] - v) < 1e-12);
    enforce(p.tryIrfft!8(fixed.value).orThrow() == irfft!8(fixed.value));
    enforce(tryIrfft(dynamic.value, 8).orThrow() == p.irfft(dynamic.value));
    enforce(cp.tryFft(data).orThrow() == tryFft(data).orThrow());
    enforce(cp.tryIfft(data).orThrow() == tryIfft(data).orThrow());
    enforce(tryFft(data[]).orThrow() == cp.fft(data[]));
    enforce(tryIfft(data[]).orThrow() == cp.ifft(data[]));

    auto bad = tryRfft(empty);
    enforce(bad.status == FftStatus.unsupportedLength && bad.value is null);
    enforce(failureOf(rfft(empty)) == bad.status);
    enforce(tryFft(data[0 .. 0]).status == FftStatus.unsupportedLength);
    enforce(tryIfft(data[0 .. 0]).status == FftStatus.unsupportedLength);
    enforce(tryIrfft(dynamic.value, size_t.max).status == FftStatus.unsupportedLength);
    enforce(tryIrfft(dynamic.value, 6).status == FftStatus.lengthMismatch);
    enforce(failureOf(irfft(dynamic.value, 6)) == FftStatus.lengthMismatch);
    enforce(invalid.tryRfft(x).status == FftStatus.invalidPlan);
    enforce(failureOf(invalid.rfft(x[])) == FftStatus.invalidPlan);
    enforce(p.tryIrfft!9(fixed.value).status == FftStatus.lengthMismatch);
    enforce(p.tryRfft(x[1 .. $]).status == FftStatus.lengthMismatch);
    enforce(cp.tryIfft(data[1 .. $]).status == FftStatus.lengthMismatch);
    enforce(cp.tryFft(data[1 .. $]).status == FftStatus.lengthMismatch);
}

// Compare the throwing and status APIs with contracts disabled.
private void checkThrowing() @safe
{
    double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    Sample[5] bins;
    bins[] = Sample(17, 1);
    const saved = bins;
    auto plan = FftRealPlan!double(8);
    auto invalid = FftRealPlan!double.init;
    auto spec = plan.spec;
    Sample[4] tables;
    enforce(spec.initialize(tables));
    void verify(FftStatus expected, FftStatus actual, FftStatus error)
    {
        enforce(actual == expected);
        enforce(error == actual);
        enforce(bins == saved);
    }
    verify(FftStatus.unsupportedLength, tryRfftInto(x[0 .. 0], bins),
        failureOf(rfftInto(x[0 .. 0], bins)));
    verify(FftStatus.invalidPlan, invalid.tryRfftInto(x, bins, null),
        failureOf(invalid.rfftInto(x, bins, null)));
    verify(FftStatus.lengthMismatch, plan.tryRfftInto(x[1 .. $], bins),
        failureOf(plan.rfftInto(x[1 .. $], bins)));
    verify(FftStatus.insufficientWorkspace, tryRfftInto(x, bins, null),
        failureOf(rfftInto(x, bins, null)));
    verify(FftStatus.insufficientTables, spec.tryRfftInto(tables[1 .. $], x, bins, null),
        failureOf(spec.rfftInto(tables[1 .. $], x, bins, null)));
    verify(FftStatus.overlap, spec.tryRfftInto(bins, x, bins, null),
        failureOf(spec.rfftInto(bins, x, bins, null)));

    spec.rfftInto(tables, x, bins, null);
    enforce(bins[0] == Sample(36, 0));
    double[8] back;
    Sample[4] work;
    spec.irfftInto(tables, bins, back, work);
    foreach (i, v; x) enforce(abs(v - back[i]) < 1e-12);
    rfftInto(x, bins);
    plan.irfftInto(bins, back);
    foreach (i, v; x) enforce(abs(v - back[i]) < 1e-12);

    auto cp = FftComplexPlan!double(8);
    auto cs = cp.spec;
    Sample[8] data, full, realWork;
    foreach (i, v; x) data[i] = Sample(v, -v);
    enforce(cs.initialize(tables));
    cs.fftInto(tables, data, full, null);
    cs.ifftInto(tables, full, full, null);
    foreach (i, v; data) enforce(abs(v - full[i]) < 1e-12);
    cs.rfftInto(tables, x, bins, realWork);
    cs.irfftInto(tables, bins, back, realWork);
    foreach (i, v; x) enforce(abs(v - back[i]) < 1e-12);
    Sample[fftWorkspaceLength!double(8)] workspace;
    fftInto(data, full, workspace);
    ifftInto(full, full, workspace);
    cp.fftInto(full, full);
    cp.ifftInto(full, full);
    foreach (i, v; data) enforce(abs(v - full[i]) < 1e-12);
    enforce(failureOf(fftInto(data, full, null)) == FftStatus.insufficientWorkspace);
    enforce(failureOf(ifftInto(data, full, null)) == FftStatus.insufficientWorkspace);
    enforce(failureOf(irfftInto(bins, back, null)) == FftStatus.insufficientWorkspace);
}

private void checkSpecifications() @safe
{
    enum c = FftComplexPlan!double.requirements(7);
    enum r = FftRealPlan!double.requirements(7);
    Sample[c.tableLength] tables;
    Sample[c.realScratchLength] work;
    Sample[7] input, output;
    Sample[4] bins;
    double[7] signal = [1, 2, 3, 4, 5, 6, 7];
    foreach (i, v; signal) input[i] = Sample(v, -v);
    const saved = input;
    tables[] = Sample(12, 1);
    output[] = Sample(3, 2);
    work[] = Sample(2, 1);
    enforce(!FftComplexSpec!double.init.initialize(tables));
    enforce(!FftRealSpec!double.init.initialize(tables));
    enforce(!c.initialize(tables[1 .. $]));
    enforce(!r.initialize(tables[1 .. $]));
    foreach (v; tables) enforce(v == Sample(12, 1));
    enforce(c.initialize(tables));
    auto coefficients = tables;
    enforce(c.tryFftInto(tables[1 .. $], input, output, work) == FftStatus.insufficientTables);
    enforce(c.tryFftInto(tables, tables, output, work) == FftStatus.overlap);
    enforce(c.tryIfftInto(tables, input, tables, work) == FftStatus.overlap);
    enforce(c.tryFftInto(tables, input, output, tables) == FftStatus.overlap);
    enforce(c.tryIfftInto(tables, input, output, null) == FftStatus.insufficientWorkspace);
    enforce(c.tryFftInto(tables, work[0 .. 7], work[1 .. 8], output) == FftStatus.overlap);
    enforce(c.tryRfftInto(tables, signal, bins, work[1 .. $]) == FftStatus.insufficientWorkspace);
    enforce(c.tryIrfftInto(tables, tables[0 .. 4], signal, work) == FftStatus.overlap);
    enforce(tables == coefficients && input == saved);
    foreach (v; output) enforce(v == Sample(3, 2));
    foreach (v; work) enforce(v == Sample(2, 1));
    enforce(c.tryFftInto(tables, input, output, work) == FftStatus.success);
    enforce(input == saved && output == fft(input));
    enforce(c.tryIfftInto(tables, output, output, work) == FftStatus.success);
    foreach (i, v; output) enforce(abs(v - saved[i]) < 1e-12);
    enforce(c.tryRfftInto(tables, signal, bins, work) == FftStatus.success);
    enforce(c.tryIrfftInto(tables, bins, signal, work) == FftStatus.success);
    enforce(tables == coefficients);
    enforce(r.initialize(tables));
    coefficients = tables;
    enforce(r.tryRfftInto(tables, signal, tables[0 .. 4], work) == FftStatus.overlap);
    enforce(r.tryIrfftInto(tables[1 .. $], bins, signal, work) == FftStatus.insufficientTables);
    enforce(r.tryIrfftInto(tables, bins, signal, work[1 .. $]) == FftStatus.insufficientWorkspace);
    enforce(r.tryRfftInto(tables, signal, bins, work) == FftStatus.success);
    enforce(r.tryIrfftInto(tables, bins, signal, work) == FftStatus.success);
    foreach (i, v; signal) enforce(abs(v - saved[i].re) < 1e-12);
    enforce(tables == coefficients);
}
