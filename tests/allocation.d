module allocation;
import dfft;
import core.lifetime : move;
import std.experimental.allocator : dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;
import std.complex : Complex, abs;
import std.math : abs;
import core.memory : GC;

private R success(R)(FftResult!R result, size_t expected) @safe pure nothrow @nogc
{
    assert(result.status == FftStatus.success);
    assert(result.value.length == expected);
    return result.value;
}

private void check(T, size_t n)() @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    T[n] signal;
    Z[n] data;
    foreach (i; 0 .. n)
    {
        signal[i] = T(i == n - 1);
        data[i] = Z(signal[i], -signal[i]);
    }
    const original = signal;
    const copy = data;
    auto bins = rfft(signal);
    auto full = fft(data);
    static assert(is(typeof(bins) == Z[n / 2 + 1]));
    static assert(is(typeof(full) == Z[n]));
    static assert(!__traits(compiles, irfft!(n + 2)(bins)));
    assert(signal == original && data == copy);
    assert(abs(bins[0].re - 1) < 100 * T.epsilon);
    assert(abs(full[0] - Z(1, -1)) < 100 * T.epsilon);
    const spectrum = bins;
    const entire = full;
    assert(success(tryRfft(signal), n / 2 + 1) == bins);
    assert(success(tryFft(data), data.length) == full);
    assert(tryIrfft!n(spectrum).status == FftStatus.success);
    assert(tryIfft(entire).status == FftStatus.success);
    auto realBack = irfft!n(spectrum);
    auto complexBack = ifft(entire);
    static assert(is(typeof(realBack) == T[n]));
    static assert(is(typeof(complexBack) == Z[n]));
    foreach (i; 0 .. n)
    {
        assert(abs(realBack[i] - signal[i]) < 100 * T.epsilon);
        assert(abs(complexBack[i] - data[i]) < 100 * T.epsilon);
    }
}

private void checkPrepared(T, size_t n)() @safe
{
    alias Z = Complex!T;
    auto realPlan = FftRealPlan!T(n);
    auto complexPlan = FftComplexPlan!T(n);
    T[n] x;
    x[] = 0;
    x[n - 1] = 1;
    const bins = realPlan.rfft(x);
    static assert(is(typeof(bins) == const(Z[n / 2 + 1])));
    static assert(is(typeof(realPlan.rfft(x[])) == Z[]));
    static assert(is(typeof(realPlan.irfft(bins)) == T[]));
    static assert(!__traits(compiles, realPlan.irfft!(n + 2)(bins)));
    auto back = realPlan.irfft!n(bins);
    static void checkFixed(ref const FftRealPlan!T p, ref T[n] input) @safe pure nothrow @nogc
    {
        auto forward = p.tryRfft(input);
        static assert(is(typeof(forward.value) == Z[n / 2 + 1]));
        assert(forward.status == FftStatus.success);
        auto inverse = p.tryIrfft!n(forward.value);
        static assert(is(typeof(inverse.value) == T[n]));
        assert(inverse.status == FftStatus.success);
    }
    checkFixed(realPlan, x);
    static assert(is(typeof(back) == T[n]));
    auto half = complexPlan.rfft(x);
    auto other = complexPlan.irfft!n(half);
    static assert(is(typeof(half) == Z[n / 2 + 1]));
    static assert(is(typeof(other) == T[n]));
    Z[n] data;
    foreach (i, v; x) data[i] = Z(v, -v);
    auto full = complexPlan.fft(data);
    auto restored = complexPlan.ifft(full);
    static assert(is(typeof(full) == Z[n]) && is(typeof(restored) == Z[n]));
    static assert(is(typeof(complexPlan.fft(data[])) == Z[]));
    static assert(is(typeof(complexPlan.ifft(full[])) == Z[]));
    foreach (i, v; x)
    {
        assert(abs(v - back[i]) < 100 * T.epsilon);
        assert(abs(v - other[i]) < 100 * T.epsilon);
        assert(abs(data[i] - restored[i]) < 100 * T.epsilon);
    }
}

private void checkDynamic() @safe
{
    immutable double[8] signal = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = rfft(signal);
    static assert(is(typeof(bins) == Sample[5]));
    static assert(is(typeof(rfft([1.0, 2.0])) == Sample[2]));
    auto dynamicBins = rfft(signal[]);
    static assert(is(typeof(dynamicBins) == Sample[]));
    assert(dynamicBins == bins[]);
    auto back = irfft(bins, signal.length);
    static assert(is(typeof(back) == double[]));
    foreach (i, x; back) assert(abs(x - signal[i]) < 1e-12);
    auto complexBins = fft(bins[]);
    static assert(is(typeof(complexBins) == Sample[]));
    assert(complexBins == fft(bins)[]);
    auto values = ifft(complexBins);
    static assert(is(typeof(values) == Sample[]));
    assert(values == ifft(fft(bins))[]);
}

private void checkWorkspace(T, size_t n)() @system
{
    alias Z = Complex!T;
    enum spec = FftRealPlan!T.requirements(n);
    enum forwardBytes = (spec.tableLength + spec.forwardScratchLength) * Z.sizeof;
    enum inverseBytes = (spec.tableLength + spec.scratchLength) * Z.sizeof;
    T[n] signal;
    signal[] = 0;
    signal[1] = 1;
    const before = GC.allocatedInCurrentThread;
    auto bins = rfft(signal);
    const middle = GC.allocatedInCurrentThread;
    auto back = irfft!n(bins);
    const after = GC.allocatedInCurrentThread;
    static assert(is(typeof(back) == T[n]));
    assert((middle > before) == (forwardBytes > 32 * 1024));
    assert((after > middle) == (inverseBytes > 32 * 1024));
    foreach (i, x; back) assert(abs(x - signal[i]) < 100 * T.epsilon);

    auto plan = prepareFft(spec);
    const ready = GC.allocatedInCurrentThread;
    auto prepared = plan.rfft(signal);
    const transformed = GC.allocatedInCurrentThread;
    auto restored = plan.irfft!n(prepared);
    const finished = GC.allocatedInCurrentThread;
    assert((transformed > ready) == (spec.forwardScratchLength * Z.sizeof > 32 * 1024));
    assert((finished > transformed) == (spec.scratchLength * Z.sizeof > 32 * 1024));
    foreach (i, x; restored) assert(abs(x - signal[i]) < 100 * T.epsilon);
}

private void checkComplexHeap() @system
{
    Sample[511] signal;
    signal[] = Sample(0, 0);
    signal[1] = Sample(1, -1);
    const before = GC.allocatedInCurrentThread;
    auto bins = fft(signal);
    const middle = GC.allocatedInCurrentThread;
    auto back = ifft(bins);
    assert(middle > before && GC.allocatedInCurrentThread > middle);
    foreach (i, z; back) assert(abs(z - signal[i]) < 1e-12);
}

private void checkAllocator(A)(ref A allocator) @system nothrow @nogc
{
    double[22] x;
    x[] = 0;
    x[1] = 1;
    auto bins = success(tryMakeRfft(allocator, x), x.length / 2 + 1);
    scope(exit) allocator.dispose(bins);
    auto back = success(tryMakeIrfft(allocator, bins, x.length), x.length);
    scope(exit) allocator.dispose(back);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}

private void checkFailures() @system nothrow @nogc
{
    static assert(rfftWorkspaceLength!double(0) == size_t.max);
    static assert(irfftWorkspaceLength!float(size_t.max) == size_t.max);
    static assert(irfftWorkspaceLength!double(1) == 0);
    double[22] x;
    Sample[12] bins;
    x[] = 1;
    bins[] = Sample(1, 0);
    // Enough for either result, but never enough for the workspace.
    InSituRegion!(bins.sizeof, Sample.alignof) small;
    auto failed = tryMakeRfft(small, x);
    assert(failed.status == FftStatus.insufficientWorkspace && failed.value is null);
    assert(tryMakeIrfft(small, bins, x.length).status == FftStatus.insufficientWorkspace);
    assert(tryMakeIrfft(small, bins, 7).status == FftStatus.lengthMismatch);
    auto reclaimed = small.allocate(bins.sizeof);
    assert(reclaimed.length == bins.sizeof);
    assert(tryMakeRfft(small, x).status == FftStatus.insufficientStorage);
    small.deallocate(reclaimed);

    // Exactly one result fits and a singleton has no workspace.
    InSituRegion!(Sample.sizeof, Sample.alignof) single;
    auto dc = success(tryMakeRfft(single, x[0 .. 1]), 1);
    assert(dc[0] == Sample(1, 0));
    single.dispose(dc);
}

private struct TrackingAllocator
{
    enum alignment = Mallocator.alignment;
    size_t requests, releases;
    bool failWorkspace;

    void[] allocate(size_t bytes)
    {
        ++requests;
        if (failWorkspace && requests == 2) throw new Exception("workspace");
        return Mallocator.instance.allocate(bytes);
    }

    bool deallocate(void[] memory)
    {
        ++releases;
        return Mallocator.instance.deallocate(memory);
    }
}

private void checkCleanup()
{
    TrackingAllocator allocator;
    float[8] x;
    x[] = 1;
    auto bins = makeRfft(allocator, x);
    static assert(is(typeof(bins) == Complex!float[]));
    assert(bins.length == 5 && allocator.requests == 2 && allocator.releases == 1);
    auto back = makeIrfft(allocator, bins, x.length);
    static assert(is(typeof(back) == float[]));
    assert(back == x[] && allocator.requests == 4 && allocator.releases == 2);
    allocator.dispose(back);
    allocator.dispose(bins);
    assert(allocator.releases == 4);

    auto plan = prepareFft(FftComplexPlan!float.requirements(8));
    assert(plan.length == 8 && !plan.scratchLength);
    Complex!float[8] data;
    data[] = Complex!float(1, 0);
    auto full = plan.makeFft(allocator, data);
    assert(allocator.requests == 5 && allocator.releases == 4);
    assert(plan.tryMakeIfft(allocator, full[1 .. $]).status == FftStatus.lengthMismatch);
    try
    {
        plan.makeIfft(allocator, full[1 .. $]);
        assert(0);
    }
    catch (FftException e) { assert(e.status == FftStatus.lengthMismatch); }
    assert(allocator.requests == 5);
    auto restored = makeIfft(allocator, full);
    assert(restored == data[]);
    auto again = makeFft(allocator, restored);
    assert(again == full);
    allocator.dispose(again);
    allocator.dispose(restored);
    allocator.dispose(full);
    assert(allocator.requests == allocator.releases);
    assert(tryPrepareFft(FftRealSpec!float.init).status == FftStatus.invalidPlan);

    InSituRegion!16 tiny;
    try
    {
        makeRfft(tiny, x);
        assert(0);
    }
    catch (FftException e) { assert(e.status == FftStatus.insufficientStorage); }

    TrackingAllocator failing;
    failing.failWorkspace = true;
    try
    {
        cast(void) tryMakeRfft(failing, x);
        assert(0);
    }
    catch (Exception e)
    {
        assert(e.msg == "workspace" && failing.releases == 1);
    }
    failing = TrackingAllocator.init;
    failing.failWorkspace = true;
    try
    {
        makeRfft(failing, x);
        assert(0);
    }
    catch (Exception e)
    {
        assert(e.msg == "workspace" && failing.releases == 1);
    }
}

// Storage travels inside the value. Returning, copying or moving a plan
// must not leave it pointing into the original object's static array.
private struct InlineTables(Z, size_t capacity)
{
    private Z[capacity] data;
    this(size_t count) @safe pure nothrow @nogc
    {
        // An undersized array lets the factory report a short allocation.
    }
    inout(Z)[] opIndex() inout return scope @safe pure nothrow @nogc
    {
        return data[];
    }
}

// Instrument a move-only C heap owner. Only this type knows how to free
// its storage. Restrict creation and destruction to system code.
private struct HeapTables(Z)
{
    import core.stdc.stdlib : malloc, free;
    static size_t allocated, freed;
    private Z[] data;
    @disable this(this);

    this(size_t count) @system nothrow @nogc
    {
        if (!count || count > size_t.max / Z.sizeof) return;
        auto ptr = cast(Z*) malloc(count * Z.sizeof);
        if (!ptr) return;
        data = ptr[0 .. count];
        ++allocated;
    }

    ~this() @system nothrow @nogc
    {
        if (data.length)
        {
            free(data.ptr);
            ++freed;
        }
    }

    inout(Z)[] opIndex() inout return scope @safe pure nothrow @nogc
    {
        return data;
    }
}

private void checkQueries(P)(ref const P plan) @safe pure nothrow @nogc
{
    assert(P.supports(plan.length));
    assert(plan.spec == P.requirements(plan.length));
    assert(plan.bins == plan.spec.bins);
    assert(plan.forwardScratchLength == plan.spec.forwardScratchLength);
    assert(plan.scratchLength == plan.spec.scratchLength);
    static if (is(typeof(plan.spec) == FftComplexSpec!double))
    {
        assert(plan.realBins == plan.spec.realBins);
        assert(plan.realScratchLength == plan.spec.realScratchLength);
    }
}

private void checkPlanInterface(size_t n)() @safe
{
    auto cp = FftComplexPlan!double(n);
    auto rp = FftRealPlan!double(n);
    alias Tables = InlineTables!(Sample, 128);
    auto original = prepareFft!Tables(cp.spec);
    auto owned = original;
    destroy(original);
    auto realOwned = prepareFft!Tables(rp.spec);
    checkQueries(cp);
    checkQueries(rp);
    checkQueries(owned);
    checkQueries(realOwned);
    assert(owned.spec == cp.spec && realOwned.spec == rp.spec);
    assert(owned.hasUnordered == cp.hasUnordered);
    Sample[n] data;
    foreach (i, ref v; data) v = Sample(i + 1, 1);
    const saved = data;
    auto expected = data;
    assert(!owned.fftUnordered(data[1 .. $]));
    assert(!owned.ifftUnordered(data[1 .. $]));
    assert(data == saved);
    assert(owned.fftUnordered(data) == cp.fftUnordered(expected));
    assert(data == expected);
    assert(owned.ifftUnordered(data) == cp.ifftUnordered(expected));
    foreach (i, v; data) assert(abs(v - saved[i]) < 1e-12);
}

private void checkInlineResults() @safe
{
    enum spec = FftRealPlan!double.requirements(8);
    auto plan = prepareFft!(InlineTables!(Sample, spec.tableLength()))(spec);
    immutable double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = plan.rfft(x);
    static assert(is(typeof(bins) == Sample[5]));
    auto back = plan.irfft!8(bins);
    foreach (i, v; back) assert(abs(v - x[i]) < 1e-12);
}

private void checkOwners() @system nothrow @nogc
{
    enum spec = FftRealPlan!double.requirements(22);
    alias Inline = InlineTables!(Sample, spec.tableLength());
    auto original = success(tryPrepareFft!Inline(spec), spec.length);
    auto plan = original;
    destroy(original);
    double[22] x;
    x[] = 1;
    auto bins = success(plan.tryMakeRfft(Mallocator.instance, x), x.length / 2 + 1);
    scope(exit) Mallocator.instance.dispose(bins);
    auto back = success(plan.tryMakeIrfft(Mallocator.instance, bins), x.length);
    scope(exit) Mallocator.instance.dispose(back);
    foreach (v; back) assert(abs(v - 1) < 1e-12);
    auto shortPlan = tryPrepareFft!(InlineTables!(Sample, 1))(spec);
    assert(shortPlan.status == FftStatus.insufficientTables && !shortPlan.value.length);
    auto failure = tryPrepareFft!(InlineTables!(Sample, 1))(FftComplexPlan!double.requirements(8));
    assert(failure.status == FftStatus.insufficientTables);
    auto invalid = failure.value;
    auto single = tryPrepareFft!(InlineTables!(Sample, 0))(FftComplexPlan!double.requirements(1));
    assert(single.status == FftStatus.success && single.value.length == 1);
    Sample[8] untouched;
    untouched[] = Sample(2, 1);
    assert(!invalid.hasUnordered && !invalid.fftUnordered(untouched));
    assert(!invalid.ifftUnordered(untouched));
    foreach (v; untouched) assert(v == Sample(2, 1));
    {
        auto heap = tryPrepareFft!HeapTables(FftComplexPlan!double.requirements(8));
        assert(heap.status == FftStatus.success && heap.value.length == 8);
        auto moved = move(heap.value);
        Sample[8] data;
        data[] = Sample(1, 0);
        assert(moved.fftUnordered(data));
        assert(data[0] == Sample(8, 0));
        assert(moved.ifftUnordered(data));
        auto spectrum = success(moved.tryMakeFft(Mallocator.instance, data), data.length);
        scope(exit) Mallocator.instance.dispose(spectrum);
        auto restored = success(moved.tryMakeIfft(Mallocator.instance, spectrum), data.length);
        scope(exit) Mallocator.instance.dispose(restored);
        assert(restored == data[]);
        Sample[5] half;
        Sample[8] work;
        assert(moved.tryRfftInto(x[0 .. 8], half, work) == FftStatus.success);
        assert(moved.tryIrfftInto(half, x[0 .. 8], work) == FftStatus.success);
    }
    assert(HeapTables!Sample.allocated == 1 && HeapTables!Sample.freed == 1);
}

private HeapTables!Z shortTables(Z)(size_t count) @system nothrow @nogc
{
    assert(count > 1);
    return HeapTables!Z(count - 1);
}

private InlineTables!(Z, 1) throwingTables(Z)(size_t count)
{
    throw new Exception("table owner");
}

private void checkPreparation() @system
{
    import std.meta : AliasSeq;
    alias Owner = HeapTables!Sample;
    enum spec = FftComplexPlan!double.requirements(8);
    auto allocated = Owner.allocated;
    auto freed = Owner.freed;
    auto shortResult = tryPrepareFft!shortTables(spec);
    assert(shortResult.status == FftStatus.insufficientTables);
    assert(shortResult.value.length == 0);
    try
    {
        shortResult.orThrow();
        assert(0);
    }
    catch (FftException e) { assert(e.status == FftStatus.insufficientTables); }
    assert(shortResult.status == FftStatus.insufficientTables);
    assert(Owner.allocated == allocated + 1 && Owner.freed == freed + 1);
    try
    {
        prepareFft!shortTables(spec);
        assert(0);
    }
    catch (FftException e) { assert(e.status == FftStatus.insufficientTables); }
    assert(Owner.allocated == allocated + 2 && Owner.freed == freed + 2);
    {
        auto result = tryPrepareFft!HeapTables(spec);
        auto plan = result.orThrow();
        assert(plan.length == 8);
        assert(result.status == FftStatus.uninitialized && !result.value.length);
        try
        {
            result.orThrow();
            assert(0);
        }
        catch (FftException e) { assert(e.status == FftStatus.uninitialized); }
        Sample[8] data;
        data[] = Sample(1, 0);
        assert(plan.fftUnordered(data) && data[0] == Sample(8, 0));
        assert(Owner.allocated == allocated + 3 && Owner.freed == freed + 2);
        auto ordinary = prepareFft!HeapTables(spec);
        assert(ordinary.spec == plan.spec);
    }
    assert(Owner.allocated == allocated + 4 && Owner.freed == freed + 4);
    // Reject invalid specifications before asking the factory for storage.
    assert(tryPrepareFft!throwingTables(FftRealSpec!double.init).status == FftStatus.invalidPlan);
    static foreach (operation; AliasSeq!(prepareFft, tryPrepareFft))
    {
        try
        {
            cast(void) operation!throwingTables(spec);
            assert(0);
        }
        catch (Exception e) { assert(e.msg == "table owner"); }
    }
}

// A backend may own a noncopyable handle and call a system library.
private void checkExternalOwner()
{
    static struct Kernel
    {
        @disable this(this);
        @disable void opAssign(Kernel other);
        enum inPlace = false;
        static int live;
        private bool owns;
        static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1; }
        this(size_t n) @safe nothrow @nogc
        {
            assert(n == 1);
            owns = true;
            live++;
        }
        ~this() @safe nothrow @nogc { if (owns) live--; }
        void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y)
            const @system nothrow @nogc
        {
            y[0] = x[0];
        }
    }

    scope (exit) assert(Kernel.live == 0);
    auto plan = FftComplexPlan!(double, Kernel)(1);
    assert(Kernel.live == 1);
    Sample[1] input = [Sample(4, 2)], output;
    static assert(!__traits(compiles, () @safe { plan.fftInto(input, output, null); }));
    auto allocator = Mallocator.instance;
    auto bins = plan.makeFft(allocator, input);
    scope (exit) allocator.dispose(bins);
    assert(bins == input[]);

    auto result = FftRealPlan!(double, Kernel).tryCreate(1);
    auto realPlan = result.orThrow();
    assert(Kernel.live == 2 && result.status == FftStatus.uninitialized);
    auto signal = realPlan.makeIrfft(allocator, bins);
    scope (exit) allocator.dispose(signal);
    assert(signal[0] == 4);
}

// Model a reference-counted foreign handle. Constructing a new plan should
// never call the retain hook. Copying an existing result should call it once.
private struct TrackedKernel
{
    enum inPlace = false;
    static int acquired, retained, released;
    private bool owns;

    static bool supports(size_t n) @safe pure nothrow @nogc { return n == 1 || n == 2; }

    this(size_t n) @safe
    {
        acquired++;
        scope (failure) released++;
        if (n == 2) throw new Exception("kernel setup");
        owns = true;
    }

    this(this) @system
    {
        if (owns) retained++;
    }

    ~this() @safe
    {
        if (owns) released++;
    }

    void execute(bool inverse)(scope const(Sample)[] x, scope Sample[] y)
        const @safe nothrow @nogc
    {
        assert(owns);
        y[0] = x[0];
    }
}

private void checkBackendLifetime()
{
    import dfft.backend : BackendPlan;
    alias K = TrackedKernel;
    alias Low = BackendPlan!(double, K);
    alias C = FftComplexPlan!(double, K);
    alias R = FftRealPlan!(double, K);
    K.acquired = K.retained = K.released = 0;
    {
        auto low = Low(1);
        auto direct = C(1);
        auto result = R.tryCreate(1);
        assert(low.length == 1 && direct.length == 1);
        assert(result.status == FftStatus.success && result.value.length == 1);
        assert(K.acquired == 3 && !K.retained && !K.released);
        static assert(!__traits(compiles, () @safe { auto copy = result.orThrow(); }));
        {
            auto copy = result.orThrow();
            assert(copy.length == 1 && K.retained == 1 && !K.released);
        }
        assert(K.released == 1 && result.status == FftStatus.success);
        double[1] x = [5];
        assert(result.value.rfft(x)[0] == Sample(5, 0));
    }
    assert(K.released == 4);
    assert(C.tryCreate(3).status == FftStatus.unsupportedLength);
    assert(R.tryCreate(size_t.max).status == FftStatus.unsupportedLength);
    assert(K.acquired == 3 && K.released == 4);
    foreach (checked; [false, true])
    {
        try
        {
            if (checked) cast(void) C.tryCreate(2);
            else cast(void) R(2);
            assert(0);
        }
        catch (Exception e) { assert(e.msg == "kernel setup"); }
        assert(K.acquired + K.retained == K.released);
    }
    assert(K.acquired == 5 && K.retained == 1 && K.released == 6);
}

void main()
{
    checkExternalOwner();
    checkBackendLifetime();
    static foreach (n; [1, 7, 8, 11, 22]) checkPlanInterface!n();
    checkOwners();
    checkPreparation();
    checkInlineResults();
    checkCleanup();
    checkFailures();
    checkAllocator(Mallocator.instance);
    InSituRegion!4096 region;
    checkAllocator(region);
    static foreach (n; [1, 2, 7, 8, 9, 22, 97, 240])
    {
        check!(float, n)();
        check!(double, n)();
        checkPrepared!(float, n)();
        checkPrepared!(double, n)();
    }
    checkDynamic();
    checkComplexHeap();
    static foreach (n; [511, 512, 513, 2048, 4096, 8192])
        checkWorkspace!(double, n)();
    checkWorkspace!(float, 511)();
}
