// Consumer tests of the experimental factory, separate from the module
// so that its owner and constructor really are private to the factory.
module prepare_check;

import dfft;
import prepare;
import core.memory : GC;
import core.lifetime : move;
import std.complex : Complex, abs;
import std.math : abs;
version (MirRC)
{
    import mir.rc.array : RCArray;
    import mir.ndslice.allocation : rcslice;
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

private void realRoundTrip(T, P)(ref const P plan, scope T[] x,
    scope Complex!T[] bins, scope Complex!T[] work) @safe pure nothrow @nogc
{
    assert(plan.spec.length == x.length);
    foreach (j; 0 .. 3)
    {
        const pos = j % x.length;
        x[] = 0;
        x[pos] = 1;
        plan.forward(x, bins, work[0 .. plan.spec.forwardScratchLength]);
        assert(abs(bins[0].re - 1) < 100 * T.epsilon);
        plan.inverse(bins, x, work);
        foreach (i, v; x) assert(abs(v - T(i == pos)) < 100 * T.epsilon);
    }
}

private auto inlinePlan() @safe pure nothrow @nogc
{
    enum spec = GeneralRealPlan!double.requirements(22);
    alias Tables(Z) = InlineTables!(Z, spec.tableLength());
    return prepareFft!Tables(spec);
}

private void checkInline() @safe pure nothrow @nogc
{
    enum spec = GeneralRealPlan!double.requirements(22);
    auto original = inlinePlan();
    static assert(!__traits(compiles, original.tables));
    static assert(!__traits(compiles, prepareFft!(Sample[])(spec)));
    static assert(!__traits(compiles, prepareFft!InlineTables(spec)));
    static assert(!__traits(compiles, prepareFft!(InlineTables!(Complex!float, 52))(spec)));
    static assert(!__traits(compiles, prepareFft!original(spec)));
    static assert(!__traits(compiles, prepareFft(spec, original)));
    auto copy = original;
    original = typeof(original).init;
    double[22] x;
    Sample[spec.bins] bins;
    Sample[spec.scratchLength] work;
    realRoundTrip(copy, x[], bins[], work[]);
    auto shortPlan = prepareFft!(InlineTables!(Sample, spec.tableLength - 1))(spec);
    assert(!shortPlan.spec.length);
}

// Passing static arrays directly must update the caller's storage.
private void checkArrays() @safe
{
    auto realPlan = prepareFft(GeneralRealPlan!double.requirements(4));
    double[4] x = [1, 2, 3, 4];
    Sample[3] bins;
    Sample[2] work;
    realPlan.forward(x, bins);
    assert(bins[0] == Sample(10, 0));
    x[] = 0;
    realPlan.inverse(bins, x, work);
    assert(x[] == [1.0, 2, 3, 4]);

    auto complexPlan = prepareFft(GeneralPlan!double.requirements(4));
    Sample[4] data;
    data[] = Sample(1, 0);
    complexPlan.forward(data);
    assert(data[0] == Sample(4, 0) && data[1] == Sample(0, 0));
    complexPlan.inverse(data);
    foreach (z; data) assert(z == Sample(1, 0));
}

version (MirRC)
{
    private auto retain() @safe @nogc
    {
        enum spec = GeneralRealPlan!double.requirements(22);
        auto plan = prepareFft!RCArray(spec);
        auto copy = plan;
        plan = typeof(plan).init;
        return copy;
    }

    private void checkRC() @safe @nogc
    {
        auto plan = retain();
        double[22] x;
        Sample[12] bins;
        Sample[35] work;
        realRoundTrip(plan, x[], bins[], work[]);
    }

    private void checkVectors(T)() @safe @nogc
    {
        import mir.ndslice.dynamic : strided;
        alias Z = Complex!T;
        enum spec = GeneralRealPlan!T.requirements(22);
        auto plan = prepareFft!rcslice(spec);
        assert(plan.spec.length == spec.length);
        auto signal = RCArray!T(spec.length);
        auto bins = rcslice!Z(spec.bins + 2);
        auto work = rcslice!Z(spec.scratchLength);
        bins[0] = bins[spec.bins + 1] = Z(7, 0);
        auto middle = bins[1 .. spec.bins + 1];
        T[spec.length] output;
        Z[spec.scratchLength] scratch;
        auto matrix = rcslice!T(2, 11);
        static assert(!__traits(compiles, plan.forward(matrix, middle, work)));
        static assert(!__traits(compiles, plan.forward(signal, bins.strided(2), work)));
        foreach (j; 0 .. 3)
        {
            foreach (i, ref x; signal[]) x = T(i == j);
            const input = signal.asSlice;
            plan.forward(input, middle, scratch);
            assert(abs(middle[0].re - 1) < 100 * T.epsilon);
            plan.inverse(middle, output, work);
            foreach (i, v; output) assert(abs(v - T(i == j)) < 100 * T.epsilon);
            plan.forward(output, middle, work);
            plan.inverse(middle, signal, work);
            foreach (i, v; signal[]) assert(abs(v - T(i == j)) < 100 * T.epsilon);
            assert(bins[0] == Z(7, 0) && bins[spec.bins + 1] == Z(7, 0));
        }

        auto small = prepareFft!RCArray(GeneralPlan!T.requirements(4));
        auto data = rcslice!Z(4);
        foreach (ref z; data.lightScope.field) z = Z(1, 0);
        small.forward(data);
        assert(data[0] == Z(4, 0));
        small.inverse(data);
        foreach (z; data.lightScope.field) assert(z == Z(1, 0));
    }
}

private void checkResults(T)() @safe
{
    alias Z = Complex!T;
    enum FftRealSpec!T r = FftRealPlan!T.requirements(7);
    enum FftComplexSpec!T c = FftComplexPlan!T.requirements(7);
    auto p = FftRealPlan!T(r.length);
    auto q = FftComplexPlan!T(c.length);
    static assert(is(typeof(p) == typeof(prepareFft(r))));
    static assert(is(typeof(q) == typeof(prepareFft(c))));
    assert(!FftRealPlan!T(0).spec.length);
    T[r.length] input;
    input[] = 0;
    input[1] = 1;
    Z[r.scratchLength] work;
    Z[c.scratchLength] scratch;
    auto bins = rfft(p, input, work);
    static assert(is(typeof(bins) == Z[]));
    auto samples = prepare.irfft!(T[])(p, bins, work);
    foreach (i, v; samples) assert(abs(v - T(i == 1)) < 100 * T.epsilon);
    assert(input[1] == 1);

    Z[c.length] data;
    data[] = Z(0, 0);
    data[1] = Z(1, -1);
    auto spectrum = fft(q, data, scratch);
    auto values = ifft(q, spectrum, scratch);
    assert(data[1] == Z(1, -1));
    foreach (i, v; values) assert(abs(v - data[i]) < 100 * T.epsilon);
    version (MirRC)
    {
        auto x = rcslice!T(r.length);
        foreach (i, v; input) x[i] = v;
        auto native = rfft(p, x, work);
        static assert(is(typeof(native) == Z[]));
        assert(native == bins);
    }
}

version (MirRC)
private void checkRCResults(T)() @safe @nogc
{
    alias Z = Complex!T;
    enum spec = FftRealPlan!T.requirements(22);
    auto plan = FftRealPlan!(T, RCArray)(spec.length);
    static assert(is(typeof(plan) == typeof(prepareFft!RCArray(spec))));
    T[spec.length] x;
    x[] = 0;
    x[2] = 1;
    Z[spec.scratchLength] work;
    auto bins = rfft!rcslice(plan, x, work);
    static assert(is(typeof(bins) == typeof(rcslice!Z(spec.bins))));
    auto back = irfft!RCArray(plan, bins, work);
    static assert(is(typeof(back) == RCArray!T));
    plan = typeof(plan).init;
    assert(abs(bins[0].re - 1) < 100 * T.epsilon);
    foreach (i, v; back[]) assert(abs(v - x[i]) < 100 * T.epsilon);
    auto q = FftComplexPlan!(T, rcslice)(4);
    Z[4] z;
    z[] = Z(1, 0);
    auto transformed = fft!rcslice(q, z, work);
    auto recovered = ifft!rcslice(q, transformed, work);
    assert(transformed[0] == Z(4, 0));
    foreach (i, v; z) assert(recovered[i] == v && v == Z(1, 0));
}

private void checkHeap() @system @nogc
{
    alias Owner = HeapTables!Sample;
    enum spec = GeneralRealPlan!double.requirements(22);
    auto invalid = prepareFft!Owner(GeneralRealPlan!double.requirements(0));
    assert(!invalid.spec.length);
    auto singleton = prepareFft!Owner(GeneralRealPlan!double.requirements(1));
    assert(singleton.spec.length == 1 && !Owner.allocated);
    {
        auto p = prepareFft!HeapTables(spec);
        static assert(is(typeof(p) == typeof(prepareFft!Owner(spec))));
        static assert(!__traits(compiles, { auto duplicate = p; }));
        auto transferred = move(p);
        assert(!p.spec.length && Owner.allocated == 1 && !Owner.freed);
        double[22] x;
        Sample[spec.bins] bins;
        Sample[spec.scratchLength] work;
        realRoundTrip(transferred, x[], bins[], work[]);
    }
    assert(Owner.allocated == 1 && Owner.freed == 1);
    {
        auto plan = inlinePlan();
        double[spec.length] x;
        x[] = 1;
        Sample[spec.scratchLength] work;
        auto bins = rfft!HeapTables(plan, x, work);
        assert(Owner.allocated == 2 && Owner.freed == 1);
        assert(abs(bins[][0].re - spec.length) < 1e-12);
        auto shortBins = rfft!(InlineTables!(Sample, 1))(plan, x, work);
        assert(shortBins[].length == 1);
    }
    assert(Owner.allocated == 2 && Owner.freed == 2);
}

private void compare(T, alias Owner)()
{
    alias Z = Complex!T;
    foreach (n; [1, 2, 7, 16, 22, 97, 240, 1024])
    {
        const r = GeneralRealPlan!T.requirements(n);
        const c = GeneralPlan!T.requirements(n);
        auto x = new T[n], bins = new Z[r.bins], work = new Z[r.scratchLength];
        auto z = new Z[n], scratch = new Z[c.scratchLength];
        auto a = prepareFft!Owner(r);
        auto b = prepareFft!Owner(c);
        static if (__traits(isTemplate, Owner) && is(Owner!Z))
        {
            static assert(is(typeof(a) == typeof(prepareFft!(Owner!Z)(r))));
            static assert(is(typeof(b) == typeof(prepareFft!(Owner!Z)(c))));
        }
        auto sharedReal = a;
        auto sharedComplex = b;
        a = typeof(a).init;
        b = typeof(b).init;
        z[] = Z(0, 0);
        z[$-1] = Z(2, -1);
        auto expected = fft(z);
        const before = GC.allocatedInCurrentThread;
        realRoundTrip(sharedReal, x, bins, work);
        sharedComplex.forward(z, scratch);
        assert(z == expected);
        sharedComplex.inverse(z, scratch);
        foreach (i, v; z)
            assert(abs(v - (i == n-1 ? Z(2, -1) : Z(0, 0))) < 100 * T.epsilon);
        assert(GC.allocatedInCurrentThread == before);
    }
}

void main()
{
    checkArrays();
    checkInline();
    checkHeap();
    checkResults!float();
    checkResults!double();
    compare!(float, void)();
    compare!(double, void)();
    version (MirRC)
    {
        checkRC();
        checkRCResults!float();
        checkRCResults!double();
        compare!(float, RCArray)();
        compare!(double, RCArray)();
        compare!(float, rcslice)();
        compare!(double, rcslice)();
        checkVectors!float();
        checkVectors!double();
    }
}
