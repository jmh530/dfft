// Consumer tests of the experimental factory, separate from the module
// so that its owner and constructor really are private to the factory.
module prepare_check;

import dfft;
import prepare : prepareFft;
import core.memory : GC;
import core.lifetime : move;
import std.complex : Complex, abs;
import std.math : abs;
version (MirRC) import mir.rc.array : RCArray;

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
        static if (__traits(isTemplate, Owner))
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
    compare!(float, void)();
    compare!(double, void)();
    version (MirRC)
    {
        checkRC();
        compare!(float, RCArray)();
        compare!(double, RCArray)();
    }
}
