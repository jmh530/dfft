// Consumer-only prototypes. The dfft module and its dependencies stay unchanged.
module ownership;

import dfft;
import std.complex : Complex, abs;
import std.math : abs;
import std.experimental.allocator : makeArray, dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;
import std.stdio : writefln;
import core.memory : GC;
import std.meta : anySatisfy;
import std.traits : Unqual, isStaticArray;
version (MirRC) import mir.rc.array : RCArray;

// A. The existing table-owning plans get illustrative names. A spec
// delegates to the v0.2.0 descriptor, including its zero-length sentinel.
private alias FftRealPlan(T) = GeneralRealPlan!T;
private alias FftComplexPlan(T) = GeneralPlan!T;
private alias FftRealSpec(T) = FftSpec!(T, true);
private alias FftComplexSpec(T) = FftSpec!(T, false);

private struct FftSpec(T, bool realInput)
{
    alias Z = Complex!T;
    static if (realInput) alias Plan = FftRealPlan!T;
    else alias Plan = FftComplexPlan!T;
    typeof(Plan.requirements(1)) layout;
    alias layout this;

    this(size_t n) @safe pure nothrow @nogc
    {
        layout = Plan.requirements(n);
    }
}

// B. The object retains the spec and a single owner. No cached pointers
// into that owner. Execution borrows a fresh slice for each call.
private struct Prepared(S, Storage, bool manual = false)
{
    private S spec;
    private Storage tables;
    alias spec this;
    static if (manual) @disable this(this);

    private this(S s, Storage owner)
    {
        spec = s;
        tables = owner;
        spec.initialize(tables[]);
    }

    // This timing driver forwards slices by value. Require explicit []
    // for static arrays to avoid writing to copies of caller outputs.
    void forward(Args...)(scope Args args) const @safe pure nothrow @nogc
        if (!anySatisfy!(isStaticArray, Args))
    {
        spec.forward(tables[], args);
    }

    void inverse(Args...)(scope Args args) const @safe pure nothrow @nogc
        if (!anySatisfy!(isStaticArray, Args))
    {
        spec.inverse(tables[], args);
    }
}

private auto fftPlan(S)(S spec) @safe
in (spec.length)
{
    return Prepared!(Unqual!S, S.Z[])(spec, new S.Z[spec.tableLength]);
}

version (MirRC)
{
    private auto rcFftPlan(S)(S spec) @safe @nogc
    in (spec.length)
    {
        alias Owner = RCArray!(S.Z);
        return Prepared!(Unqual!S, Owner)(spec, Owner(spec.tableLength));
    }
}

// The allocator must outlive the plan. A zero-length spec signals failure.
// Manual ownership deliberately has no implicit copy or automatic release.
private auto makeFftPlan(A, S)(ref A alloc, S spec) @system @nogc
{
    alias P = Prepared!(Unqual!S, S.Z[], true);
    if (!spec.length) return P.init;
    auto data = alloc.makeArray!(S.Z)(spec.tableLength);
    if (data.length != spec.tableLength) return P.init;
    return P(spec, data);
}

private void disposeFftPlan(A, S, Storage)(ref A alloc, ref Prepared!(S, Storage, true) plan)
    @system @nogc
{
    if (plan.tables.length) alloc.dispose(plan.tables);
    plan = typeof(plan).init;
}

// A complete real transform with caller-owned tables, including setup.
private void stackExample() @safe pure nothrow @nogc
{
    enum spec = FftRealSpec!double(22);
    static assert(spec.length == 22);
    Sample[spec.tableLength] tables;
    Sample[spec.scratchLength] work;
    Sample[spec.bins] bins;
    double[spec.length] x;
    spec.initialize(tables[]);
    foreach (i; 0 .. 3)
    {
        x[] = 0;
        x[i] = 1;
        spec.forward(tables[], x[], bins[], work[]);
        spec.inverse(tables[], bins[], x[], work[]);
        assert(abs(x[i] - 1) < 1e-12);
    }
}

// Identical execution for the direct constructor and all three factories.
private void roundTrip(T, bool realInput, P)(ref const P p, scope T[] x,
    scope Complex!T[] bins, scope Complex!T[] work) @safe pure nothrow @nogc
{
    alias Z = Complex!T;
    foreach (j; 0 .. 3)
    {
        const pos = j % p.length;
        static if (realInput)
        {
            x[] = 0;
            x[pos] = 1;
            p.forward(x, bins, work);
            assert(abs(bins[0] - Z(1, 0)) < 100*T.epsilon);
            p.inverse(bins, x, work);
            foreach (i, v; x) assert(abs(v - T(i == pos)) < 100*T.epsilon);
        }
        else
        {
            bins[] = Z(0, 0);
            bins[pos] = Z(1, 0);
            p.forward(bins, work);
            assert(abs(bins[0] - Z(1, 0)) < 100*T.epsilon);
            p.inverse(bins, work);
            foreach (i, v; bins) assert(abs(v - Z(T(i == pos), 0)) < 100*T.epsilon);
        }
    }
}

private void check(T, bool realInput)()
{
    alias S = FftSpec!(T, realInput);
    alias Z = Complex!T;
    foreach (n; [1, 2, 7, 8, 11, 22, 64, 97, 240])
    {
        const spec = S(n);
        auto x = new T[n], bins = new Z[spec.bins], work = new Z[spec.scratchLength];
        auto direct = S.Plan(n);
        auto gc = fftPlan(spec);
        auto copy = gc;
        gc = fftPlan(S(3));
        const before = GC.allocatedInCurrentThread;
        roundTrip!(T, realInput)(direct, x, bins, work);
        roundTrip!(T, realInput)(copy, x, bins, work);
        version (MirRC)
        {
            auto rc = rcFftPlan(spec);
            auto share = rc;
            rc = rcFftPlan(S(3));
            roundTrip!(T, realInput)(share, x, bins, work);
        }
        auto manual = makeFftPlan(Mallocator.instance, spec);
        assert(manual.length == n);
        static assert(!__traits(compiles, { auto duplicate = manual; }));
        roundTrip!(T, realInput)(manual, x, bins, work);
        disposeFftPlan(Mallocator.instance, manual);
        assert(!manual.length);
        assert(GC.allocatedInCurrentThread == before);
        if (n == 22)
        {
            size_t rcSize;
            version (MirRC) rcSize = typeof(rcFftPlan(spec)).sizeof;
            writefln("%s %s: spec %s, direct %s, GC %s, RC %s, manual %s, table bytes %s",
                T.stringof, realInput ? "real" : "complex", S.sizeof, typeof(direct).sizeof,
                typeof(copy).sizeof, rcSize, typeof(manual).sizeof, spec.tableLength*Z.sizeof);
        }
    }
}

private void arenaExample() @system @nogc
{
    alias S = FftRealSpec!double;
    enum spec = S(22);
    InSituRegion!(spec.tableLength*Sample.sizeof, Sample.alignof) arena;
    auto invalid = makeFftPlan(arena, S(0));
    assert(!invalid.length);
    foreach (i; 0 .. 2)
    {
        auto plan = makeFftPlan(arena, spec);
        assert(plan.length == 22);
        scope(exit) disposeFftPlan(arena, plan);
        auto failed = makeFftPlan(arena, S(22));
        assert(!failed.length);
        double[22] x;
        Sample[spec.bins] bins;
        Sample[spec.scratchLength] work;
        static assert(!__traits(compiles, plan.forward(x[], bins, work[])));
        static assert(!__traits(compiles, plan.inverse(bins[], x, work[])));
        roundTrip!(double, true)(plan, x[], bins[], work[]);
    }
}

version (MirRC)
{
    // Return a retained copy after both the factory and the local owner exit.
    private auto retained() @safe @nogc
    {
        enum spec = FftRealSpec!double(22);
        auto first = rcFftPlan(spec);
        auto second = first;
        first = rcFftPlan(FftRealSpec!double(7));
        return second;
    }

    private void rcExample() @safe @nogc
    {
        enum spec = FftRealSpec!double(22);
        auto plan = retained();
        double[spec.length] x;
        Sample[spec.bins] bins;
        Sample[spec.scratchLength] work;
        roundTrip!(double, true)(plan, x[], bins[], work[]);
    }
}

version (Measure)
{
    version (MirRC) {}
    else static assert(false, "Enable MirRC to measure all four paths");

    private void measure(size_t n)
    {
        import core.time : MonoTime;
        import std.algorithm : min, max, sort;
        import std.exception : enforce;
        import std.math : isFinite;

        const spec = FftRealSpec!double(n);
        auto direct = FftRealPlan!double(n);
        auto gc = fftPlan(spec);
        auto rc = rcFftPlan(spec);
        auto manual = makeFftPlan(Mallocator.instance, spec);
        enforce(manual.length == n);
        scope(exit) disposeFftPlan(Mallocator.instance, manual);
        auto x = new double[n];
        foreach (i, ref v; x) v = (i*53 % 97 - 48.0) / 48;
        auto bins = new Sample[spec.bins];
        auto work = new Sample[spec.forwardScratchLength];

        void execute(size_t mode) @safe nothrow @nogc
        {
            switch (mode)
            {
                case 0: return direct.forward(x, bins, work);
                case 1: return gc.forward(x, bins, work);
                case 2: return rc.forward(x, bins, work);
                default: return manual.forward(x, bins, work);
            }
        }

        enum names = ["direct", "gc", "rc", "manual"];
        const reps = max(4, min(16384, 262144/n));
        double[9][names.length] times;
        auto expected = rfft(x);
        double checksum = 0;
        foreach (round; 0 .. 10)
            foreach (j; 0 .. names.length)
            {
                const mode = (round+j) % names.length;
                bins[] = Sample.init;
                const before = GC.allocatedInCurrentThread;
                const start = MonoTime.currTime;
                foreach (k; 0 .. reps)
                {
                    execute(mode);
                    checksum += bins[k % bins.length].re;
                }
                const elapsed = (MonoTime.currTime - start).total!"nsecs";
                enforce(GC.allocatedInCurrentThread == before);
                enforce(bins == expected);
                if (round) times[mode][round-1] = double(elapsed)/reps;
            }
        enforce(isFinite(checksum));
        foreach (mode, name; names)
        {
            auto row = times[mode][];
            sort(row);
            writefln("%s,%s,%s,%.1f,%.1f,%.1f,%.9g", n, name, reps,
                row[4], row[0], row[8], checksum);
        }
    }

    void main()
    {
        import std.stdio : writeln;
        writeln("n,owner,reps,median_ns,min_ns,max_ns,checksum");
        foreach (n; [4, 16, 22, 97, 240, 1024, 4093, 16384]) measure(n);
    }
}
else void main()
{
    stackExample();
    arenaExample();
    version (MirRC) rcExample();
    check!(float, false)();
    check!(float, true)();
    check!(double, false)();
    check!(double, true)();
}
