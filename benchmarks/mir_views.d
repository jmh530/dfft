// Optional consumer experiment. Only public dfft and Mir APIs are used.
module mir_views;

import dfft;
import mir.ndslice.dynamic : reversed, strided, transposed;
import mir.ndslice.slice : isSlice, sliced;
import mir.ndslice.topology : map;
import std.complex : Complex;
import std.math : abs;
import std.traits : Unqual;

// Require a one-dimensional view of the same precision. The caller owns
// the backing array and supplies disjoint bins, scratch and staging space.
private bool forwardView(T, V)(ref const GeneralRealPlan!T plan, scope V input,
    scope T[] staging, scope Complex!T[] bins, scope Complex!T[] work)
    @safe pure nothrow @nogc
    if (isSlice!V && V.N == 1 && is(Unqual!(V.DeepElement) == T))
{
    if (input.length != plan.length || staging.length < plan.length
        || bins.length != plan.bins || work.length < plan.forwardScratchLength)
        return false;
    auto x = staging[0 .. plan.length];
    foreach (i, ref v; x) v = input[i];
    plan.forward(x, bins, work);
    return true;
}

// Output elements must be writable and distinct. A read-only or computed
// slice can be a source without necessarily being a valid destination.
private bool inverseView(T, V)(ref const GeneralRealPlan!T plan, scope const(Complex!T)[] bins,
    scope V output, scope T[] staging, scope Complex!T[] work)
    @safe pure nothrow @nogc
    if (isSlice!V && V.N == 1 && is(Unqual!(V.DeepElement) == T)
        && __traits(compiles, output[0] = T(0)))
{
    if (output.length != plan.length || staging.length < plan.length
        || bins.length != plan.bins || work.length < plan.scratchLength)
        return false;
    auto x = staging[0 .. plan.length];
    plan.inverse(bins, x, work);
    foreach (i, v; x) output[i] = v;
    return true;
}

private void demonstrate(T)() @safe
{
    enum n = 7;
    alias Z = Complex!T;
    T[n*n] data;
    foreach (i, ref v; data) v = T(i);
    auto matrix = data[].sliced(n, n);
    auto plan = GeneralRealPlan!T(n);
    T[n] staging;
    Z[n/2+1] bins;
    auto work = new Z[plan.scratchLength];

    // Contiguous row. The field aliases the original data.
    plan.forward(matrix[2].field, bins[], work);
    assert(abs(bins[0].re - 119) < 0.0001);

    // Read a column in reverse, then scatter into a different column.
    auto input = matrix[0 .. $, 2].reversed;
    auto output = matrix[0 .. $, 4];
    bool ok = forwardView(plan, input, staging[], bins[], work);
    assert(ok);
    ok = inverseView(plan, bins[], output, staging[], work);
    assert(ok);
    foreach (i; 0 .. n)
    {
        assert(abs(output[i] - input[i]) < 0.0001);
        assert(matrix[i, 3] == T(i*n + 3));
    }

    // Read-only, transposed, subsampled and lazily computed inputs.
    const(T)[] readOnly = data[];
    auto column = readOnly.sliced(n, n).transposed[2];
    auto everyRow = readOnly[2 .. $].sliced.strided(n);
    auto scaled = column.map!(v => v * T(2));
    import std.meta : AliasSeq;
    static foreach (v; AliasSeq!(column, everyRow))
    {
        ok = forwardView(plan, v, staging[], bins[], work);
        assert(ok && abs(bins[0].re - 161) < 0.0001);
    }
    ok = forwardView(plan, scaled, staging[], bins[], work);
    assert(ok && abs(bins[0].re - 322) < 0.0001);
    static assert(!__traits(compiles, inverseView(plan, bins[], column, staging[], work)));
    static assert(!__traits(compiles, inverseView(plan, bins[], scaled, staging[], work)));
    static assert(!__traits(compiles, forwardView(plan, matrix, staging[], bins[], work)));
    assert(!forwardView(plan, input[1 .. $], staging[], bins[], work));
    assert(!inverseView(plan, bins[], output, staging[1 .. $], work));

    // A complex forward can gather directly into its final output.
    Z[n*2] signals;
    auto channels = signals[].sliced(n, 2);
    foreach (i; 0 .. n) channels[i, 1] = Z(T(i), 1);
    auto complexPlan = GeneralPlan!T(n);
    Z[n] spectrum;
    auto channel = channels[0 .. $, 1];
    foreach (i, ref z; spectrum) z = channel[i];
    complexPlan.forward(spectrum[], work[0 .. complexPlan.scratchLength]);
    assert(abs(spectrum[0].re - 21) < 0.0001 && abs(spectrum[0].im - 7) < 0.0001);
}

// The same gather works with a caller-owned layout, including stack
// storage. Reuse the staging buffer and tables across all three columns.
private void stackColumns() @safe pure nothrow @nogc
{
    enum layout = GeneralRealPlan!double.requirements(22);
    Sample[layout.tableLength] tables;
    Sample[layout.bins] bins;
    Sample[layout.forwardScratchLength] work;
    double[layout.length] staging;
    double[layout.length * 3] data;
    auto matrix = data[].sliced(layout.length, 3);
    data[] = 0;
    layout.initialize(tables[]);
    foreach (j; 0 .. 3)
    {
        auto column = matrix[0 .. $, j];
        column[j] = j + 1;
        foreach (i, ref v; staging) v = column[i];
        layout.forward(tables[], staging[], bins[], work[]);
        assert(abs(bins[0].re - (j + 1)) < 1e-12);
    }
}

void main() @safe
{
    stackColumns();
    demonstrate!float();
    demonstrate!double();
}
