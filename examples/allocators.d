// Use the same complex transform with a region, Mallocator and C malloc.
import core.stdc.stdlib : malloc, free;
import dfft;
import std.experimental.allocator : makeArray, dispose;
import std.experimental.allocator.building_blocks.region : InSituRegion;
import std.experimental.allocator.mallocator : Mallocator;
import std.math : abs;

private bool transform(FftComplexSpec!double layout, scope Sample[] tables,
    scope Sample[] buffer, scope Sample[] scratch) @safe pure nothrow @nogc
{
    if (!layout.initialize(tables)) return false;
    foreach (shift; 0 .. 3)
    {
        buffer[] = Sample(0, 0);
        buffer[shift % buffer.length] = Sample(1, 0);
        if (layout.tryFftInto(tables, buffer, buffer, scratch) != FftStatus.success) return false;
        if (layout.tryIfftInto(tables, buffer, buffer, scratch) != FftStatus.success) return false;
        foreach (i, z; buffer)
        {
            assert(abs(z.re - (i == shift % buffer.length)) < 1e-12);
            assert(abs(z.im) < 1e-12);
        }
    }
    return true;
}

// Release in reverse order so a stack allocator can reclaim each slice.
private bool withAllocator(A)(ref A alloc, FftComplexSpec!double layout) @system @nogc
{
    auto tables = alloc.makeArray!Sample(layout.tableLength);
    if (tables.length != layout.tableLength) return false;
    scope(exit) alloc.dispose(tables);
    auto buffer = alloc.makeArray!Sample(layout.length);
    if (buffer.length != layout.length) return false;
    scope(exit) alloc.dispose(buffer);
    auto scratch = alloc.makeArray!Sample(layout.scratchLength);
    if (scratch.length != layout.scratchLength) return false;
    scope(exit) alloc.dispose(scratch);
    return transform(layout, tables, buffer, scratch);
}

// A combined allocation needs its own size check, even when each slice fits.
private bool withMalloc(FftComplexSpec!double layout) @system nothrow @nogc
{
    enum limit = size_t.max / Sample.sizeof;
    if (layout.tableLength > limit - layout.length) return false;
    const end = layout.tableLength + layout.length;
    if (layout.scratchLength > limit - end) return false;
    const count = end + layout.scratchLength;
    auto p = cast(Sample*) malloc(count * Sample.sizeof);
    if (!p) return false;
    scope(exit) free(p);
    return transform(layout, p[0 .. layout.tableLength], p[layout.tableLength .. end], p[end .. count]);
}

int main() @system @nogc
{
    // Seven samples need three arrays of seven. Exhaust the region on
    // scratch, then reuse the entire region for three arrays of five.
    InSituRegion!(15 * Sample.sizeof, Sample.alignof) small;
    if (withAllocator(small, FftComplexPlan!double.requirements(7))
        || !withAllocator(small, FftComplexPlan!double.requirements(5)))
        return 1;

    InSituRegion!16384 arena;
    foreach (n; [1, 7, 16, 17, 97, 240])
    {
        const layout = FftComplexPlan!double.requirements(n);
        if (!layout.length || !withAllocator(arena, layout)
            || !withAllocator(Mallocator.instance, layout) || !withMalloc(layout))
            return 1;
    }
    return 0;
}
