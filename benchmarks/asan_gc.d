// Standalone diagnostic for the endpoint test. See four.md.
module asan_gc;

import core.memory : GC;

pragma(inline, false)
private void allocate(ref double[] data)
{
    data = new double[131_072];
    assert(GC.addrOf(data.ptr) !is null, "allocation missing before collection");
}

void main()
{
    double[] data;
    allocate(data);
    version (KeepRoot)
    {
        static double[] root;
        root = data;
        scope (exit) root = null;
    }
    GC.collect();
    // Check ownership without reading potentially reclaimed memory.
    assert(GC.addrOf(data.ptr) !is null, "allocation missing after collection");
}
