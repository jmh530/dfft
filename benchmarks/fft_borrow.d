module fft_borrow;

import std.traits : isDynamicArray;

/++ Params:
        B = Inferred array, array owner or contiguous vector type.
        b = Buffer that stays alive for the duration of the borrow.
    Returns: A native slice sharing the same storage and element qualifiers.
+/

auto borrow(B)(return scope ref B b)
{
    static if (isDynamicArray!(typeof(b[])))
        return b[];
    else
    {
        static assert(B.N == 1, "Expected a vector");
        return b.lightScope.field;
    }
}
