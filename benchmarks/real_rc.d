// Only the optional RC policy imports Mir.
module real_rc;

import mir.rc.array : RCArray;
import mir.ndslice.slice : Slice;
import real_storage : rfftInto, irfftInto, rfftWorkspaceLength, irfftWorkspaceLength;
import std.complex : Complex;

/++ Params:
        T = float or double.
        input = Native array or RCArray of N real samples, preserved.
    Returns: An RCArray of N / 2 + 1 unscaled complex bins, or an empty
        owner for an unsupported length. Temporary storage is also RC.
    Throws: Propagates Mir allocation errors.
+/
RCArray!(Complex!T) rcRfft(T)(scope const(T)[] input) @safe @nogc
    if (is(T == float) || is(T == double))
{
    alias Owner = RCArray!(Complex!T);
    const count = rfftWorkspaceLength!T(input.length);
    if (count == size_t.max) return Owner.init;
    auto output = Owner(input.length / 2 + 1);
    auto workspace = Owner(count);
    if (!rfftInto(input, output[], workspace[])) return Owner.init;
    return output;
}

/// ditto
auto rcRfft(T)(scope auto ref const(RCArray!T) input) @safe @nogc
    if (is(T == float) || is(T == double))
{
    return rcRfft(input[]);
}

/++ Params:
        Iterator = Mir iterator over float or double.
        input = Preserved contiguous vector of N real samples.
    Returns: A contiguous RC slice of N / 2 + 1 complex bins, empty for
        an unsupported length. Shares storage with its underlying RCArray.
    Throws: Propagates Mir allocation errors.
+/
auto rcRfft(Iterator)(scope auto ref const(Slice!(Iterator, 1)) input) @safe @nogc
{
    return rcRfft(input.lightScope.field).asSlice;
}

/++ Params:
        T = float or double.
        input = Native array or RCArray of n / 2 + 1 bins, preserved.
        n = Original positive real sample count.
    Returns: An RCArray of n normalized samples, empty for invalid lengths.
        Temporary storage is also RC.
    Throws: Propagates Mir allocation errors.
+/
RCArray!T rcIrfft(T)(scope const(Complex!T)[] input, size_t n) @safe @nogc
    if (is(T == float) || is(T == double))
{
    const count = irfftWorkspaceLength!T(n);
    if (count == size_t.max || input.length != n / 2 + 1) return RCArray!T.init;
    auto output = RCArray!T(n);
    auto workspace = RCArray!(Complex!T)(count);
    if (!irfftInto(input, output[], workspace[])) return RCArray!T.init;
    return output;
}

/// ditto
auto rcIrfft(T)(scope auto ref const(RCArray!(Complex!T)) input, size_t n) @safe @nogc
    if (is(T == float) || is(T == double))
{
    return rcIrfft(input[], n);
}

/++ Params:
        Iterator = Mir iterator over Complex!float or Complex!double.
        input = Preserved contiguous vector of n / 2 + 1 bins.
        n = Original positive real sample count.
    Returns: A contiguous RC slice of n normalized samples, empty for
        invalid lengths. Shares storage with its underlying RCArray.
    Throws: Propagates Mir allocation errors.
+/
auto rcIrfft(Iterator)(scope auto ref const(Slice!(Iterator, 1)) input, size_t n) @safe @nogc
{
    return rcIrfft(input.lightScope.field, n).asSlice;
}
