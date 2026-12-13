/// Experimental double-only adapter. Build with -Dkiss_fft_scalar=double.
module kiss;

import dfft : Sample;
import std.exception : enforce;

private extern(C) nothrow @nogc
{
    void* kiss_fft_alloc(int, int, void*, size_t*);
    void kiss_fft(const(void)*, const(Sample)*, Sample*);
}

static assert(Sample.sizeof == 16 && Sample.re.offsetof == 0 && Sample.im.offsetof == 8);

/// Out-of-place only. Two GC-backed C configurations, shared on copy.
struct KissDouble
{
    enum inPlace = false;
    private double[][2] storage;

    /++ Params:
            n = Candidate complex length.
        Returns: True for the experiment's bounded range of C int lengths.
    +/
    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n >= 2 && n <= 1 << 20;
    }

    /++ Params:
            n = Supported number of complex samples.
        Returns: A pair of unscaled forward and backward plans.
        Throws: Exception for unsupported lengths or initialization failure.
    +/
    this(size_t n)
    {
        enforce(supports(n));
        foreach (i, ref buf; storage)
        {
            size_t bytes;
            kiss_fft_alloc(cast(int)n, cast(int)i, null, &bytes);
            buf = new double[(bytes + 7) / 8];
            enforce(kiss_fft_alloc(cast(int)n, cast(int)i, buf.ptr, &bytes) == buf.ptr);
        }
    }

    /++ Params:
            inverse = Use the positive exponent if true.
            input = n samples, preserved.
            output = Disjoint n-element destination.
        Returns: No value. The facade normalizes inverse output.
    +/
    void execute(bool inverse)(scope const(Sample)[] input, scope Sample[] output)
        const @system nothrow @nogc
    {
        kiss_fft(storage[inverse].ptr, input.ptr, output.ptr);
    }
}
