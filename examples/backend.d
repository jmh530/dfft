// A small reference DFT illustrates the kernel contract without a C library.
import dfft;
import std.complex : abs;
import std.math : PI, abs, cos, sin;

private struct Direct
{
    // Both plans can use this type. RealKernel may also name a separate type.
    alias RealKernel = Direct;
    enum inPlace = false;
    private size_t length;

    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n > 0 && n <= 32;
    }

    this(size_t n) @safe pure nothrow @nogc
    {
        length = n;
    }

    // All sums are unscaled. The plan divides the inverse by length.
    void execute(bool inverse)(scope const(Sample)[] input, scope Sample[] output)
        const @safe pure nothrow @nogc
    {
        transform!inverse(input, output);
    }

    // For real input, the plan supplies only the nonnegative output bins.
    void forward(scope const(double)[] input, scope Sample[] output)
        const @safe pure nothrow @nogc
    {
        transform!false(input, output);
    }

    private void transform(bool inverse, T)(scope const(T)[] input, scope Sample[] output)
        const @safe pure nothrow @nogc
    {
        foreach (k, ref bin; output)
        {
            bin = Sample(0, 0);
            foreach (i, value; input)
            {
                const angle = (inverse ? 2.0 : -2.0) * PI * ((i * k) % length) / length;
                bin += value * Sample(cos(angle), sin(angle));
            }
        }
    }

    void inverse(scope const(Sample)[] input, scope double[] output)
        const @safe pure nothrow @nogc
    {
        foreach (i, ref value; output)
        {
            value = input[0].re;
            // Each positive frequency and its conjugate contribute twice the real part.
            foreach (k; 1 .. (length + 1) / 2)
            {
                const angle = 2.0 * PI * ((i * k) % length) / length;
                value += 2 * (input[k].re * cos(angle) - input[k].im * sin(angle));
            }
            if (length % 2 == 0)
                value += i % 2 ? -input[$-1].re : input[$-1].re;
        }
    }
}

void main() @safe
{
    alias Plan = FftComplexPlan!(double, Direct);
    static assert(!Plan.inPlace);
    foreach (n; [1, 5, 8])
    {
        auto plan = Plan(n);
        auto input = new Sample[n];
        foreach (i, ref z; input) z = Sample(i, 2.0 - i);
        auto expected = fft(input);
        auto bins = plan.fft(input);
        foreach (i, z; bins) assert(abs(z - expected[i]) < 1e-12);
        auto back = plan.ifft(bins);
        foreach (i, z; back) assert(abs(z - input[i]) < 1e-12);

        auto realPlan = FftRealPlan!(double, Direct)(n);
        assert(realPlan.scratchLength == realPlan.bins);
        assert(plan.realScratchLength == 2 * n);
        auto signal = new double[n];
        foreach (i, ref v; signal) v = 1.0 + i;
        auto half = new Sample[realPlan.bins];
        auto work = new Sample[realPlan.scratchLength];
        realPlan.rfftInto(signal, half, work);
        auto reference = rfft(signal);
        foreach (i, z; half) assert(abs(z - reference[i]) < 1e-12);
        half[0].im = 42;
        if (n % 2 == 0) half[$-1].im = 42;
        auto restored = new double[n];
        realPlan.irfftInto(half, restored, work);
        foreach (i, v; restored) assert(abs(v - signal[i]) < 1e-12);
    }
}
