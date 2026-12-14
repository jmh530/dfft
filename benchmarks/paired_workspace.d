// Local replacement for the internal workspace module during the benchmark.
// Compile this file explicitly in place of DPosterior's spectrum.d.
module posterior.internal.spectrum;

import dfft : FftPlan, Sample;

package(posterior) struct Spectrum
{
    private FftPlan plan = FftPlan.init;
    private Sample[] buffer;
    private double[] power;
    // Diagnostics pass workspaces by value. Share the benchmark counter.
    size_t* calls;

    @safe pure nothrow:

    this(size_t iterations)
    {
        size_t n = 1;
        while (n < iterations)
        {
            if (n > size_t.max / 2) return;
            n *= 2;
        }
        // Workspace construction is nothrow. Leave fits false on failure.
        try plan = FftPlan(n);
        catch (Exception) return;
        buffer = new Sample[n];
        power = new double[n];
        calls = new size_t;
    }

    @nogc:

    bool fits(size_t half) const
    {
        return half && half <= buffer.length / 2;
    }

    void compute(scope const(double)[] x, size_t half)
    in (fits(half) && x.length && x.length % (2 * half) == 0)
    {
        ++*calls;
        power[] = 0;
        for (size_t start = 0; start < x.length; start += 2 * half)
        {
            foreach (i; 0 .. half)
                buffer[i] = Sample(x[start + i], x[start + half + i]);
            buffer[half .. $] = Sample(0, 0);
            plan.forwardUnordered(buffer);
            foreach (i, z; buffer) power[i] += z.re*z.re + z.im*z.im;
        }
        foreach (i, v; power) buffer[i] = Sample(v, 0);
        plan.inverseUnordered(buffer);
        foreach (i; 0 .. half) power[i] = buffer[i].re / x.length;
    }

    double lag(size_t k) const
    {
        return power[k];
    }
}
