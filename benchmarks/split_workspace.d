// Benchmark-only substitute for DPosterior's posterior.internal.spectrum.
module posterior.internal.spectrum;

import dfft;

package(posterior) struct Spectrum
{
    version (RealSplits)
    {
        enum backend = "real";
        private alias Plan = FftRealPlan!double;
        private double[] samples;
        private Sample[] scratch;
    }
    else
    {
        private alias Plan = FftComplexPlan!double;
        version (SingleSplits) enum backend = "single";
        else version (OrderedPairs) enum backend = "paired";
        else version (UnorderedPairs) enum backend = "unordered";
        else static assert(false, "Select a split transform");
    }

    private Plan plan = Plan.init;
    private Sample[] buffer;
    private double[] power;
    // Copied workspaces share both the buffers and the counter.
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
        auto result = Plan.tryCreate(n);
        if (result.status != FftStatus.success) return;
        plan = result.value;
        version (RealSplits)
        {
            samples = new double[n];
            scratch = new Sample[plan.scratchLength];
            buffer = new Sample[plan.bins];
        }
        else buffer = new Sample[n];
        power = new double[buffer.length];
        calls = new size_t;
    }

    @nogc:

    bool fits(size_t half) const
    {
        return half && half <= plan.length / 2;
    }

    void compute(scope const(double)[] x, size_t half)
    in (fits(half) && x.length && x.length % (2 * half) == 0)
    {
        ++*calls;
        power[] = 0;
        enum paired = backend == "paired" || backend == "unordered";
        for (size_t b = 0; b < x.length; b += paired ? 2 * half : half)
        {
            version (RealSplits)
            {
                samples[0 .. half] = x[b .. b + half];
                samples[half .. $] = 0;
                if (plan.tryRfftInto(samples, buffer, scratch) != FftStatus.success) assert(0);
            }
            else
            {
                foreach (i; 0 .. half)
                    buffer[i] = Sample(x[b + i], paired ? x[b + half + i] : 0.0);
                buffer[half .. $] = Sample(0, 0);
                version (UnorderedPairs)
                {
                    if (!plan.fftUnordered(buffer)) assert(0);
                }
                else if (plan.tryFftInto(buffer, buffer, null) != FftStatus.success) assert(0);
            }
            foreach (i, z; buffer) power[i] += z.re * z.re + z.im * z.im;
        }
        foreach (i, p; power) buffer[i] = Sample(p, 0);
        version (RealSplits)
        {
            if (plan.tryIrfftInto(buffer, samples, scratch) != FftStatus.success) assert(0);
            foreach (i; 0 .. half) power[i] = samples[i] / x.length;
        }
        else
        {
            version (UnorderedPairs)
            {
                if (!plan.ifftUnordered(buffer)) assert(0);
            }
            else if (plan.tryIfftInto(buffer, buffer, null) != FftStatus.success) assert(0);
            // For paired splits the real part sums their autocorrelations.
            foreach (i; 0 .. half) power[i] = buffer[i].re / x.length;
        }
    }

    double lag(size_t k) const
    {
        return power[k];
    }
}
