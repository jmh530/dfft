// Build separately from the multi-library benchmark.
import dfft;
import kiss : KissDouble;
import std.complex : abs;
import std.math : PI, sin, cos, abs;

void main()
{
    alias Plan = FftComplexPlan!(double, KissDouble);
    static assert(!Plan.inPlace);
    static assert(!__traits(hasMember, Plan, "requirements"));
    assert(!Plan.supports(0) && !Plan.supports(1));
    foreach (n; [2, 3, 5, 8, 15, 25, 97, 240])
    {
        auto plan = Plan(n);
        auto realPlan = FftRealPlan!(double, KissDouble)(n);
        assert(!plan.hasUnordered && realPlan.scratchLength == 2 * n);
        auto copy = plan;
        auto input = new Sample[n], bins = new Sample[n], restored = new Sample[n];
        foreach (pass; 0 .. 2)
        {
            foreach (i, ref z; input) z = Sample(i*7 % 11 - 5.0, (i+pass)*9 % 13 - 6.0);
            auto saved = input.dup;
            assert(plan.tryFftInto(input, input, null) == FftStatus.overlap);
            plan.fftInto(input, bins, null);
            assert(input == saved);
            foreach (k, z; bins)
            {
                auto expected = Sample(0, 0);
                foreach (i, x; input)
                {
                    const angle = -2 * PI * ((k*i) % n) / n;
                    expected += x * Sample(cast(double)cos(angle), cast(double)sin(angle));
                }
                assert(abs(expected - z) <= 1e-12 * n);
            }
            copy.ifftInto(bins, restored, null);
            foreach (i, z; input) assert(abs(z - restored[i]) < 1e-12);

            auto signal = new double[n];
            foreach (i, ref v; signal) v = input[i].re;
            auto expected = rfft(signal);
            auto half = realPlan.rfft(signal);
            foreach (i, z; half) assert(abs(z - expected[i]) < 1e-12 * n);
            auto back = plan.irfft(half);
            foreach (i, v; back) assert(abs(v - signal[i]) < 1e-12);
        }
    }
}
