// One-sided power spectral density for uniformly sampled real data.
import dfft;
import std.math : PI, abs, cos;

// Rectangular window, no mean removal. The frequency of bin k is k*rate/n Hz.
private void periodogram(ref const FftRealPlan!double plan,
    scope const(double)[] samples, double rate, scope Sample[] bins,
    scope Sample[] scratch, scope double[] density) @safe pure nothrow @nogc
in (rate > 0 && density.length == plan.bins)
{
    if (plan.tryRfftInto(samples, bins, scratch) != FftStatus.success) assert(0, "Invalid FFT buffers");
    foreach (k, z; bins)
    {
        // DC and an even-length Nyquist bin have no negative-frequency partner.
        const weight = k == 0 || 2*k == plan.length ? 1 : 2;
        density[k] = weight * (z.re*z.re + z.im*z.im) / (rate * plan.length);
    }
}

void main() @safe
{
    enum rate = 120.0;
    foreach (n; [15, 16, 22, 23])
    {
        auto plan = FftRealPlan!double(n);
        auto samples = new double[n];
        auto bins = new Sample[plan.bins];
        auto scratch = new Sample[plan.forwardScratchLength];
        auto density = new double[plan.bins];
        const spacing = rate / n;

        // Reuse the same buffers for a fundamental and the highest bin.
        foreach (tone; [1, n / 2])
        {
            foreach (i, ref x; samples)
                x = 3 + 2 * cos(2 * double(PI) * tone * i / n);
            periodogram(plan, samples, rate, bins, scratch, density);
            // Mean square of the alternating signal is 4, versus 2 for
            // the ordinary cosine. The constant offset contributes 9.
            const power = 2*tone == n ? 4 : 2;
            foreach (k, value; density)
            {
                const expected = k == 0 ? 9 : k == tone ? power : 0;
                assert(abs(value * spacing - expected) < 1e-12);
            }
        }
    }
}
