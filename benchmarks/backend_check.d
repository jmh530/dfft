// Apply the same numerical and buffer checks to each external kernel.
module backend_check;

import dfft;
import std.complex : Complex, abs;
import std.exception : enforce;
import std.math : PI, sin, cos, abs;
import std.stdio : writeln;

private void checkBins(T)(const(Complex!T)[] input, const(Complex!T)[] bins)
{
    const n = input.length;
    foreach (k, z; bins)
    {
        auto expected = Sample(0, 0);
        foreach (i, x; input)
        {
            const angle = -2 * PI * ((k*i) % n) / n;
            expected += Sample(x.re, x.im) * Sample(cast(double) cos(angle), cast(double) sin(angle));
        }
        enforce(abs(expected - Sample(z.re, z.im)) <= 64 * T.epsilon * n,
            "Forward bins disagree with direct DFT");
    }
}

/++ Params:
        T = float or double.
        Kernel = External complex kernel for T.
    Returns: No value. Checks repeated calls on copied complex plans and
        both real transform paths for each supported test length.
    Throws: Exception on an incorrect result, status or buffer write.
+/
void checkBackend(T, Kernel)()
    if (is(T == float) || is(T == double))
{
    alias Z = Complex!T;
    alias Plan = FftComplexPlan!(T, Kernel);
    alias RealPlan = FftRealPlan!(T, Kernel);
    static assert(!__traits(hasMember, Plan, "requirements"));
    enforce(Plan.tryCreate(0).status == FftStatus.unsupportedLength);
    enforce(RealPlan.tryCreate(size_t.max).status == FftStatus.unsupportedLength);
    foreach (n; [1, 2, 3, 5, 8, 15, 25, 97, 240, 257, 1009])
    {
        if (n == 1 && !Kernel.supports(1)) continue;
        auto plan = Plan(n);
        auto copy = plan;
        auto realPlan = RealPlan.tryCreate(n).orThrow();
        enforce(!plan.hasUnordered && plan.scratchLength == 0);
        enforce(realPlan.scratchLength == (Plan.inPlace ? n : 2 * n));
        enforce(plan.realScratchLength == realPlan.scratchLength);
        auto input = new Z[n], bins = new Z[n], restored = new Z[n];
        auto signal = new T[n], back = new T[n];
        auto half = new Z[realPlan.bins];
        auto work = new Z[realPlan.scratchLength];
        enum tolerance = 256 * T.epsilon;
        foreach (pass; 0 .. 2)
        {
            foreach (i, ref z; input)
            {
                signal[i] = cast(T) (i*7 % 11 - 5.0);
                z = Z(signal[i], cast(T) ((i+pass)*9 % 13 - 6.0));
            }
            auto saved = input.dup;
            plan.fftInto(input, bins, null);
            enforce(input == saved);
            checkBins!T(input, bins);
            copy.ifftInto(bins, restored, null);
            foreach (i, z; input) enforce(abs(z - restored[i]) <= tolerance);

            static if (Plan.inPlace)
            {
                plan.fftInto(input, input, null);
                foreach (i, z; bins) enforce(abs(z - input[i]) <= 64 * T.epsilon * n);
                copy.ifftInto(input, input, null);
                foreach (i, z; saved) enforce(abs(z - input[i]) <= tolerance);
            }
            else
            {
                enforce(plan.tryFftInto(input, input, null) == FftStatus.overlap);
                enforce(input == saved);
            }

            auto expected = rfft(signal);
            half[] = Z(3, 4);
            enforce(realPlan.tryRfftInto(signal, half, work[1 .. $]) == FftStatus.insufficientWorkspace);
            foreach (z; half) enforce(z == Z(3, 4));
            realPlan.rfftInto(signal, half, work);
            foreach (i, z; half) enforce(abs(z - expected[i]) <= 64 * T.epsilon * n);
            half[0].im = T.nan;
            if (n % 2 == 0) half[$-1].im = T.nan;
            plan.irfftInto(half, back, work);
            foreach (i, v; back) enforce(abs(v - signal[i]) <= tolerance);
            auto roundTrip = realPlan.irfft(plan.rfft(signal));
            foreach (i, v; roundTrip) enforce(abs(v - signal[i]) <= tolerance);
        }
    }
    writeln(Kernel.stringof, " passed");
}
