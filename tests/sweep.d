// Compare every forward bin with a direct DFT, then check normalized inversion.
import dfft;
import std.algorithm : max;
import std.complex : Complex, abs;
import std.format : format;
import std.math : PI, abs, cos, sin;
import std.stdio : writefln;

private void check(T)() @safe
{
    alias Z = Complex!T;
    enum tolerance = 100 * T.epsilon;
    double worstForward = 0, worstInverse = 0;
    foreach (n; 1 .. 514)
    {
        const r = GeneralRealPlan!T.requirements(n);
        const c = GeneralPlan!T.requirements(n);
        auto rt = new Z[r.tableLength], ct = new Z[c.tableLength];
        r.initialize(rt);
        c.initialize(ct);
        auto rw = new Z[r.scratchLength], cw = new Z[c.scratchLength];
        auto samples = new T[n], data = new Z[n], bins = new Z[r.bins];
        auto phase = new Sample[n];
        foreach (i; 0 .. n)
        {
            samples[i] = cast(T) sin(i * 0.39 + 1);
            data[i] = Z(samples[i], cast(T) cos(i * 0.27));
            const angle = 2 * PI * i / n;
            phase[i] = Sample(cos(angle), -sin(angle));
        }
        auto original = data.dup;
        r.forward(rt, samples, bins, rw[0 .. r.forwardScratchLength]);
        c.forward(ct, data, cw);
        foreach (k; 0 .. n)
        {
            // Tabulate one period to avoid trigonometry in the quadratic loop.
            auto realSum = Sample(0, 0), complexSum = Sample(0, 0);
            foreach (j, z; original)
            {
                const w = phase[(j * k) % n];
                realSum += w * z.re;
                complexSum += w * Sample(z.re, z.im);
            }
            void verify(Sample expected, Z actual)
            {
                const error = abs(expected - Sample(actual.re, actual.im)) / n;
                assert(error < tolerance, format("%s forward n=%s k=%s error/n=%s",
                    T.stringof, n, k, error));
                worstForward = max(worstForward, error);
            }
            verify(complexSum, data[k]);
            if (k < bins.length) verify(realSum, bins[k]);
        }
        r.inverse(rt, bins, samples, rw);
        c.inverse(ct, data, cw);
        foreach (i, z; original)
        {
            const realError = abs(samples[i] - z.re);
            const complexError = abs(data[i] - z);
            assert(realError < tolerance && complexError < tolerance,
                format("%s round trip n=%s i=%s real=%s complex=%s",
                    T.stringof, n, i, realError, complexError));
            worstInverse = max(worstInverse, realError, complexError);
        }
    }
    writefln("%s lengths 1..513, max forward error/n %.6g, max round-trip error %.6g",
        T.stringof, worstForward, worstInverse);
}

void main() @safe
{
    check!float();
    check!double();
}
