// Compare every forward bin with a direct DFT, then check normalized inversion.
import dfft;
import std.exception : enforce;
import std.algorithm : max;
import std.complex : Complex, abs;
import std.format : format;
import std.math : PI, abs, cos, sin;
import std.stdio : writefln;

private void check(T)() @safe
{
    alias Z = Complex!T;
    static if (is(T == real)) alias Reference = Complex!real;
    else alias Reference = Sample;
    enum tolerance = 100 * T.epsilon;
    real worstForward = 0, worstInverse = 0;
    foreach (n; 1 .. 514)
    {
        const r = FftRealPlan!T.requirements(n);
        const c = FftComplexPlan!T.requirements(n);
        auto rt = new Z[r.tableLength], ct = new Z[c.tableLength];
        enforce(r.initialize(rt));
        enforce(c.initialize(ct));
        auto rw = new Z[r.scratchLength], cw = new Z[c.scratchLength];
        auto samples = new T[n], data = new Z[n], bins = new Z[r.bins];
        auto phase = new Reference[n];
        foreach (i; 0 .. n)
        {
            samples[i] = cast(T) sin(i * 0.39 + 1);
            data[i] = Z(samples[i], cast(T) cos(i * 0.27));
            const angle = 2 * PI * i / n;
            phase[i] = Reference(cos(angle), -sin(angle));
        }
        auto original = data.dup;
        enforce(r.tryRfftInto(rt, samples, bins, rw[0 .. r.forwardScratchLength]) == FftStatus.success);
        enforce(c.tryFftInto(ct, data, data, cw) == FftStatus.success);
        foreach (k; 0 .. n)
        {
            // Tabulate one period to avoid trigonometry in the quadratic loop.
            auto realSum = Reference(0, 0), complexSum = Reference(0, 0);
            foreach (j, z; original)
            {
                const w = phase[(j * k) % n];
                realSum += w * z.re;
                complexSum += w * Reference(z.re, z.im);
            }
            void verify(Reference expected, Z actual)
            {
                const error = abs(expected - Reference(actual.re, actual.im)) / n;
                assert(error < tolerance, format("%s forward n=%s k=%s error/n=%s",
                    T.stringof, n, k, error));
                worstForward = max(worstForward, error);
            }
            verify(complexSum, data[k]);
            if (k < bins.length) verify(realSum, bins[k]);
        }
        enforce(r.tryIrfftInto(rt, bins, samples, rw) == FftStatus.success);
        enforce(c.tryIfftInto(ct, data, data, cw) == FftStatus.success);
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
    check!real();
}
