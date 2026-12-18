// External consumer for the isolated DPosterior configuration experiment.
module consumer;

import posterior;
import std.exception : enforce;
import std.math : abs;
import std.stdio : writeln;

private void compare(double[][] x, McmcWorkspace fast, McmcWorkspace direct)
    @safe pure nothrow @nogc
{
    auto expected = summarizeDraws(x, direct);
    auto actual = summarizeDraws(x, fast);
    if (!(abs(actual.bulk - expected.bulk) < 1e-11 &&
          abs(actual.tail - expected.tail) < 1e-11 &&
          abs(essMean(x, fast) - essMean(x, direct)) < 1e-11))
        assert(0);
}

void main() @safe
{
    version (DPosteriorDfft) enum accelerated = true;
    else enum accelerated = false;
    version (ExpectDfft) static assert(accelerated);
    else static assert(!accelerated);

    foreach (n; [2048, 2049])
    {
        auto x = new double[][](4, n);
        foreach (c, row; x)
            foreach (i, ref v; row) v = i + c + 2;
        auto fast = McmcWorkspace(4 * n, n);
        auto direct = McmcWorkspace(4 * n);
        compare(x, fast, direct);
        compare(x, McmcWorkspace(4 * n, 256), direct);
        if (n == 2048)
            enforce(abs(essBulk(x, fast) - 6.09200028039402) < 1e-11);
    }
    writeln("DPosteriorDfft=", accelerated, " workspace_bytes=", McmcWorkspace.sizeof);
}
