// Link with pocket_bridge.o and the C++ runtime.
import backend_check : checkBackend;
import pocket : Pocket;

version (WithKiss)
private void checkInteroperability()
{
    import dfft;
    import kiss : KissDouble;
    import std.complex : abs;
    import std.exception : enforce;
    import std.stdio : writeln;

    foreach (n; [15, 64, 97, 257])
    {
        auto kiss = FftComplexPlan!(double, KissDouble)(n);
        auto pocket = FftComplexPlan!(double, Pocket!double)(n);
        auto input = new Sample[n];
        foreach (i, ref z; input) z = Sample(i % 5, i % 7);
        auto bins = kiss.fft(input);
        pocket.ifftInto(bins, bins, null);
        foreach (i, z; bins) enforce(abs(z - input[i]) < 1e-11);
        auto back = kiss.ifft(pocket.fft(input));
        foreach (i, z; back) enforce(abs(z - input[i]) < 1e-11);
    }
    writeln("KissFFT and PocketFFT cross-library round trips passed");
}

void main()
{
    checkBackend!(float, Pocket!float)();
    checkBackend!(double, Pocket!double)();
    version (WithKiss) checkInteroperability();
}
