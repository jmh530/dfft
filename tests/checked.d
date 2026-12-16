import dfft;
import std.exception : collectException, enforce;
import std.math : abs;
import std.complex : abs;

// Run with contracts disabled so that failure checks cannot depend on assertions.
void main() @safe
{
    auto realPlan = FftRealPlan!double(7);
    auto complexPlan = FftComplexPlan!double(7);
    double[7] x = [1, 2, 3, 4, 5, 6, 7];
    auto bins = realPlan.rfft(x);
    auto back = realPlan.irfft(bins);
    foreach (i, v; x) enforce(abs(back[i] - v) < 1e-12);
    auto realBins = complexPlan.rfft(x);
    foreach (i, v; realBins) enforce(abs(v - bins[i]) < 1e-12);
    auto fromComplex = complexPlan.irfft(bins);
    foreach (i, v; x) enforce(abs(v - fromComplex[i]) < 1e-12);

    Sample[7] z, outBins, work;
    foreach (i, v; x) z[i] = Sample(v, -v);
    auto full = complexPlan.fft(z);
    auto restored = complexPlan.ifft(full);
    foreach (i, v; z) enforce(abs(restored[i] - v) < 1e-12);
    enforce(complexPlan.fftInto(z, outBins, work));
    enforce(outBins[] == full);
    enforce(!complexPlan.fftInto(z, outBins, null));
    enforce(!complexPlan.fftInto(z, outBins, outBins));
    enforce(!complexPlan.fftUnordered(outBins));
    enforce(outBins[] == full);
    enforce(complexPlan.ifftInto(outBins, outBins));
    foreach (i, v; z) enforce(abs(outBins[i] - v) < 1e-12);
    enforce(realPlan.rfftInto(x, bins));
    enforce(realPlan.irfftInto(bins, back));
    enforce(!realPlan.irfftInto(bins, back, null));
    foreach (i, v; x) enforce(abs(back[i] - v) < 1e-12);

    auto old = outBins;
    Sample[fftWorkspaceLength!double(7)] combined;
    enforce(!fftInto(z, outBins, combined[1 .. $]));
    enforce(!ifftInto(z, outBins, combined[0 .. 1]));
    enforce(outBins == old);
    enforce(fftInto(z, outBins, combined));
    enforce(outBins[] == full);
    enforce(ifftInto(outBins, outBins));
    foreach (i, v; z) enforce(abs(v - outBins[i]) < 1e-12);
    auto saved = bins.dup;
    enforce(!rfftInto(x, bins, combined[0 .. 2]));
    enforce(!rfftInto(x, bins[1 .. $]));
    enforce(bins == saved);
    enforce(!irfftInto(bins, back, combined[0 .. 2]));
    enforce(rfftInto(x, bins));
    enforce(irfftInto(bins, back));
    foreach (i, v; x) enforce(abs(v - back[i]) < 1e-12);
    Sample[8] overlapping;
    overlapping[] = Sample(1, 0);
    enforce(!fftInto(overlapping[0 .. 7], overlapping[1 .. 8], combined));
    enforce(!complexPlan.fftInto(overlapping[0 .. 7], overlapping[1 .. 8], work));
    foreach (v; overlapping) enforce(v == Sample(1, 0));
    enforce(!FftComplexPlan!double.init.hasUnordered);
    enforce(!complexPlan.hasUnordered);
    enforce(!complexPlan.ifftUnordered(z));
    auto eight = FftComplexPlan!double(8);
    enforce(collectException(eight.fft(z)) !is null);
    enforce(collectException(eight.ifft(full)) !is null);
    auto realEight = FftRealPlan!double(8);
    enforce(collectException(realEight.rfft(x)) !is null);
    Sample[5] five;
    five[] = Sample(0, 0);
    enforce(collectException(realEight.irfft!9(five)) !is null);
    enforce(collectException(eight.irfft!9(five)) !is null);
    enforce(realEight.irfft(five).length == 8);
    enforce(eight.hasUnordered);
    enforce(!eight.fftUnordered(z));
    enforce(eight.fftUnordered(overlapping));
    enforce(eight.ifftUnordered(overlapping));
    foreach (v; overlapping) enforce(v == Sample(1, 0));
}
