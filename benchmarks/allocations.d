// Run with DMD -profile=gc to count allocation sites.
import dfft;

void main() @safe
{
    Sample[1024] input, output;
    Sample[513] bins;
    Sample[512] scratch;
    double[1024] x;
    x[] = 1;
    input[] = Sample(1, 1);
    auto plan = FftPlan(1024);
    auto rp = RealPlan!double(1024);
    foreach (_; 0 .. 100)
    {
        plan.forward(input[], output[]);
        plan.inverse(output[]);
        rp.forward(x[], bins[]);
        rp.inverse(bins[], x[], scratch[]);
    }
    auto a = inverseFft(fft(input[]));
    auto b = irfft(rfft(x[]), x.length);
    assert(a == input[] && b == x[]);
}
