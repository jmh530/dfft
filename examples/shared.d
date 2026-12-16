// Share plans across workers. Each worker owns its buffers.
import core.thread : Thread;
import dfft;
import std.math : abs;

void main()
{
    immutable plan = FftComplexPlan!double(1024);
    immutable rp = FftRealPlan!double(1024);
    void worker() @safe
    {
        Sample[1024] buf;
        Sample[513] bins;
        double[1024] x;
        foreach (j; 0 .. 64)
        {
            x[] = 0;
            x[j] = 1;
            if (!rp.rfftInto(x[], bins[], null)) assert(0, "Invalid FFT buffers");
            if (!rp.irfftInto(bins[], x[], buf[])) assert(0, "Invalid FFT buffers");
            assert(abs(x[j] - 1) < 1e-13);
            buf[] = Sample(0, 0);
            buf[j] = Sample(1, 0);
            if (!plan.fftInto(buf[], buf[], null)) assert(0, "Invalid FFT buffers");
            if (!plan.ifftInto(buf[], buf[], null)) assert(0, "Invalid FFT buffers");
            assert(abs(buf[j].re - 1) < 1e-13);
        }
    }
    auto t = new Thread(&worker);
    t.start();
    worker();
    t.join();
}
