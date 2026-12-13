import std.numeric : fft;
import std.stdio : writefln;

void main()
{
    double[8] x = [0, 1, 0, 0, 0, 0, 0, 0];
    auto z = fft!double(x[])[1];
    double power = z.re * z.re + z.im * z.im;
    writefln("%.17g", power);
}
