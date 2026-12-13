// Contrast simple recurrent twiddles with a shifted unit impulse.
import dfft;
import std.algorithm : max;
import std.complex : Complex;
import std.math : PI, cos, sin, abs;
import std.stdio : writeln, writefln;

void main()
{
    writeln("type,n,recurrence_max_power_error,native_max_power_error,real_mant_dig");
    static foreach (T; AliasSeq!(float, double))
    {
        foreach (n; [1024, 16384, 262144])
        {
            alias Z = Complex!T;
            auto x = new Z[n];
            x[] = Z(0, 0);
            x[1] = Z(1, 0);
            ComplexPlan!T(n).forward(x);
            const w = Z(cast(T)cos(2*PI/n), cast(T)-sin(2*PI/n));
            auto z = Z(1, 0);
            double recurrent = 0, native = 0;
            foreach (v; x[0 .. n/2])
            {
                recurrent = max(recurrent, abs(double(z.re)*z.re + double(z.im)*z.im - 1));
                native = max(native, abs(double(v.re)*v.re + double(v.im)*v.im - 1));
                z *= w;
            }
            writefln("%s,%d,%.7g,%.7g,%d", T.stringof, n, recurrent, native, real.mant_dig);
        }
    }
}

import std.meta : AliasSeq;
