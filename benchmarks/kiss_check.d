// Build separately from the multi-library benchmark.
import dfft : Sample;
import dfft_backend : BackendPlan;
import kiss : KissDouble;
import std.complex : abs;
import std.math : PI, sin, cos;

void main()
{
    alias Plan = BackendPlan!(double, KissDouble);
    static assert(!Plan.inPlace && !Plan.hasUnordered);
    static assert(!__traits(hasMember, Plan, "requirements"));
    static assert(!__traits(compiles, Plan(4).forward(new Sample[4])));
    assert(!Plan.supports(0) && !Plan.supports(1));
    foreach (n; [2, 3, 5, 8, 15, 25, 97, 240])
    {
        auto plan = Plan(n);
        auto copy = plan;
        auto input = new Sample[n], bins = new Sample[n], restored = new Sample[n];
        foreach (pass; 0 .. 2)
        {
            foreach (i, ref z; input) z = Sample(i*7 % 11 - 5.0, (i+pass)*9 % 13 - 6.0);
            auto saved = input.dup;
            plan.forward(input, bins);
            assert(input == saved);
            foreach (k, z; bins)
            {
                auto expected = Sample(0, 0);
                foreach (i, x; input)
                {
                    const angle = -2 * PI * ((k*i) % n) / n;
                    expected += x * Sample(cast(double)cos(angle), cast(double)sin(angle));
                }
                assert(abs(expected - z) <= 1e-12 * n);
            }
            copy.inverse(bins, restored);
            foreach (i, z; input) assert(abs(z - restored[i]) < 1e-12);
        }
    }
}
