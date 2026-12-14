// Smooth a histogram on an equally spaced grid by linear convolution.
import dfft;
import std.math : abs;

void main() @safe
{
    enum spacing = 0.25;
    double[7] counts = [4, 0, 2, 1, 0, 0, 3];
    // Probability mass at offsets -2 through 2, centered at index 2.
    double[5] kernel = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    enum n = counts.length + kernel.length - 1;

    // Zero padding keeps the tails instead of wrapping them around.
    double[n] mass, weights;
    mass[] = 0;
    weights[] = 0;
    double total = 0;
    foreach (count; counts) total += count;
    foreach (i, count; counts) mass[i] = count / total;
    weights[0 .. kernel.length] = kernel[];
    auto spectrum = rfft(mass[]);
    auto filter = rfft(weights[]);
    foreach (k, ref z; spectrum) z *= filter[k];
    auto density = irfft(spectrum, n);
    density[] /= spacing;

    // Output k is centered at (k - 2)*spacing relative to the first bin.
    // Check the full support against the weighted sum at each grid point.
    double integral = 0;
    foreach (k, value; density)
    {
        double expected = 0;
        foreach (i, count; counts)
            if (k >= i && k - i < kernel.length)
                expected += count * kernel[k - i];
        assert(abs(value - expected / (total * spacing)) < 1e-12);
        integral += value * spacing;
    }
    assert(abs(integral - 1) < 1e-12);
}
