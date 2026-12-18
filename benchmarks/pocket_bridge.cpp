// Experimental test bridge. No C++ exception or ownership crosses the ABI.
#define POCKETFFT_NO_MULTITHREADING
#include <pocketfft_hdronly.h>
#include <complex>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {
template<class T>
int transform(std::size_t n, int inverse, const void* input, void* output) noexcept
{
    using Z = std::complex<T>;
    static_assert(sizeof(Z) == 2 * sizeof(T) && std::is_trivially_copyable<Z>::value,
                  "Expected interleaved real and imaginary components");
    if (n == 0 || n > (1u << 20) || !input || !output) return 1;
    try {
        // The D arrays do not contain live std::complex objects. Copy their
        // representations and exercise the same aliasing mode inside PocketFFT.
        std::vector<Z> src(n);
        std::vector<Z> dst(input == output ? 0 : n);
        std::memcpy(src.data(), input, n * sizeof(Z));
        auto* result = input == output ? src.data() : dst.data();
        const pocketfft::stride_t stride{sizeof(Z)};
        pocketfft::c2c({n}, stride, stride, {0}, !inverse, src.data(), result, T(1), 1);
        std::memcpy(output, result, n * sizeof(Z));
        return 0;
    } catch (...) {
        return 2;
    }
}
}

extern "C" int dfft_pocket_float(std::size_t n, int inverse, const void* input,
                                 void* output) noexcept
{
    return transform<float>(n, inverse, input, output);
}

extern "C" int dfft_pocket_double(std::size_t n, int inverse, const void* input,
                                  void* output) noexcept
{
    return transform<double>(n, inverse, input, output);
}
