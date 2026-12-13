// Local reference only. No library code depends on either header.
#include <complex>
#include <unsupported/Eigen/FFT>
#include <pocketfft_hdronly.h>

using Z = std::complex<double>;
extern "C" void reference(int kind, int n, const Z* src, Z* dst) {
    if (kind == 0) {
        static Eigen::FFT<double> plan;
        plan.fwd(dst, src, n);
    } else {
        const pocketfft::stride_t stride{sizeof(Z)};
        pocketfft::c2c({size_t(n)}, stride, stride, {0}, true, src, dst, 1., 1);
    }
}
