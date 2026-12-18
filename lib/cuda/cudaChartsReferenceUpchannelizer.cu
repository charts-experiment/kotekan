#include "cudaChartsReferenceUpchannelizer.hpp"

#include <stdexcept>
#include <string>

namespace charts_reference {
namespace {

void check_launch(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// Signed 4-bit two's complement, -8..7.
__device__ __forceinline__ int ref_nibble(const unsigned int bits) {
    return bits >= 8u ? static_cast<int>(bits) - 16 : static_cast<int>(bits);
}

__global__ void reference_analysis_table_kernel(double2* table) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int>(ref_prototype_taps * ref_upchan_factor))
        return;
    const int s = idx / static_cast<int>(ref_upchan_factor);
    const int u = idx % static_cast<int>(ref_upchan_factor);

    // s' = (2s - 127)/256 is never 0 (odd numerator), so sinc needs no special case.
    const double sp = static_cast<double>(2 * s - 127) / 256.0;
    const double c = cospi(sp);
    const double sinc = sinpi(4.0 * sp) / (3.141592653589793238462643383279502884 * 4.0 * sp);
    const double h = c * c * sinc / 32.0;

    // exp(+2 pi i (u - 15.5) s / 32) = exp(-i pi (31 - 2u) s / 32). The unpacked input
    // low + i*high = i*conj(x_raw) = i*v has a reversed in-channel frequency axis, so the
    // positive exponent puts output fine channel u in ascending RF order
    // f_c + (u - 15.5)/32 * 300 kHz. Reducing (31 - 2u) s modulo 64 keeps the angle exact in fp64.
    int n = ((31 - 2 * u) * s) % 64;
    if (n < 0)
        n += 64;
    double sn, cs;
    sincospi(-static_cast<double>(n) / 32.0, &sn, &cs);
    table[idx] = make_double2(h * cs, h * sn);
}

// One thread per output (m, f, u, e), e fastest.
__global__ void reference_upchannelizer_kernel(const std::uint8_t* __restrict__ raw,
                                               const std::uint8_t* __restrict__ history,
                                               const bool history_valid,
                                               const double2* __restrict__ table,
                                               const ReferenceGain gain,
                                               float* __restrict__ out_real,
                                               float* __restrict__ out_imag,
                                               const std::size_t n_out_time,
                                               const std::size_t n_coarse,
                                               const std::size_t n_element) {
    const std::size_t total = n_out_time * n_coarse * ref_upchan_factor * n_element;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    const std::size_t e = idx % n_element;
    std::size_t rest = idx / n_element;
    const std::size_t u = rest % ref_upchan_factor;
    rest /= ref_upchan_factor;
    const std::size_t f = rest % n_coarse;
    const std::size_t m = rest / n_coarse;

    const std::size_t row = n_coarse * n_element; // bytes per raw time sample
    const long long t0 =
        static_cast<long long>(m * ref_upchan_factor) - static_cast<long long>(ref_history_samples);

    double acc_re = 0.0;
    double acc_im = 0.0;
    for (int s = 0; s < static_cast<int>(ref_prototype_taps); ++s) {
        const long long t = t0 + s;
        unsigned int byte;
        if (t >= 0) {
            byte = raw[static_cast<std::size_t>(t) * row + f * n_element + e];
        } else {
            if (!history_valid)
                continue;
            const std::size_t h = static_cast<std::size_t>(t + static_cast<long long>(ref_history_samples));
            byte = history[h * row + f * n_element + e];
        }
        const double xr = static_cast<double>(ref_nibble(byte & 0x0Fu));
        const double xi = static_cast<double>(ref_nibble((byte >> 4) & 0x0Fu));
        const double2 k = table[s * ref_upchan_factor + u];
        acc_re += k.x * xr - k.y * xi;
        acc_im += k.x * xi + k.y * xr;
    }
    const double g = static_cast<double>(gain.g[u]);
    const std::size_t out = ((m * n_coarse + f) * ref_upchan_factor + u) * n_element + e;
    out_real[out] = __double2float_rn(g * acc_re);
    out_imag[out] = __double2float_rn(g * acc_im);
}

} // namespace

void launch_reference_analysis_table(cudaStream_t stream, double2* table) {
    constexpr int n = static_cast<int>(ref_prototype_taps * ref_upchan_factor);
    reference_analysis_table_kernel<<<(n + 255) / 256, 256, 0, stream>>>(table);
    check_launch("reference_analysis_table_kernel");
}

void launch_reference_upchannelizer(cudaStream_t stream, const std::uint8_t* raw,
                                    const std::uint8_t* history, const bool history_valid,
                                    const double2* table, const ReferenceGain& gain,
                                    float* out_real, float* out_imag,
                                    const std::size_t raw_n_time, const std::size_t n_coarse,
                                    const std::size_t n_element) {
    if (raw_n_time % ref_upchan_factor != 0 || raw_n_time < ref_history_samples)
        throw std::invalid_argument("reference upchannelizer: raw_n_time must be a multiple "
                                    "of 32 and >= 96");
    const std::size_t n_out_time = raw_n_time / ref_upchan_factor;
    const std::size_t total = n_out_time * n_coarse * ref_upchan_factor * n_element;
    constexpr unsigned int threads = 256;
    const std::size_t blocks = (total + threads - 1) / threads;
    reference_upchannelizer_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        raw, history, history_valid, table, gain, out_real, out_imag, n_out_time, n_coarse,
        n_element);
    check_launch("reference_upchannelizer_kernel");
}

} // namespace charts_reference
