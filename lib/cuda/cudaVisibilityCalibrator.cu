#include "cudaVisibilityCalibrator.hpp"

#include <cmath>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ int32_t round_saturate(double x) {
    if (isnan(x)) {
        return 0;
    }
    x = fmin(fmax(x, -2147483648.0), 2147483647.0);
    return __double2int_rn(x);
}

// vis and out may alias when calibrating in place; do not mark them __restrict__.
__global__ void apply_visibility_calibration_kernel(const int2* vis, int2* out,
                                                    const float2* __restrict__ cal, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int2 v = vis[i];
    const float2 c = cal[i];
    const double vr = static_cast<double>(v.x);
    const double vi = static_cast<double>(v.y);
    const double cr = static_cast<double>(c.x);
    const double ci = static_cast<double>(c.y);
    out[i] = make_int2(round_saturate(fma(vr, cr, -vi * ci)),
                       round_saturate(fma(vr, ci, vi * cr)));
}

} // namespace

void launch_apply_visibility_calibration(const int32_t* d_correlation, int32_t* d_output,
                                         const float* d_calibration, size_t num_visibilities,
                                         cudaStream_t stream) {
    const unsigned int threads = 256;
    const unsigned int blocks = (unsigned int)((num_visibilities + threads - 1) / threads);
    apply_visibility_calibration_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int2*>(d_correlation), reinterpret_cast<int2*>(d_output),
        reinterpret_cast<const float2*>(d_calibration), num_visibilities);
}
