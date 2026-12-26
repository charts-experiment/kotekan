#include "cudaBeamUpchannelize.hpp"

#include "cudaUtils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cuda_fp16.h>
#include <stdexcept>
#include <type_traits>

namespace kotekan {

BeamUpchanWindowType parse_beam_upchan_window(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (char ch : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "rectangular" || lower == "rect" || lower == "boxcar") {
        return BeamUpchanWindowType::RECTANGULAR;
    }
    if (lower == "hann" || lower == "hanning" || lower.empty()) {
        return BeamUpchanWindowType::HANN;
    }
    throw std::invalid_argument("Unsupported beam upchannelize window_type: " + name);
}

const char* beam_upchan_window_to_string(BeamUpchanWindowType w) {
    switch (w) {
        case BeamUpchanWindowType::RECTANGULAR:
            return "rectangular";
        case BeamUpchanWindowType::HANN:
        default:
            return "hann";
    }
}

BeamUpchanFilterbankFormat parse_beam_upchan_filterbank_format(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (char ch : name) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "float16" || lower == "fp16" || lower == "half" || lower.empty()) {
        return BeamUpchanFilterbankFormat::FLOAT16;
    }
    if (lower == "float32" || lower == "fp32" || lower == "float") {
        return BeamUpchanFilterbankFormat::FLOAT32;
    }
    throw std::invalid_argument("Unsupported beam upchannelize filterbank_format: " + name);
}

const char* beam_upchan_filterbank_format_to_string(BeamUpchanFilterbankFormat fmt) {
    return (fmt == BeamUpchanFilterbankFormat::FLOAT32) ? "float32" : "float16";
}

std::size_t beam_upchan_filterbank_sample_bytes(BeamUpchanFilterbankFormat fmt) {
    return (fmt == BeamUpchanFilterbankFormat::FLOAT32) ? sizeof(float) : sizeof(__half);
}

namespace {

// Periodic 16-pt Hann weights normalized by 1/sqrt(mean(h^2)) = sqrt(8/3) * (1/sqrt(16))
// so mean power (Parseval energy per block) is preserved for flat-spectrum signals.
// h[n] = 0.5 * (1 - cos(2*pi*n/16)), sum_{n=0}^{15} h[n]^2 = 6.0, scale = 1/sqrt(6) = 0.4082482904638630
__constant__ float k_hann16_unitary[16] = {
    0.0000000000f, 0.0155380254f, 0.0597865779f, 0.1260092167f,
    0.2041241452f, 0.2822390738f, 0.3484617125f, 0.3927102651f,
    0.4082482905f, 0.3927102651f, 0.3484617125f, 0.2822390738f,
    0.2041241452f, 0.1260092167f, 0.0597865779f, 0.0155380254f,
};

__device__ __forceinline__ float2 c_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ void radix4_fwd(float2& a, float2& b, float2& c, float2& d) {
    const float2 t0 = make_float2(a.x + c.x, a.y + c.y);
    const float2 t1 = make_float2(a.x - c.x, a.y - c.y);
    const float2 t2 = make_float2(b.x + d.x, b.y + d.y);
    const float2 t3 = make_float2(b.x - d.x, b.y - d.y);
    a = make_float2(t0.x + t2.x, t0.y + t2.y);
    c = make_float2(t0.x - t2.x, t0.y - t2.y);
    // Multiply t3 by -i: (-i)*(x + i y) = y - i x
    b = make_float2(t1.x + t3.y, t1.y - t3.x);
    d = make_float2(t1.x - t3.y, t1.y + t3.x);
}

// Exact compile-time radix-4 x radix-4 forward 16-pt DFT (zero SFU __sincosf calls).
__device__ __forceinline__ void fft16_forward_in_reg(float2 x[16]) {
    constexpr float C1 = 0.92387953251128675613f; // cos(pi/8)
    constexpr float S1 = 0.38268343236508977173f; // sin(pi/8)
    constexpr float C2 = 0.70710678118654752440f; // cos(pi/4) = sin(pi/4)

    // Stage 1: four stride-4 radix-4 butterflies
    radix4_fwd(x[0], x[4], x[8], x[12]);
    radix4_fwd(x[1], x[5], x[9], x[13]);
    radix4_fwd(x[2], x[6], x[10], x[14]);
    radix4_fwd(x[3], x[7], x[11], x[15]);

    // Inter-stage twiddles W_16^(n0 * k1) = exp(-i * 2*pi * n0 * k1 / 16)
    // n0 = 1: k1 = 1, 2, 3 -> m = 1, 2, 3
    x[5] = c_mul(x[5], make_float2(C1, -S1));
    x[9] = c_mul(x[9], make_float2(C2, -C2));
    x[13] = c_mul(x[13], make_float2(S1, -C1));
    // n0 = 2: k1 = 1, 2, 3 -> m = 2, 4 (-i), 6
    x[6] = c_mul(x[6], make_float2(C2, -C2));
    x[10] = make_float2(x[10].y, -x[10].x);
    x[14] = c_mul(x[14], make_float2(-C2, -C2));
    // n0 = 3: k1 = 1, 2, 3 -> m = 3, 6, 9
    x[7] = c_mul(x[7], make_float2(S1, -C1));
    x[11] = c_mul(x[11], make_float2(-C2, -C2));
    x[15] = c_mul(x[15], make_float2(-C1, S1));

    // Stage 2: four contiguous radix-4 butterflies; result lands at X[4*k0 + k1]
    float2 r0 = x[0], r1 = x[1], r2 = x[2], r3 = x[3];
    radix4_fwd(r0, r1, r2, r3);
    float2 r4 = x[4], r5 = x[5], r6 = x[6], r7 = x[7];
    radix4_fwd(r4, r5, r6, r7);
    float2 r8 = x[8], r9 = x[9], r10 = x[10], r11 = x[11];
    radix4_fwd(r8, r9, r10, r11);
    float2 r12 = x[12], r13 = x[13], r14 = x[14], r15 = x[15];
    radix4_fwd(r12, r13, r14, r15);

    x[0] = r0;
    x[1] = r4;
    x[2] = r8;
    x[3] = r12;
    x[4] = r1;
    x[5] = r5;
    x[6] = r9;
    x[7] = r13;
    x[8] = r2;
    x[9] = r6;
    x[10] = r10;
    x[11] = r14;
    x[12] = r3;
    x[13] = r7;
    x[14] = r11;
    x[15] = r15;
}

template <bool HANN_WINDOW, bool WRITE_VOLTAGES, bool WRITE_POWER, bool INVERT_FREQ>
__global__ void __launch_bounds__(128, 4)
beam_upchannelize_16pt_kernel(const float2* __restrict__ d_formed_beams,
                                              float2* __restrict__ d_upchan_beams,
                                              float* __restrict__ d_upchan_power,
                                              const std::size_t n_time_out,
                                              const std::size_t n_freq,
                                              const std::size_t num_beams,
                                              const std::size_t max_beams_stride,
                                              const std::size_t n_pol,
                                              const std::size_t tb_chunk) {
    const std::size_t beam_block = static_cast<std::size_t>(blockIdx.x) * blockDim.x;
    const std::size_t b = beam_block + threadIdx.x;
    const std::size_t f = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (b >= num_beams || f >= n_freq) {
        return;
    }

    const std::size_t tb_start = static_cast<std::size_t>(blockIdx.z) * tb_chunk;
    if (tb_start >= n_time_out) {
        return;
    }
    const std::size_t tb_end = (tb_start + tb_chunk < n_time_out) ? (tb_start + tb_chunk) : n_time_out;

    const std::size_t in_t_stride = n_freq * max_beams_stride * n_pol;
    const std::size_t n_freq_out = n_freq * 16;
    const std::size_t out_tb_stride = n_freq_out * max_beams_stride * n_pol;
    const float inv_nt_out = 1.0f / static_cast<float>(n_time_out);

    for (std::size_t pol = 0; pol < n_pol; ++pol) {
        float p_acc[16];
        if constexpr (WRITE_POWER) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                p_acc[k] = 0.0f;
            }
        }

        const std::size_t in_fbp = (f * max_beams_stride + b) * n_pol + pol;
        const std::size_t out_fbp_base = ((f * 16) * max_beams_stride + b) * n_pol + pol;
        const std::size_t out_k_step = max_beams_stride * n_pol;

        for (std::size_t tb = tb_start; tb < tb_end; ++tb) {
            float2 x[16];
            const std::size_t t0 = tb * 16;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float2 v = __ldg(&d_formed_beams[(t0 + n) * in_t_stride + in_fbp]);
                const float w = HANN_WINDOW ? k_hann16_unitary[n] : 0.25f;
                x[n] = make_float2(v.x * w, v.y * w);
            }

            fft16_forward_in_reg(x);

            const std::size_t out_base = tb * out_tb_stride + out_fbp_base;
            #pragma unroll
            for (int out_k = 0; out_k < 16; ++out_k) {
                const int dft_k = INVERT_FREQ ? ((7 - out_k) & 15) : ((out_k + 8) & 15);
                const float2 val = x[dft_k];
                if constexpr (WRITE_VOLTAGES) {
                    d_upchan_beams[out_base + static_cast<std::size_t>(out_k) * out_k_step] = val;
                }
                if constexpr (WRITE_POWER) {
                    p_acc[out_k] = fmaf(val.x, val.x, fmaf(val.y, val.y, p_acc[out_k]));
                }
            }
        }

        if constexpr (WRITE_POWER) {
            const std::size_t p_base = b * n_freq_out + f * 16;
            #pragma unroll
            for (int out_k = 0; out_k < 16; ++out_k) {
                if (p_acc[out_k] > 0.0f) {
                    atomicAdd(&d_upchan_power[p_base + out_k], p_acc[out_k] * inv_nt_out);
                }
            }
        }
    }
}

template <DirectOutputFormat IN_FMT>
__device__ __forceinline__ float2 load_formed_sample(const void* __restrict__ base,
                                                     std::size_t idx, float scale) {
    if constexpr (IN_FMT == DirectOutputFormat::INT4X2) {
        const std::uint8_t byte = __ldg(static_cast<const std::uint8_t*>(base) + idx);
        int rq = static_cast<int>(byte & 0x0Fu);
        int iq = static_cast<int>((byte >> 4) & 0x0Fu);
        if (rq >= 8)
            rq -= 16;
        if (iq >= 8)
            iq -= 16;
        return make_float2(static_cast<float>(rq) * scale, static_cast<float>(iq) * scale);
    } else if constexpr (IN_FMT == DirectOutputFormat::INT8X2) {
        const char2 v = __ldg(static_cast<const char2*>(base) + idx);
        return make_float2(static_cast<float>(v.x) * scale, static_cast<float>(v.y) * scale);
    } else if constexpr (IN_FMT == DirectOutputFormat::FP16) {
        const __half2 h = __ldg(static_cast<const __half2*>(base) + idx);
        return __half22float2(h);
    } else {
        return __ldg(static_cast<const float2*>(base) + idx);
    }
}

template <DirectOutputFormat IN_FMT, bool HANN_WINDOW, bool INVERT_FREQ, bool OUT_FP16>
__global__ void __launch_bounds__(128, 4)
beam_upchannelize_filterbank_16pt_kernel(const void* __restrict__ d_formed_beams,
                                         void* __restrict__ d_upchan_filterbank,
                                         const std::uint8_t* __restrict__ d_rfi_mask,
                                         const std::size_t n_freq,
                                         const std::size_t num_beams,
                                         const std::size_t max_beams_stride,
                                         const std::size_t n_pol,
                                         const std::size_t presum_blocks,
                                         const std::size_t n_bins,
                                         const std::size_t rfi_chunk_size,
                                         const std::size_t n_chunks,
                                         const float input_scale) {
    const std::size_t bf = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t bin = static_cast<std::size_t>(blockIdx.y);
    const std::size_t total_bf = n_freq * max_beams_stride;
    if (bf >= total_bf || bin >= n_bins) {
        return;
    }

    const std::size_t b = bf % max_beams_stride;
    const std::size_t f = bf / max_beams_stride;
    const std::size_t n_freq_out = n_freq * 16;
    const std::size_t out_fb_base = (bin * n_freq_out + f * 16) * max_beams_stride + b;

    if (b >= num_beams) {
        #pragma unroll
        for (int out_k = 0; out_k < 16; ++out_k) {
            const std::size_t out_idx = out_fb_base + static_cast<std::size_t>(out_k) * max_beams_stride;
            if constexpr (OUT_FP16) {
                static_cast<__half*>(d_upchan_filterbank)[out_idx] = __float2half_rn(0.0f);
            } else {
                static_cast<float*>(d_upchan_filterbank)[out_idx] = 0.0f;
            }
        }
        return;
    }

    const std::size_t in_t_stride = total_bf * n_pol;
    const std::size_t in_bf_base = bf * n_pol;
    const bool use_mask = (d_rfi_mask != nullptr && n_chunks > 0 && rfi_chunk_size > 0);

    float p_acc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        p_acc[k] = 0.0f;
    }

    std::size_t valid_blocks = 0;
    const std::size_t tb_base = bin * presum_blocks;

    for (std::size_t blk = 0; blk < presum_blocks; ++blk) {
        const std::size_t t0 = (tb_base + blk) * 16;
        if (use_mask) {
            const std::size_t c = t0 / rfi_chunk_size;
            if (c < n_chunks && __ldg(&d_rfi_mask[c * n_freq + f]) != 0) {
                continue;
            }
        }

        bool blk_nonzero = false;
        for (std::size_t pol = 0; pol < n_pol; ++pol) {
            float2 x[16];
            bool pol_nonzero = false;
            const std::size_t in_col = in_bf_base + pol;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float2 v = load_formed_sample<IN_FMT>(
                    d_formed_beams, (t0 + static_cast<std::size_t>(n)) * in_t_stride + in_col,
                    input_scale);
                if (v.x != 0.0f || v.y != 0.0f) {
                    pol_nonzero = true;
                }
                const float w = HANN_WINDOW ? k_hann16_unitary[n] : 0.25f;
                x[n] = make_float2(v.x * w, v.y * w);
            }
            if (pol_nonzero) {
                blk_nonzero = true;
                fft16_forward_in_reg(x);
                #pragma unroll
                for (int out_k = 0; out_k < 16; ++out_k) {
                    const int dft_k = INVERT_FREQ ? ((7 - out_k) & 15) : ((out_k + 8) & 15);
                    const float2 val = x[dft_k];
                    p_acc[out_k] = fmaf(val.x, val.x, fmaf(val.y, val.y, p_acc[out_k]));
                }
            }
        }
        if (blk_nonzero) {
            ++valid_blocks;
        }
    }

    const float inv_valid = (valid_blocks > 0) ? (1.0f / static_cast<float>(valid_blocks)) : 0.0f;
    #pragma unroll
    for (int out_k = 0; out_k < 16; ++out_k) {
        const float p = p_acc[out_k] * inv_valid;
        const std::size_t out_idx = out_fb_base + static_cast<std::size_t>(out_k) * max_beams_stride;
        if constexpr (OUT_FP16) {
            static_cast<__half*>(d_upchan_filterbank)[out_idx] = __float2half_rn(fminf(p, 65504.0f));
        } else {
            static_cast<float*>(d_upchan_filterbank)[out_idx] = p;
        }
    }
}

} // namespace

void launch_beam_upchannelize_16pt(const float2* d_formed_beams, float2* d_upchan_beams,
                                   float* d_upchan_power, const BeamUpchannelizeConfig& cfg,
                                   cudaStream_t stream) {
    if (!d_formed_beams || cfg.n_time == 0 || cfg.n_freq == 0 || cfg.num_beams == 0) {
        return;
    }
    if (cfg.upchan_factor != 16) {
        throw std::invalid_argument("launch_beam_upchannelize_16pt: upchan_factor must be 16");
    }
    if (cfg.n_time % 16 != 0) {
        throw std::invalid_argument("launch_beam_upchannelize_16pt: n_time must be a multiple of 16");
    }

    const bool write_v = (d_upchan_beams != nullptr);
    const bool write_p = (d_upchan_power != nullptr);
    if (!write_v && !write_p) {
        return;
    }

    const std::size_t stride_beams = std::max(cfg.max_beams_stride, cfg.num_beams);
    const std::size_t n_pol = std::max<std::size_t>(1, cfg.n_pol);
    const std::size_t n_time_out = cfg.n_time / 16;
    const std::size_t n_freq_out = cfg.n_freq * 16;

    if (write_p) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
            d_upchan_power, 0, cfg.num_beams * n_freq_out * sizeof(float), stream));
    }

    // Map consecutive beams across blockDim.x so warp loads/stores are 100% coalesced
    unsigned int bx = 128;
    unsigned int by = 1;
    if (cfg.num_beams <= 16) {
        bx = 16;
        by = 8;
    } else if (cfg.num_beams <= 32) {
        bx = 32;
        by = 4;
    } else if (cfg.num_beams <= 64) {
        bx = 64;
        by = 2;
    }

    constexpr std::size_t TB_CHUNK = 16;
    const std::size_t num_tb_chunks = (n_time_out + TB_CHUNK - 1) / TB_CHUNK;
    const dim3 block_dim(bx, by);
    const dim3 grid_dim(static_cast<unsigned int>((cfg.num_beams + bx - 1) / bx),
                        static_cast<unsigned int>((cfg.n_freq + by - 1) / by),
                        static_cast<unsigned int>(num_tb_chunks));

    auto launch = [&](auto hann_tag, auto v_tag, auto p_tag, auto inv_tag) {
        constexpr bool H = decltype(hann_tag)::value;
        constexpr bool WV = decltype(v_tag)::value;
        constexpr bool WP = decltype(p_tag)::value;
        constexpr bool INV = decltype(inv_tag)::value;
        beam_upchannelize_16pt_kernel<H, WV, WP, INV><<<grid_dim, block_dim, 0, stream>>>(
            d_formed_beams, d_upchan_beams, d_upchan_power, n_time_out, cfg.n_freq, cfg.num_beams,
            stride_beams, n_pol, TB_CHUNK);
    };

    auto dispatch_inv = [&](auto hann_tag, auto v_tag, auto p_tag) {
        if (cfg.invert_fine_freq_order) {
            launch(hann_tag, v_tag, p_tag, std::true_type{});
        } else {
            launch(hann_tag, v_tag, p_tag, std::false_type{});
        }
    };

    auto dispatch_vp = [&](auto hann_tag) {
        if (write_v && write_p) {
            dispatch_inv(hann_tag, std::true_type{}, std::true_type{});
        } else if (write_v) {
            dispatch_inv(hann_tag, std::true_type{}, std::false_type{});
        } else {
            dispatch_inv(hann_tag, std::false_type{}, std::true_type{});
        }
    };

    if (cfg.window_type == BeamUpchanWindowType::HANN) {
        dispatch_vp(std::true_type{});
    } else {
        dispatch_vp(std::false_type{});
    }
    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

void launch_beam_upchannelize_filterbank_16pt(const void* d_formed_beams, void* d_upchan_filterbank,
                                              const BeamUpchannelizeConfig& cfg,
                                              cudaStream_t stream,
                                              const std::uint8_t* d_rfi_mask) {
    if (!d_formed_beams || !d_upchan_filterbank || cfg.n_time == 0 || cfg.n_freq == 0
        || cfg.max_beams_stride == 0) {
        return;
    }
    if (cfg.upchan_factor != 16) {
        throw std::invalid_argument(
            "launch_beam_upchannelize_filterbank_16pt: upchan_factor must be 16");
    }
    if (cfg.filterbank_presum_blocks == 0) {
        throw std::invalid_argument(
            "launch_beam_upchannelize_filterbank_16pt: filterbank_presum_blocks must be > 0");
    }
    const std::size_t step_samples = 16U * cfg.filterbank_presum_blocks;
    if (cfg.n_time % step_samples != 0) {
        throw std::invalid_argument(
            "launch_beam_upchannelize_filterbank_16pt: n_time must be divisible by "
            "16 * filterbank_presum_blocks");
    }

    const std::size_t stride_beams = std::max(cfg.max_beams_stride, cfg.num_beams);
    const std::size_t n_pol = std::max<std::size_t>(1, cfg.n_pol);
    const std::size_t n_bins = cfg.n_time / step_samples;
    const std::size_t total_bf = cfg.n_freq * stride_beams;
    const std::size_t n_chunks =
        (cfg.rfi_chunk_size > 0) ? ((cfg.n_time + cfg.rfi_chunk_size - 1) / cfg.rfi_chunk_size) : 0;

    constexpr unsigned int BLOCK_X = 128;
    const dim3 grid_dim(static_cast<unsigned int>((total_bf + BLOCK_X - 1) / BLOCK_X),
                        static_cast<unsigned int>(n_bins));

    auto launch = [&](auto fmt_tag, auto hann_tag, auto inv_tag, auto fp16_tag) {
        constexpr DirectOutputFormat FMT = decltype(fmt_tag)::value;
        constexpr bool H = decltype(hann_tag)::value;
        constexpr bool INV = decltype(inv_tag)::value;
        constexpr bool OUT16 = decltype(fp16_tag)::value;
        beam_upchannelize_filterbank_16pt_kernel<FMT, H, INV, OUT16><<<grid_dim, BLOCK_X, 0, stream>>>(
            d_formed_beams, d_upchan_filterbank, d_rfi_mask, cfg.n_freq, cfg.num_beams,
            stride_beams, n_pol, cfg.filterbank_presum_blocks, n_bins, cfg.rfi_chunk_size, n_chunks,
            cfg.input_scale);
    };

    auto dispatch_out = [&](auto fmt_tag, auto hann_tag, auto inv_tag) {
        if (cfg.filterbank_format == BeamUpchanFilterbankFormat::FLOAT16) {
            launch(fmt_tag, hann_tag, inv_tag, std::true_type{});
        } else {
            launch(fmt_tag, hann_tag, inv_tag, std::false_type{});
        }
    };

    auto dispatch_inv = [&](auto fmt_tag, auto hann_tag) {
        if (cfg.invert_fine_freq_order) {
            dispatch_out(fmt_tag, hann_tag, std::true_type{});
        } else {
            dispatch_out(fmt_tag, hann_tag, std::false_type{});
        }
    };

    auto dispatch_win = [&](auto fmt_tag) {
        if (cfg.window_type == BeamUpchanWindowType::HANN) {
            dispatch_inv(fmt_tag, std::true_type{});
        } else {
            dispatch_inv(fmt_tag, std::false_type{});
        }
    };

    switch (cfg.input_format) {
        case DirectOutputFormat::INT4X2:
            dispatch_win(std::integral_constant<DirectOutputFormat, DirectOutputFormat::INT4X2>{});
            break;
        case DirectOutputFormat::INT8X2:
            dispatch_win(std::integral_constant<DirectOutputFormat, DirectOutputFormat::INT8X2>{});
            break;
        case DirectOutputFormat::FP16:
            dispatch_win(std::integral_constant<DirectOutputFormat, DirectOutputFormat::FP16>{});
            break;
        case DirectOutputFormat::COMPLEX64:
        default:
            dispatch_win(
                std::integral_constant<DirectOutputFormat, DirectOutputFormat::COMPLEX64>{});
            break;
    }
    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

} // namespace kotekan
