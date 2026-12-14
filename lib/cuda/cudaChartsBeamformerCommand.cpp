#include "cudaCommand.hpp"
#include "cudaChartsUpchannelizer.hpp"
#include "cudaChartsBeamformer.hpp"
#include "chartsMetadata.hpp"
#include "chartsPacketLoss.hpp"
#include "chartsIntensityProduct.hpp"
#include "chartsWeightsNpy.hpp"
#include "cudaChartsInt4Quantizer.hpp"
#include "chartsPirateMinichunks.hpp"
#include "cudaUtils.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using namespace beamformer;

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}
void require(bool ok, const std::string& message) {
    require(ok, message.c_str());
}

// True if the key is set in the command block or any parent block (the lookup get_default
// uses), unlike Config::exists, which checks only the exact block.
bool config_has(const Config& cfg, const std::string& name, const std::string& key) {
    try {
        (void)cfg.get_value(name, key);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// GPU memory names are shared per gpu_id: a persistent int4 output named by one command (one
// shard) must not be reused by another, or both would silently write the same allocation.
void claim_exclusive_gpu_name(int gpu_id, const std::string& gpu_name, const std::string& owner) {
    static std::mutex mutex;
    static std::map<std::pair<int, std::string>, std::string> owners;
    std::lock_guard<std::mutex> lock(mutex);
    const auto [it, inserted] = owners.emplace(std::make_pair(gpu_id, gpu_name), owner);
    require(inserted || it->second == owner,
            fmt::format("GPU memory name {:s} is already used by {:s} on GPU {:d}; each shard "
                        "needs its own",
                        gpu_name, it->second, gpu_id));
}
} // namespace

class chartsBeamformerState : public cudaCommandState {
public:
    bool quantize_int8 = true;
    // false for output_format: none (only the int4 outputs are written).
    bool intensity_output = true;
    std::size_t shard_id = 0;
    std::size_t raw_n_time = 15360;
    std::size_t integration_spectra = 10;
    // Real fine-channel gain G(u), one value per fine index u (centred half-bin order),
    // repeated for every local coarse channel. Unity by default.
    std::vector<float> upchan_gain = std::vector<float>(upchannelization_factor, 1.0F);
    bool upchan_gain_unity = true;
    std::string upchan_gain_source = "unity";
    std::string upchan_gain_reference;
    // Declared normalization of the configured profile (FP16_TC_ARCHITECTURE.md §7.2 is
    // still open); recorded verbatim, never applied by the code.
    std::string upchan_gain_normalization = "none";
    std::string upchan_gain_sha256; // of the applied float32 [336*32] array
    Dimensions beamform_dims;
    Dimensions output_dims; // computed fp32 intensity, all B = num_beams beams (128 or 256)
    // int8 only: beam groups that are quantized, copied and written (output_beam_groups).
    // written_dims = output_dims with n_beams = 16G; it sizes the int8 codes and parameters,
    // never the weights, the fp32 scratch or the beamformer launch.
    BeamGroupSelection beam_groups = all_beam_groups();
    bool beam_groups_configured = false;
    Dimensions written_dims;
    std::string beam_groups_summary; // logged by the command
    std::size_t raw_voltage_bytes = 0;
    std::size_t fp32_intensity_bytes = 0;
    std::size_t output_bytes = 0;
    bool packet_loss_enabled = false;
    std::size_t exposure_bytes = 0;
    std::string weights_summary; // set for .npy weights, logged by the command
    std::string device_weights_summary; // fp16 conversion statistics, logged by the command
    bool legacy_bin_weights = false;
    nlohmann::json weights_identity; // recorded in the product descriptor
    double freq_zero_hz = 300e6;
    double freq_step_hz = 300e3;
    std::size_t quant_param_bytes = 0;
    // "tensor_core" (production) or "scalar_reference" (fp32 scalar kernel, for tests only).
    std::string beamformer_kernel = "tensor_core";
    std::string beamformer_resources_summary; // logged by the command

    __half* device_weights_fp16 = nullptr; // [f][re,im][b][e], immutable after init
    float* device_weight_scale = nullptr;  // [f][b] power-of-two scales, immutable after init
    float* device_upchan_gain = nullptr; // [336*32], immutable after init
    std::uint8_t* device_history_samples = nullptr;
    __half2* device_fine_fp16 = nullptr; // [T_raw/32][10752][64] fine voltages
    float* device_fp32_scratch = nullptr;
    Int8QuantizationParameters* device_quant_params = nullptr;
    std::uint8_t* device_raw_validity = nullptr;
    std::uint8_t* device_fine_validity = nullptr;
    std::uint8_t* device_history_validity = nullptr;
    // int4 FRB outputs (PIRATE_INT4_OUTPUT_PLAN.md WP10/WP14): pirate minichunk ring and/or
    // per-frame s-engine rows, written from the same codes.
    bool int4_enabled = false;
    bool sengine_enabled = false;
    Int4QuantizerConfig int4_config;
    std::size_t int4_reset_gap_frames = 20;
    std::string int4_static_mask_file;
    std::string int4_static_mask_sha256;
    std::size_t int4_flagged_global = 0;
    std::size_t int4_flagged_local = 0;
    double int4_scale_correction = 1.0;
    std::string int4_summary; // logged by the command
    std::uint8_t* device_int4_flags = nullptr; // [10752] local, 1 = statically flagged
    Int4SeriesStats device_int4_stats;
    std::size_t int4_series = 0;
    std::size_t pirate_ring_slots = 0;
    std::string pirate_ring_name;
    std::uint8_t* device_pirate_ring = nullptr;
    std::optional<std::int64_t> pirate_open_minichunk; // last minichunk whose slot was opened
    std::shared_ptr<PirateRingLink> pirate_link; // WP11: shared with cudaChartsMinichunkOutput
    std::size_t sengine_bytes = 0;

    // Independent of per-slot end_event, which the results thread destroys.
    cudaEvent_t workspace_ready = nullptr;
    bool workspace_submitted = false;
    bool history_initialized = false;
    std::optional<std::int64_t> expected_next_seq;

    chartsBeamformerState(Config& cfg, const std::string& name, bufferContainer& buffers,
                          cudaDeviceInterface& device) :
        cudaCommandState(cfg, name, buffers, device) {
        // Always upchannelized U = 32, K = 10; B = num_beams is 128 (default) or 256. The
        // fixed keys are still accepted with their only valid value so that a stale
        // configuration fails loudly.
        require(cfg.get_default<std::string>(name, "input_mode", "fine") == "fine",
                "input_mode: coarse was removed; the beamformer always upchannelizes (U=32)");

        const auto fmt_str = cfg.get_default<std::string>(name, "output_format", "int8");
        require(fmt_str == "float32" || fmt_str == "int8" || fmt_str == "none",
                "output_format must be 'float32', 'int8' or 'none'");
        quantize_int8 = (fmt_str == "int8");
        // none: no per-frame intensity product; only the int4 outputs (checked below).
        intensity_output = (fmt_str != "none");
        // Looked up like every other key of this command (the command block, then its parent
        // blocks), so a selection set at the cudaProcess level or the root is honoured, not
        // silently ignored. Strictly a list of integers (no floats or booleans).
        std::optional<nlohmann::json> groups_value;
        try {
            groups_value = cfg.get_value(name, "output_beam_groups");
        } catch (const std::runtime_error&) {
        }
        beam_groups_configured = groups_value.has_value();
        std::vector<std::int64_t> configured_groups; // validated against B below
        if (beam_groups_configured) {
            require(quantize_int8, "output_beam_groups requires output_format: int8; float32 "
                                   "is a full diagnostic product");
            require(groups_value->is_array(), "output_beam_groups must be a list of integers");
            for (const auto& item : *groups_value) {
                require(item.is_number_integer(), "output_beam_groups must be a list of integers");
                configured_groups.push_back(item.get<std::int64_t>());
            }
        }

        shard_id = cfg.get_default<std::size_t>(name, "shard_id", 0);
        require(shard_id < frequency_shard_count, "shard_id must be 0 or 1");

        raw_n_time = cfg.get<std::size_t>(name, "samples_per_data_set");
        const std::size_t n_ant = cfg.get_default<std::size_t>(name, "num_elements", 64);
        const std::size_t n_beams = cfg.get_default<std::size_t>(name, "num_beams", beam_count);
        require(cfg.get_default<std::size_t>(name, "max_beams", beam_count) == beam_count,
                "max_beams was removed; set num_beams (128 or 256)");
        require(n_ant == 32 || n_ant == 64, "num_elements must be 32 or 64");
        require(is_supported_beam_count(n_beams), "num_beams must be 128 or 256");
        beam_groups = beam_groups_configured
                          ? make_beam_group_selection(configured_groups, n_beams)
                          : all_beam_groups(n_beams);

        require(raw_n_time >= pfb_history_samples && raw_n_time % upchannelization_factor == 0,
                "samples_per_data_set must be >= 96 and divisible by 32");
        integration_spectra = cfg.get_default<std::size_t>(name, "integration_spectra", 10);
        require(integration_spectra == 10, "integration_spectra must be 10");
        beamform_dims = {raw_n_time / upchannelization_factor, fine_frequency_channels, n_ant,
                         n_beams};

        require(!cfg.exists(name, "quantize_clamp"),
                "quantize_clamp was removed: fine voltages are fp16 with no clamp or int4 "
                "re-quantization");

        beamformer_kernel =
            cfg.get_default<std::string>(name, "beamformer_kernel", "tensor_core");
        require(beamformer_kernel == "tensor_core" || beamformer_kernel == "scalar_reference",
                "beamformer_kernel must be 'tensor_core' or 'scalar_reference' (the scalar "
                "fp32 kernel is a test reference)");
        if (beamformer_kernel == "tensor_core") {
            const TensorCoreKernelResources r = tensor_core_beamformer_resources(n_ant);
            beamformer_resources_summary =
                fmt::format("{} registers/thread, {} B static shared, {} threads/block, "
                            "{} resident blocks/SM",
                            r.registers_per_thread, r.static_shared_bytes, r.threads_per_block,
                            r.blocks_per_sm);
        } else {
            beamformer_resources_summary = "test reference, not for production timing";
        }

        upchan_gain = cfg.get_default<std::vector<float>>(name, "upchan_gain", upchan_gain);
        require(upchan_gain.size() == upchannelization_factor,
                "upchan_gain must have 32 values, one per fine index u");
        for (const float g : upchan_gain)
            require(std::isfinite(g) && g > 0.0F && g <= maximum_upchan_gain,
                    "upchan_gain values must be finite, > 0 and <= 3000 (fp16 range)");
        upchan_gain_unity = true;
        for (const float g : upchan_gain)
            upchan_gain_unity = upchan_gain_unity && g == 1.0F;
        upchan_gain_source = cfg.get_default<std::string>(
            name, "upchan_gain_source", upchan_gain_unity ? "unity" : "");
        require(upchan_gain_source == "unity" || upchan_gain_source == "analytic"
                    || upchan_gain_source == "measured",
                "upchan_gain_source must be 'unity', 'analytic' or 'measured'");
        require((upchan_gain_source == "unity") == upchan_gain_unity,
                "upchan_gain_source 'unity' is required for, and only for, all-unity upchan_gain");
        upchan_gain_reference = cfg.get_default<std::string>(name, "upchan_gain_reference", "");
        upchan_gain_normalization = cfg.get_default<std::string>(
            name, "upchan_gain_normalization", upchan_gain_unity ? "none" : "unspecified");
        require(!upchan_gain_normalization.empty(),
                "upchan_gain_normalization must not be empty");
        require(!upchan_gain_unity || upchan_gain_normalization == "none",
                "upchan_gain_normalization must be 'none' for all-unity upchan_gain");

        output_dims = {integrated_time_count(beamform_dims.n_time, integration_spectra),
                       beamform_dims.n_freq, n_ant, n_beams};
        raw_voltage_bytes = raw_n_time * local_frequency_channels * n_ant;
        written_dims = output_dims;
        written_dims.n_beams = beam_groups.written_beams();
        const std::size_t output_samples =
            output_dims.n_time * output_dims.n_freq * output_dims.n_beams;
        fp32_intensity_bytes = output_samples * sizeof(float);
        output_bytes = !intensity_output ? 0
                       : quantize_int8 ? (written_dims.n_time * written_dims.n_freq
                                          * written_dims.n_beams * sizeof(std::int8_t))
                                       : fp32_intensity_bytes;
        {
            const auto groups = beam_groups.groups();
            const auto beams = beam_groups.written_beam_indices();
            std::string group_list;
            std::string ranges;
            for (const auto g : groups) {
                const char* sep = group_list.empty() ? "" : ", ";
                group_list += fmt::format("{:s}{:d}", sep, g);
                ranges += fmt::format("{:s}{:d}-{:d}", sep, g * quantization_chunk_beam,
                                      g * quantization_chunk_beam + quantization_chunk_beam - 1);
            }
            beam_groups_summary = fmt::format(
                "writes {:d} of {:d} computed beams: groups [{:s}] = beams {:s}{:s}",
                beams.size(), output_dims.n_beams, group_list, ranges,
                beam_groups_configured ? "" : " (default, all)");
        }

        packet_loss_enabled = !cfg.get_default<std::string>(name, "gpu_mem_missing", "").empty();
        if (packet_loss_enabled) {
            require(n_ant == 64, "handler masks require 64 CHARTS elements");
            exposure_bytes = output_dims.n_time * local_frequency_channels * sizeof(std::uint8_t);
            device_raw_validity = static_cast<std::uint8_t*>(
                device.get_gpu_memory(name + "/raw_validity", raw_n_time));
            device_fine_validity = static_cast<std::uint8_t*>(
                device.get_gpu_memory(name + "/fine_validity", beamform_dims.n_time));
            device_history_validity = static_cast<std::uint8_t*>(
                device.get_gpu_memory(name + "/history_validity", pfb_history_samples));
            CHECK_CUDA_ERROR(cudaMemset(device_history_validity, 0, pfb_history_samples));
        }
        CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&workspace_ready, cudaEventDisableTiming));

        configure_int4(cfg, name, device, n_beams);

        freq_zero_hz = cfg.get_default<double>(name, "frequency_zero_hz", 300e6);
        freq_step_hz = cfg.get_default<double>(name, "frequency_step_hz", 300e3);
        const float spacing_m = cfg.get_default<float>(name, "spacing_m", 0.6F);
        // Diagnostic default grid (no weights_file): l spans [-0.64, 0.64) at B = 128 and 256.
        const float beam_l_step = cfg.get_default<float>(
            name, "beam_l_step", 0.01F * static_cast<float>(beam_count) / static_cast<float>(n_beams));

        Weights host_weights;
        const std::string weights_file = cfg.get_default<std::string>(name, "weights_file", "");
        if (!weights_file.empty()) {
            const std::size_t expected_count =
                beamform_dims.n_beams * beamform_dims.n_freq * beamform_dims.n_ant;
            const bool is_npy = weights_file.size() > 4
                                && weights_file.compare(weights_file.size() - 4, 4, ".npy") == 0;
            if (is_npy) {
                // Combined gain-correction and steering coefficients from
                // charts/scripts/build_beamformer_weights.py. A descriptor is required.
                const NpyWeightsExpectation expect{"fine", shard_id, beamform_dims.n_beams,
                                                   beamform_dims.n_freq, beamform_dims.n_ant};
                const std::string descriptor_file = cfg.get_default<std::string>(
                    name, "weights_descriptor",
                    weights_file.substr(0, weights_file.size() - 4) + ".json");
                nlohmann::json descriptor;
                try {
                    std::ifstream din(descriptor_file);
                    require(bool(din), "cannot open weights_descriptor");
                    din >> descriptor;
                    const NpyWeightsInfo info = validate_weights_descriptor(descriptor, expect);
                    check_descriptor_frequency(
                        descriptor,
                        shard_frequencies_hz(shard_id, freq_zero_hz, freq_step_hz),
                        freq_zero_hz, freq_step_hz);
                    const auto bytes = read_whole_file(weights_file);
                    host_weights = parse_npy_complex64(bytes, expect);
                    check_npy_sha256(bytes, info.sha256);
                    weights_identity = {{"source", "npy"},
                                        {"file", weights_file},
                                        {"descriptor", descriptor_file},
                                        {"sha256", info.sha256},
                                        {"sha256_verified", true},
                                        {"builder_version", descriptor["version"]},
                                        {"calibrated", info.calibrated},
                                        {"calibration_note", info.calibration_note},
                                        {"flagged_channel_antennas",
                                         info.flagged_channel_antennas}};
                    weights_summary = fmt::format(
                        "{} shard {} {}: calibrated={} flagged_channel_antennas={} sha256={} "
                        "note='{}'",
                        weights_file, shard_id, expect.mode, info.calibrated,
                        info.flagged_channel_antennas, info.sha256, info.calibration_note);
                } catch (const nlohmann::json::exception& e) {
                    throw std::invalid_argument(std::string("weights_descriptor: ") + e.what());
                }
            } else {
                // Legacy raw complex64 payload: the size must match exactly (a .npy renamed
                // to .bin or a file for another mode/shard is rejected).
                const auto bytes = read_whole_file(weights_file);
                require(bytes.size() == expected_count * sizeof(ComplexFloat),
                        "weights_file byte size mismatch");
                host_weights.resize(expected_count);
                std::memcpy(host_weights.data(), bytes.data(), bytes.size());
                legacy_bin_weights = true;
                weights_identity = {{"source", "legacy_bin"},
                                    {"file", weights_file},
                                    {"sha256", detail::sha256_hex(bytes.data(), bytes.size())},
                                    {"sha256_verified", false},
                                    {"sha256_origin", "computed from the loaded bytes; no "
                                                      "declared hash to check against"},
                                    {"calibrated", nullptr},
                                    {"note", "no descriptor: conventions and calibration "
                                             "are not declared"}};
            }
        } else {
            const auto positions = default_positions(n_ant, spacing_m);
            const auto directions = default_beam_grid(n_beams, beam_l_step, 0.0F);
            const auto freqs = shard_frequencies_hz(shard_id, freq_zero_hz, freq_step_hz);
            weights_identity = {{"source", "generated_default_geometry"},
                                {"calibrated", false},
                                {"spacing_m", spacing_m},
                                {"beam_l_step", beam_l_step},
                                {"note", "diagnostic only; never use for sky pointing"}};
            host_weights = generate_weights(beamform_dims, positions, freqs, directions);
        }

        // fp16 device weights with a power-of-two scale per (beam, fine channel), converted
        // once here from the canonical complex64 [B][F][E] (FP16_TC_ARCHITECTURE.md WP2).
        {
            const Fp16Weights w16 = convert_weights_fp16(host_weights, beamform_dims);
            Weights().swap(host_weights);
            const std::size_t value_bytes = w16.values.size() * sizeof(__half);
            const std::size_t scale_bytes = w16.scale.size() * sizeof(float);
            // Identity of what the GPU applies: fp16 planes then float32 scales, little-endian.
            std::string effective_sha256;
            {
                std::vector<char> effective(value_bytes + scale_bytes);
                std::memcpy(effective.data(), w16.values.data(), value_bytes);
                std::memcpy(effective.data() + value_bytes, w16.scale.data(), scale_bytes);
                effective_sha256 = detail::sha256_hex(effective.data(), effective.size());
            }
            weights_identity["device"] = {
                {"precision", "fp16"},
                {"layout", "fp16 [F][2][B][E] (plane 0 real, 1 imaginary), then float32 scale "
                           "[F][B]; little-endian"},
                {"scale_rule", "s[b,f] = 2^k, smallest integer k with 2^(2k) >= "
                               "max_e(Re W^2 + Im W^2) (float32 components squared and summed in "
                               "float64); W16 = fp16 round-to-nearest-even of W / s; s = 0 and "
                               "W16 = 0 when every weight of (b, f) is zero"},
                {"power", "P = sum over the window of (s*Yr)^2 + (s*Yi)^2, "
                          "Y = sum_e W16[b,f,e] x[f,e]"},
                {"effective_sha256", effective_sha256},
                {"effective_sha256_of", "fp16 value bytes followed by float32 scale bytes"},
                {"max_relative_error", w16.max_relative_error},
                {"rms_relative_error", w16.rms_relative_error},
                {"relative_error_definition", "|s*W16 - W| / max_e |W[b,f,e]| over the elements "
                                              "of (b, f) with nonzero weights"},
                {"zero_beam_channels", w16.zero_beam_channels},
                {"fp16_subnormal_components", w16.subnormal_components},
                {"fp16_flushed_components", w16.flushed_components}};
            device_weights_summary = fmt::format(
                "fp16 weights: max rel error {:.3e}, rms {:.3e}, zero (b,f) {}, subnormal {}, "
                "flushed {}, effective sha256 {}",
                w16.max_relative_error, w16.rms_relative_error, w16.zero_beam_channels,
                w16.subnormal_components, w16.flushed_components, effective_sha256);
            device_weights_fp16 = static_cast<__half*>(
                device.get_gpu_memory(name + "/weights_fp16", value_bytes));
            device_weight_scale = static_cast<float*>(
                device.get_gpu_memory(name + "/weight_scale", scale_bytes));
            (void)cudaGetLastError();
            CHECK_CUDA_ERROR(cudaMemcpy(device_weights_fp16, w16.values.data(), value_bytes,
                                        cudaMemcpyHostToDevice));
            CHECK_CUDA_ERROR(cudaMemcpy(device_weight_scale, w16.scale.data(), scale_bytes,
                                        cudaMemcpyHostToDevice));
        }

        {
            const std::size_t history_bytes =
                local_frequency_channels * n_ant * pfb_history_samples;
            device_history_samples = static_cast<std::uint8_t*>(
                device.get_gpu_memory(name + "/pfb_history", history_bytes));
            CHECK_CUDA_ERROR(cudaMemset(device_history_samples, 0, history_bytes));

            const std::size_t fine_bytes =
                beamform_dims.n_time * beamform_dims.n_freq * beamform_dims.n_ant * sizeof(__half2);
            device_fine_fp16 = static_cast<__half2*>(
                device.get_gpu_memory(name + "/fine_fp16", fine_bytes));

            // Per-shard global memory (not __constant__, which every instance of the module
            // shares). Written once here, before any frame, and only read afterwards.
            std::vector<float> applied(fine_frequency_channels);
            for (std::size_t f = 0; f < local_frequency_channels; ++f)
                for (std::size_t u = 0; u < upchannelization_factor; ++u)
                    applied[f * upchannelization_factor + u] = upchan_gain[u];
            const std::size_t gain_bytes = applied.size() * sizeof(float);
            upchan_gain_sha256 = detail::sha256_hex(reinterpret_cast<const char*>(applied.data()),
                                                    gain_bytes);
            device_upchan_gain =
                static_cast<float*>(device.get_gpu_memory(name + "/upchan_gain", gain_bytes));
            CHECK_CUDA_ERROR(cudaMemcpy(device_upchan_gain, applied.data(), gain_bytes,
                                        cudaMemcpyHostToDevice));
        }

        // The beamformer writes the fp32 intensity straight into the float32 output; int8 and
        // none (int4 outputs only) need a scratch that the quantizers read.
        if (quantize_int8 || !intensity_output)
            device_fp32_scratch = static_cast<float*>(
                device.get_gpu_memory(name + "/fp32_scratch", fp32_intensity_bytes));
        if (quantize_int8) {
            quant_param_bytes =
                quantization_parameter_count(written_dims) * sizeof(Int8QuantizationParameters);
            // Used only when the parameters are not exported (gpu_mem_quant_params unset).
            device_quant_params = static_cast<Int8QuantizationParameters*>(
                device.get_gpu_memory(name + "/quant_params", quant_param_bytes));
        }
    }

    ~chartsBeamformerState() {
        if (workspace_ready)
            cudaEventDestroy(workspace_ready);
    }

    nlohmann::json int4_descriptor() const;

private:
    void configure_int4(Config& cfg, const std::string& name, cudaDeviceInterface& device,
                        std::size_t n_beams);
};

// int4 outputs: pirate minichunk ring (pirate_ring_minichunks > 0) and/or s-engine rows
// (gpu_mem_sengine). Both need the exposure of the handler masks for sample validity.
void chartsBeamformerState::configure_int4(Config& cfg, const std::string& name,
                                           cudaDeviceInterface& device,
                                           const std::size_t n_beams) {
    static const char* const int4_keys[] = {
        "int4_center",           "int4_window_frames",   "int4_clip_sigma",
        "int4_warmup_frames",    "int4_min_update_samples", "int4_reset_gap_frames",
        "int4_static_mask_file", "gpu_mem_pirate_ring",  "out_buf_sengine"};
    pirate_ring_slots = cfg.get_default<std::size_t>(name, "pirate_ring_minichunks", 0);
    sengine_enabled = !cfg.get_default<std::string>(name, "gpu_mem_sengine", "").empty();
    int4_enabled = pirate_ring_slots > 0 || sengine_enabled;
    require(intensity_output || int4_enabled,
            "output_format: none requires an int4 output (pirate_ring_minichunks > 0 or "
            "gpu_mem_sengine)");
    if (!int4_enabled) {
        for (const char* key : int4_keys)
            require(!config_has(cfg, name, key),
                    fmt::format("{:s} requires an int4 output (pirate_ring_minichunks > 0 or "
                                "gpu_mem_sengine)",
                                key));
        return;
    }
    require(packet_loss_enabled,
            "int4 outputs require the handler masks (gpu_mem_missing): sample validity comes "
            "from the exposure; there is no all-valid fallback");
    require(raw_n_time % static_cast<std::size_t>(int4_seq_per_sample) == 0
                && output_dims.n_time <= int4_max_windows,
            "int4 outputs need complete windows (samples_per_data_set a multiple of 320) and "
            "at most 48 windows per frame (samples_per_data_set <= 15360)");
    require(n_beams % int4_tile_beams == 0, "int4 outputs need num_beams a multiple of 32");

    const auto center = cfg.get_default<std::string>(name, "int4_center", "median");
    require(center == "median" || center == "clipped_mean",
            "int4_center must be 'median' or 'clipped_mean'");
    int4_config.center = center == "median" ? Int4Center::median : Int4Center::clipped_mean;
    const auto window = cfg.get_default<std::int64_t>(name, "int4_window_frames", 20);
    const auto warmup = cfg.get_default<std::int64_t>(name, "int4_warmup_frames", 20);
    const auto min_update = cfg.get_default<std::int64_t>(name, "int4_min_update_samples", 16);
    const auto reset_gap = cfg.get_default<std::int64_t>(name, "int4_reset_gap_frames", 20);
    const double clip = cfg.get_default<double>(name, "int4_clip_sigma", 4.0);
    require(window >= 1 && window <= int4_count_max, "int4_window_frames must be in 1..65535");
    require(warmup >= 1 && warmup <= int4_count_max, "int4_warmup_frames must be in 1..65535");
    require(min_update >= 2 && static_cast<std::size_t>(min_update) <= output_dims.n_time,
            "int4_min_update_samples must be in 2..windows per frame");
    require(reset_gap >= 1, "int4_reset_gap_frames must be >= 1");
    require(std::isfinite(clip) && clip > 0.0 && std::isfinite(static_cast<float>(clip)),
            "int4_clip_sigma must be finite and > 0");
    int4_config.window_frames = static_cast<unsigned int>(window);
    int4_config.warmup_frames = static_cast<unsigned int>(warmup);
    int4_config.min_update_samples = static_cast<unsigned int>(min_update);
    int4_config.clip_sigma = static_cast<float>(clip);
    int4_reset_gap_frames = static_cast<std::size_t>(reset_gap);

    // Static channel mask of the whole band (shared by both shards and senders).
    std::vector<std::uint8_t> global_mask;
    int4_static_mask_file = cfg.get_default<std::string>(name, "int4_static_mask_file", "");
    if (!int4_static_mask_file.empty()) {
        const auto bytes = read_whole_file(int4_static_mask_file);
        global_mask = parse_static_mask_npy(bytes);
        int4_static_mask_sha256 = detail::sha256_hex(bytes.data(), bytes.size());
    }
    int4_scale_correction = int4_scale_correction_of(global_mask);
    std::vector<std::uint8_t> local_flags(fine_frequency_channels, 0);
    for (const auto v : global_mask)
        int4_flagged_global += v;
    if (!global_mask.empty())
        for (std::size_t g = 0; g < fine_frequency_channels; ++g) {
            local_flags[g] = global_mask[shard_id * fine_frequency_channels + g];
            int4_flagged_local += local_flags[g];
        }
    device_int4_flags = static_cast<std::uint8_t*>(
        device.get_gpu_memory(name + "/int4_flags", fine_frequency_channels));
    CHECK_CUDA_ERROR(cudaMemcpy(device_int4_flags, local_flags.data(), local_flags.size(),
                                cudaMemcpyHostToDevice));

    // Per-(channel, beam) statistics, zero = not started.
    int4_series = fine_frequency_channels * n_beams;
    device_int4_stats.center = static_cast<float*>(
        device.get_gpu_memory(name + "/int4_center", int4_series * sizeof(float)));
    device_int4_stats.spread = static_cast<float*>(
        device.get_gpu_memory(name + "/int4_spread", int4_series * sizeof(float)));
    device_int4_stats.counters = static_cast<std::uint32_t*>(
        device.get_gpu_memory(name + "/int4_counters", int4_series * sizeof(std::uint32_t)));
    CHECK_CUDA_ERROR(cudaMemset(device_int4_stats.center, 0, int4_series * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMemset(device_int4_stats.spread, 0, int4_series * sizeof(float)));
    CHECK_CUDA_ERROR(
        cudaMemset(device_int4_stats.counters, 0, int4_series * sizeof(std::uint32_t)));

    if (pirate_ring_slots > 0) {
        // GPU memory names are shared per gpu_id: the copy command (WP11) finds the ring by
        // this name, and each shard needs its own.
        pirate_ring_name = cfg.get_default<std::string>(name, "gpu_mem_pirate_ring", "");
        require(!pirate_ring_name.empty(),
                "pirate_ring_minichunks > 0 requires gpu_mem_pirate_ring");
        claim_exclusive_gpu_name(device.get_gpu_id(), pirate_ring_name, name);
        const std::size_t slot = pirate_slot_bytes(n_beams, fine_frequency_channels);
        device_pirate_ring = static_cast<std::uint8_t*>(
            device.get_gpu_memory(pirate_ring_name, pirate_ring_slots * slot));
        // Part A is constant (static mask and c): written once into every slot. Part B starts
        // all -8 (0x88); each slot is refilled when a new minichunk opens it.
        const auto part_a = pirate_part_a(n_beams, local_flags, int4_scale_correction);
        for (std::size_t r = 0; r < pirate_ring_slots; ++r) {
            CHECK_CUDA_ERROR(cudaMemcpy(device_pirate_ring + r * slot, part_a.data(),
                                        pirate_part_a_bytes(n_beams, fine_frequency_channels),
                                        cudaMemcpyHostToDevice));
            CHECK_CUDA_ERROR(cudaMemset(
                device_pirate_ring + r * slot + pirate_part_a_bytes(n_beams, fine_frequency_channels),
                0x88, pirate_part_b_bytes(n_beams, fine_frequency_channels)));
        }
        // WP11: slot release and ring-written events, shared with the copy command.
        pirate_link = pirate_ring_link(device.get_gpu_id(), pirate_ring_name);
        pirate_link->attach_beamformer(
            name, device_pirate_ring, pirate_ring_slots, n_beams, fine_frequency_channels,
            {static_cast<std::int64_t>(raw_n_time),
             static_cast<std::int64_t>(int4_config.warmup_frames),
             static_cast<std::int64_t>(int4_reset_gap_frames)});
    } else {
        require(!config_has(cfg, name, "gpu_mem_pirate_ring"),
                "gpu_mem_pirate_ring requires pirate_ring_minichunks > 0");
    }
    if (sengine_enabled)
        sengine_bytes = sengine_frame_bytes(output_dims.n_time, n_beams, fine_frequency_channels);
    else
        require(!config_has(cfg, name, "out_buf_sengine"),
                "out_buf_sengine requires gpu_mem_sengine");

    int4_summary = fmt::format(
        "int4 {:s}{:s}: centre {:s}, window {:d} frames, clip {:g} sigma, warm-up {:d} frames, "
        "min {:d} samples, reset gap {:d} frames; static mask {:s} ({:d} flagged in band, {:d} "
        "in shard), c = {:.6f}",
        pirate_ring_slots > 0 ? fmt::format("pirate ring {:d} x {:d} B", pirate_ring_slots,
                                            pirate_slot_bytes(n_beams, fine_frequency_channels))
                              : std::string("no pirate ring"),
        sengine_enabled ? fmt::format(", s-engine rows {:d} B/frame", sengine_bytes)
                        : std::string(", no s-engine rows"),
        int4_center_name(int4_config.center), int4_config.window_frames, int4_config.clip_sigma,
        int4_config.warmup_frames, int4_config.min_update_samples, int4_reset_gap_frames,
        int4_static_mask_file.empty() ? std::string("none") : int4_static_mask_file,
        int4_flagged_global, int4_flagged_local, int4_scale_correction);
}

nlohmann::json chartsBeamformerState::int4_descriptor() const {
    using nlohmann::json;
    if (!int4_enabled)
        return nullptr;
    const std::size_t n_beams = output_dims.n_beams;
    const std::size_t n_freq = fine_frequency_channels;
    json d = {
        {"schema", "charts-int4-frb-v1"},
        {"plan", "PIRATE_INT4_OUTPUT_PLAN.md sections 3, 4, 5, 9 (WP10, WP14)"},
        {"input", "fp32 intensity [T][F][B] of this frame; a sample is valid iff its exposure "
                  "is 10 and its intensity is finite"},
        {"codes",
         {{"rule", "q = clamp(rint((x - m) * (2 / s)), -7, 7), float32, rint half to even; 2 "
                   "levels per sigma"},
          {"masked", -8},
          {"masked_when", "invalid sample, statically flagged channel, series not warm "
                          "(fewer than warmup_frames updates), or degenerate statistics "
                          "(not finite, s <= 0, s <= 1e-6 |m|)"}}},
        {"statistics",
         {{"center", int4_center_name(int4_config.center)},
          {"spread", int4_config.center == Int4Center::median
                         ? "(p84 - p16) / 2, Hyndman-Fan type 8 percentiles"
                         : "sqrt(sum (x - mean)^2 / (n - 1))"},
          {"per", "(fine channel, beam), statistics of the accepted samples of each frame"},
          {"accepted", "valid and (first update or |x - m| <= clip_sigma * s)"},
          {"update", "first update m = c, s = d; then alpha = 1/(n+1) while n+1 < "
                     "window_frames, else 1/window_frames; m += alpha (c - m), "
                     "s += alpha (d - s); causal: after the frame is quantized"},
          {"window_frames", int4_config.window_frames},
          {"clip_sigma", int4_config.clip_sigma},
          {"warmup_frames", int4_config.warmup_frames},
          {"min_update_samples", int4_config.min_update_samples},
          {"stale_restart", "a series restarts (warm-up again) after window_frames consecutive "
                            "frames with at least min_update_samples valid samples but fewer "
                            "accepted; frames with fewer valid samples neither count nor end "
                            "the streak"},
          {"reset_gap_frames", int4_reset_gap_frames},
          {"reset_gap_rule", "a gap of at least reset_gap_frames missing raw frames restarts "
                             "every series; shorter gaps keep the statistics"},
          {"reference", "test_charts/sim/int4_quantizer.py (bit-exact)"}}},
        {"static_mask",
         {{"file", int4_static_mask_file.empty() ? json(nullptr) : json(int4_static_mask_file)},
          {"sha256", int4_static_mask_sha256.empty() ? json(nullptr)
                                                     : json(int4_static_mask_sha256)},
          {"index", "global fine channel g = 10752 * shard + 32 f + u, 1 = flagged"},
          {"flagged_in_band", int4_flagged_global},
          {"flagged_in_shard", int4_flagged_local}}},
        {"scale_correction", int4_scale_correction},
        {"scale_correction_rule", "c = sqrt(21504 / N_good), N_good from the static mask of "
                                  "the whole band; pirate assumes unit variance per channel"},
        {"pirate", nullptr},
        {"sengine", nullptr},
    };
    if (pirate_ring_slots > 0)
        d["pirate"] = {
            {"gpu_mem", pirate_ring_name},
            {"slots", pirate_ring_slots},
            {"slot_bytes", pirate_slot_bytes(n_beams, n_freq)},
            {"layout", "float16 Part A [B][F][2] (scale, offset), then int4 Part B [B][F][256], "
                       "C order, beam slowest, time fastest; byte k = q[2k] & 0xF | "
                       "(q[2k+1] & 0xF) << 4"},
            {"part_a", "(fp16(fp32(0.5 c)), 0) for good channels, (0.5, 0) for flagged ones; "
                       "constant, written once into every slot"},
            {"placement", "sample w of a frame at seq is FRB sample seq/320 + w, minichunk "
                          "(seq/320 + w) / 256 in slot minichunk % slots, position "
                          "(seq/320 + w) % 256; a slot is filled with -8 when a minichunk "
                          "first opens it; a slot is refilled only after the copy of its "
                          "previous minichunk (WP11 slot release events)"},
            {"channel", "local fine channel g = 32 f + u, ascending frequency"},
            {"beams", n_beams},
            {"host_output", nullptr}};
    if (pirate_ring_slots > 0 && pirate_link && pirate_link->host_output) {
        const PirateHostOutput& h = *pirate_link->host_output;
        const std::size_t nb = h.beam_end - h.beam_begin;
        d["pirate"]["host_output"] = {
            {"command", h.command},
            {"buffer", h.buffer},
            {"num_frames", h.num_frames},
            {"copy_beam_range", json::array({h.beam_begin, h.beam_end})},
            {"frame_bytes", h.frame_bytes},
            {"frame_layout",
             fmt::format("pirateNetworkSend frame of nb = {:d} beams: float16 Part A [nb][F][2] "
                         "of beams [{:d}, {:d}), then int4 Part B [nb][F][256] of the same "
                         "beams; stage num_beams = {:d}, freq_channel_range = [{:d}, {:d})",
                         nb, h.beam_begin, h.beam_end, nb, n_freq * shard_id,
                         n_freq * (shard_id + 1))},
            {"emission", "minichunk m is copied in the first frame that no longer writes it "
                         "(one frame after its last sample, or at a seq jump past it), before "
                         "that frame's beamformer can refill its slot; minichunks never opened "
                         "are never sent"},
            {"start_rule", "a minichunk is eligible when it opens if 256 m >= first FRB sample "
                           "of the (warmup_frames + 1)-th frame since the start or the last "
                           "statistics reset (frames counted regardless of validity; a "
                           "necessary condition, so cold series can still be -8) and, before "
                           "the first emission of the run, m % 8 == 0 (fpga_seq_num a multiple "
                           "of 655360); after a reset no re-alignment; ineligible minichunks "
                           "are never sent"},
            {"align_minichunks", pirate_align_minichunks},
            {"warmup_frames", int4_config.warmup_frames},
            {"reset_gap_frames", int4_reset_gap_frames},
            {"metadata", "chartsMetadata: deep copy of the raw frame that opened the minichunk, "
                         "then fpga_seq_num = 81920 m, time_downsampling_fpga = 320, "
                         "lost_timesamples = FRB samples of the minichunk no received frame "
                         "wrote (all -8), frame_counter = emission index of the shard, no array "
                         "description (dims = -1)"}};
    }
    if (sengine_enabled)
        d["sengine"] = {
            {"dtype", "uint8"},
            {"shape", {output_dims.n_time, n_beams, n_freq / 2}},
            {"frame_bytes", sengine_bytes},
            {"levels", "q + 7 for q in -7..7, 15 for q = -8 (s-engine decodes 90 + 5 level, "
                       "15 as the mean)"},
            {"order", "row (t, b): local channel g at pos = 10751 - g (descending frequency), "
                      "byte pos / 2, low nibble for even pos"},
            {"subband_range", shard_id == 0 ? json::array({2, 4}) : json::array({0, 2})}};
    return d;
}

class cudaChartsBeamformerCommand : public cudaCommand {
public:
    cudaChartsBeamformerCommand(Config& cfg, const std::string& name, bufferContainer& buffers,
                                cudaDeviceInterface& device, int inst,
                                const std::shared_ptr<cudaCommandState>& shared) :
        cudaCommand(cfg, name, buffers, device, inst, shared, "charts_beamformer"),
        state(std::static_pointer_cast<chartsBeamformerState>(shared)),
        voltage_name(cfg.get_default<std::string>(name, "gpu_mem_voltage", "voltage")),
        intensity_name(cfg.get_default<std::string>(name, "gpu_mem_intensity", "intensity")) {
        require(bool(state), "missing chartsBeamformerState");
        if (inst == 0 && state->quantize_int8)
            INFO("CHARTS shard {:d} int8 output {:s}", state->shard_id,
                 state->beam_groups_summary);
        if (inst == 0 && !state->weights_summary.empty())
            INFO("CHARTS weights loaded from .npy: {:s}", state->weights_summary);
        if (inst == 0)
            INFO("CHARTS shard {:d} {:s}", state->shard_id, state->device_weights_summary);
        if (inst == 0)
            INFO("CHARTS shard {:d} beamformer kernel {:s}: {:s}", state->shard_id,
                 state->beamformer_kernel, state->beamformer_resources_summary);
        if (inst == 0 && !state->upchan_gain_unity)
            INFO("CHARTS fine upchan_gain source={:s} reference='{:s}' G[0]={:g} G[15]={:g} "
                 "sha256={:s}",
                 state->upchan_gain_source, state->upchan_gain_reference, state->upchan_gain[0],
                 state->upchan_gain[15], state->upchan_gain_sha256);
        if (inst == 0 && state->int4_enabled)
            INFO("CHARTS shard {:d} {:s}", state->shard_id, state->int4_summary);
        if (inst == 0 && state->legacy_bin_weights)
            WARN("CHARTS weights loaded from a raw .bin: no descriptor, version or SHA-256 "
                 "check; prefer the .npy produced by build_beamformer_weights.py");
        require(voltage_name != intensity_name,
                "gpu_mem_voltage and gpu_mem_intensity must be distinct");

        missing_name = cfg.get_default<std::string>(name, "gpu_mem_missing", "");
        exposure_name = cfg.get_default<std::string>(name, "gpu_mem_exposure", "");
        if (!state->packet_loss_enabled) {
            require(exposure_name.empty()
                        && cfg.get_default<std::string>(name, "in_buf_missing", "").empty()
                        && cfg.get_default<std::string>(name, "out_buf_exposure", "").empty(),
                    "mask/exposure options require gpu_mem_missing; no all-valid fallback");
        }

        const std::string in_buf_name = cfg.get_default<std::string>(name, "in_buf", "");
        if (!in_buf_name.empty()) {
            voltage_buf = buffers.get_buffer(in_buf_name);
            require(voltage_buf && voltage_buf->frame_size == state->raw_voltage_bytes,
                    "input host buffer frame_size mismatch");
        }
        const std::string out_buf_name = cfg.get_default<std::string>(name, "out_buf", "");
        require(state->intensity_output || out_buf_name.empty(),
                "output_format: none writes no intensity product; remove out_buf");
        if (!out_buf_name.empty()) {
            output_buf = buffers.get_buffer(out_buf_name);
            require(output_buf && output_buf->frame_size == state->output_bytes,
                    fmt::format("output host buffer frame_size mismatch: expected {:d} bytes "
                                "({:d} written beams)",
                                state->output_bytes, state->written_dims.n_beams));
        }

        if (state->packet_loss_enabled) {
            require(voltage_buf, "packet loss requires in_buf for frame association");
            mask_shard_id = cfg.get<std::size_t>(name, "mask_shard_id");
            require(mask_shard_id == state->shard_id, "mask_shard_id must match shard_id");
            missing_buf = buffers.get_buffer(cfg.get<std::string>(name, "in_buf_missing"));
            auto* exposure_buf = buffers.get_buffer(cfg.get<std::string>(name, "out_buf_exposure"));
            require(missing_buf != voltage_buf && missing_buf->frame_size == state->raw_n_time,
                    "mask buffer must be distinct and contain T_raw bytes");
            require(exposure_buf->frame_size == state->exposure_bytes,
                    "exposure host buffer frame_size mismatch");
            require(!exposure_name.empty() && missing_name != voltage_name
                        && missing_name != intensity_name && exposure_name != voltage_name
                        && exposure_name != intensity_name && exposure_name != missing_name,
                    "voltage/mask/intensity/exposure GPU names must be distinct");
            // Retain host frames for pre-H2D validation using normal consumer ownership.
            // cudaInputData independently consumes the SAME mask buffer; there is no fan-out.
            if (inst == 0) {
                voltage_buf->register_consumer(name);
                missing_buf->register_consumer(name);
            }
            d_missing = static_cast<const std::uint8_t*>(device.get_gpu_memory_array(
                missing_name, inst, _gpu_buffer_depth, state->raw_n_time));
            d_exposure = device.get_gpu_memory_array(exposure_name, inst, _gpu_buffer_depth,
                                                     state->exposure_bytes);
            register_gpu_buffer_user({missing_name, true, true, false});
            register_gpu_buffer_user({exposure_name, true, false, true});
        }

        d_voltage = static_cast<const std::uint8_t*>(device.get_gpu_memory_array(
            voltage_name, inst, _gpu_buffer_depth, state->raw_voltage_bytes));
        register_gpu_buffer_user({voltage_name, true, true, false});
        if (state->intensity_output) {
            d_output = device.get_gpu_memory_array(intensity_name, inst, _gpu_buffer_depth,
                                                   state->output_bytes);
            register_gpu_buffer_user({intensity_name, true, false, true});
        }

        // int4 outputs. s-engine rows: a per-slot GPU array copied by an ordinary
        // cudaOutputData into out_buf_sengine (one host frame per raw frame).
        if (state->sengine_enabled) {
            sengine_name = cfg.get<std::string>(name, "gpu_mem_sengine");
            require(sengine_name != voltage_name && sengine_name != intensity_name
                        && sengine_name != missing_name && sengine_name != exposure_name
                        && sengine_name != state->pirate_ring_name
                        && sengine_name != cfg.get_default<std::string>(
                               name, "gpu_mem_quant_params", ""),
                    "gpu_mem_sengine must be distinct from the other GPU names");
            claim_exclusive_gpu_name(device.get_gpu_id(), sengine_name, name);
            const std::string sengine_buf_name =
                cfg.get_default<std::string>(name, "out_buf_sengine", "");
            require(!sengine_buf_name.empty(), "gpu_mem_sengine requires out_buf_sengine");
            auto* sengine_buf = buffers.get_buffer(sengine_buf_name);
            require(sengine_buf && sengine_buf->frame_size == state->sengine_bytes,
                    fmt::format("s-engine host buffer frame_size mismatch: expected {:d} bytes",
                                state->sengine_bytes));
            d_sengine = static_cast<std::uint8_t*>(device.get_gpu_memory_array(
                sengine_name, inst, _gpu_buffer_depth, state->sengine_bytes));
            register_gpu_buffer_user({sengine_name, true, false, true});
        }
        if (state->pirate_ring_slots > 0) {
            require(state->pirate_ring_name != voltage_name
                        && state->pirate_ring_name != intensity_name
                        && state->pirate_ring_name != missing_name
                        && state->pirate_ring_name != exposure_name
                        && state->pirate_ring_name
                               != cfg.get_default<std::string>(name, "gpu_mem_quant_params", ""),
                    "gpu_mem_pirate_ring must be distinct from the other GPU names");
            // Conservative guard (performance only): correctness across seq jumps comes from the
            // WP11 slot release events, see WP11_MINICHUNK_COPY_PLAN.md §2.6.
            const std::size_t reuse_frames =
                (int4_minichunk_samples * (state->pirate_ring_slots - 1) + 1)
                / state->output_dims.n_time;
            require(state->pirate_ring_slots >= 2
                        && static_cast<std::size_t>(_gpu_buffer_depth) <= reuse_frames,
                    fmt::format("pirate_ring_minichunks = {:d} is too small for buffer_depth "
                                "{:d}: a slot is reused {:d} frames after its minichunk "
                                "completes",
                                state->pirate_ring_slots, _gpu_buffer_depth, reuse_frames));
        }

        // int8 offset/scale per 1x16x16 chunk, exported per frame like exposure: a per-slot
        // GPU array copied by an ordinary cudaOutputData into out_buf_quant_params. GPU memory
        // names are shared per gpu_id, so each shard needs its own gpu_mem_quant_params.
        quant_params_name = cfg.get_default<std::string>(name, "gpu_mem_quant_params", "");
        const std::string quant_buf_name =
            cfg.get_default<std::string>(name, "out_buf_quant_params", "");
        if (!state->quantize_int8) {
            require(quant_params_name.empty() && quant_buf_name.empty(),
                    "gpu_mem_quant_params/out_buf_quant_params require output_format: int8");
        } else if (quant_params_name.empty()) {
            require(quant_buf_name.empty(), "out_buf_quant_params requires gpu_mem_quant_params");
            if (inst == 0)
                WARN("CHARTS int8 output without exported offset/scale "
                     "(gpu_mem_quant_params unset): codes cannot be reconstructed as intensity");
        } else {
            require(quant_params_name != voltage_name && quant_params_name != intensity_name
                        && quant_params_name != missing_name
                        && quant_params_name != exposure_name,
                    "gpu_mem_quant_params must be distinct from the other GPU names");
            require(!quant_buf_name.empty(), "gpu_mem_quant_params requires out_buf_quant_params");
            auto* quant_buf = buffers.get_buffer(quant_buf_name);
            require(quant_buf && quant_buf->frame_size == state->quant_param_bytes,
                    fmt::format("quant params host buffer frame_size mismatch: expected {:d} "
                                "bytes ({:d} beam groups)",
                                state->quant_param_bytes, state->beam_groups.count));
            d_quant_params = static_cast<Int8QuantizationParameters*>(
                device.get_gpu_memory_array(quant_params_name, inst, _gpu_buffer_depth,
                                            state->quant_param_bytes));
            register_gpu_buffer_user({quant_params_name, true, false, true});
        }

        // Test-only fine voltage output: a D2D copy of the
        // fp16 fine voltages [T_raw/32][10752][64] (half2) into a per-slot GPU array, copied out
        // by an ordinary cudaOutputData. The beamformer still reads the state buffer, so the
        // computed product does not depend on this option. Never set in production.
        fine_name = cfg.get_default<std::string>(name, "gpu_mem_fine", "");
        const std::string fine_buf_name = cfg.get_default<std::string>(name, "out_buf_fine", "");
        require(fine_name.empty() == fine_buf_name.empty(),
                "gpu_mem_fine and out_buf_fine must be set together (test-only fine output)");
        if (!fine_name.empty()) {
            require(fine_name != voltage_name && fine_name != intensity_name
                        && fine_name != missing_name && fine_name != exposure_name
                        && fine_name != quant_params_name && fine_name != sengine_name
                        && fine_name != state->pirate_ring_name,
                    "gpu_mem_fine must be distinct from the other GPU names");
            claim_exclusive_gpu_name(device.get_gpu_id(), fine_name, name);
            fine_bytes = state->beamform_dims.n_time * state->beamform_dims.n_freq
                         * state->beamform_dims.n_ant * sizeof(__half2);
            auto* fine_buf = buffers.get_buffer(fine_buf_name);
            require(fine_buf && fine_buf->frame_size == fine_bytes,
                    fmt::format("out_buf_fine frame_size mismatch: expected {:d} bytes "
                                "(fp16 complex [T_raw/32][10752][{:d}])",
                                fine_bytes, state->beamform_dims.n_ant));
            d_fine = device.get_gpu_memory_array(fine_name, inst, _gpu_buffer_depth, fine_bytes);
            register_gpu_buffer_user({fine_name, true, false, true});
            if (inst == 0)
                INFO("CHARTS shard {:d} test-only fine voltage output {:s}: {:d} bytes per slot",
                     state->shard_id, fine_name, fine_bytes);
        }

        const std::string descriptor_file =
            cfg.get_default<std::string>(name, "product_descriptor_file", "");
        if (inst == 0 && !descriptor_file.empty()) {
            ProductDescription product;
            product.int8 = state->quantize_int8;
            product.intensity_written = state->intensity_output;
            product.int4 = state->int4_descriptor();
            product.shard_id = state->shard_id;
            product.raw_n_time = state->raw_n_time;
            product.integration_spectra = state->integration_spectra;
            product.n_time = state->output_dims.n_time;
            product.n_freq = state->output_dims.n_freq;
            product.n_beams = state->written_dims.n_beams;
            product.n_computed_beams = state->output_dims.n_beams;
            product.beam_groups = state->beam_groups.groups();
            product.written_beams = state->beam_groups.written_beam_indices();
            product.n_elements = state->beamform_dims.n_ant;
            product.freq_zero_hz = state->freq_zero_hz;
            product.freq_step_hz = state->freq_step_hz;
            product.frequencies_hz =
                shard_frequencies_hz(state->shard_id, state->freq_zero_hz, state->freq_step_hz);
            product.upchan_gain = state->upchan_gain;
            product.upchan_gain_unity = state->upchan_gain_unity;
            product.upchan_gain_source = state->upchan_gain_source;
            product.upchan_gain_reference = state->upchan_gain_reference;
            product.upchan_gain_normalization = state->upchan_gain_normalization;
            product.upchan_gain_sha256 = state->upchan_gain_sha256;
            product.weights = state->weights_identity;
            product.beamformer_kernel = state->beamformer_kernel;
            product.intensity_buffer = out_buf_name;
            if (state->sengine_enabled)
                product.int4["sengine"]["buffer"] =
                    cfg.get<std::string>(name, "out_buf_sengine");
            product.exposure_buffer = state->packet_loss_enabled
                                          ? cfg.get<std::string>(name, "out_buf_exposure")
                                          : "";
            product.exposure_bytes = state->exposure_bytes;
            product.quant_params_buffer = quant_params_name.empty() ? "" : quant_buf_name;
            product.quant_param_count = quantization_parameter_count(state->written_dims);
            write_product_descriptor(descriptor_file, product);
            INFO("CHARTS product descriptor written to {:s}", descriptor_file);
        }
        set_command_type(gpuCommandType::KERNEL);
        require(cuda_stream_id >= 2, "CHARTS compute requires stream >= 2 for cudaSyncOutput");
    }

    int wait_on_precondition() override {
        if (!state->packet_loss_enabled)
            return 0;
        const int raw_slot = gpu_frame_id % voltage_buf->num_frames;
        const int mask_slot = gpu_frame_id % missing_buf->num_frames;
        if (!voltage_buf->wait_for_full_frame(unique_name, raw_slot))
            return -1;
        const auto* flags = missing_buf->wait_for_full_frame(unique_name, mask_slot);
        if (!flags)
            return -1;
        const auto raw_meta = std::dynamic_pointer_cast<chartsMetadata>(
            voltage_buf->get_metadata(raw_slot));
        const auto mask_meta = std::dynamic_pointer_cast<chartsMetadata>(
            missing_buf->get_metadata(mask_slot));
        try {
            associated_seq = validate_charts_mask_pair(
                raw_meta.get(), mask_meta.get(), flags, missing_buf->frame_size,
                state->raw_n_time, state->shard_id, mask_shard_id);
        } catch (const std::invalid_argument& error) {
            FATAL_ERROR("CHARTS packet-loss input rejected: {:s}", error.what());
            return -1;
        }
        return 0;
    }

    void finalize_frame() override {
        cudaCommand::finalize_frame();
        if (state->packet_loss_enabled) {
            voltage_buf->mark_frame_empty(unique_name, gpu_frame_id % voltage_buf->num_frames);
            missing_buf->mark_frame_empty(unique_name, gpu_frame_id % missing_buf->num_frames);
        }
    }

    cudaEvent_t execute(cudaPipelineState&, const std::vector<cudaEvent_t>& pre_events) override {
        pre_execute();
        record_start_event();

        cudaStream_t stream = device.getStream(cuda_stream_id);
        for (auto event : pre_events) {
            if (event) {
                CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, event, 0));
            }
        }
        // Serialize persistent history and scratch across rotating slots, even if
        // a supported configuration selects a different compute stream.
        if (state->workspace_submitted)
            CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, state->workspace_ready, 0));

        // Check for sequence discontinuity on this shard if chartsMetadata is attached
        auto meta = std::dynamic_pointer_cast<chartsMetadata>(
            device.get_gpu_memory_array_metadata(voltage_name, gpu_frame_id));
        if (state->packet_loss_enabled) {
            const auto mask_meta = std::dynamic_pointer_cast<chartsMetadata>(
                device.get_gpu_memory_array_metadata(missing_name, gpu_frame_id));
            if (!meta || !mask_meta || !meta->has_fpga_seq_num() || !mask_meta->has_fpga_seq_num()
                || meta->get_fpga_seq_num() != associated_seq
                || mask_meta->get_fpga_seq_num() != associated_seq)
                FATAL_ERROR("CHARTS H2D voltage/mask metadata does not match validated host frame");
        }
        if (state->int4_enabled && !(meta && meta->has_fpga_seq_num()))
            FATAL_ERROR("CHARTS int4 outputs require chartsMetadata with FPGA_SEQ_NUM");
        if (meta && meta->has_fpga_seq_num()) {
            const std::int64_t seq = meta->get_fpga_seq_num();
            if (state->int4_enabled) {
                if (seq < 0 || seq % int4_seq_per_sample != 0)
                    FATAL_ERROR("CHARTS int4 outputs need FPGA_SEQ_NUM >= 0 and a multiple of "
                                "320, got {:d}",
                                seq);
                if (state->expected_next_seq && seq < *state->expected_next_seq)
                    FATAL_ERROR("CHARTS int4 outputs need increasing FPGA_SEQ_NUM: got {:d}, "
                                "expected >= {:d}",
                                seq, *state->expected_next_seq);
                // Long gaps restart every series (warm-up again); short ones keep them.
                if (state->expected_next_seq
                    && static_cast<std::size_t>(seq - *state->expected_next_seq)
                               / state->raw_n_time
                           >= state->int4_reset_gap_frames) {
                    const std::size_t n = state->int4_series;
                    CHECK_CUDA_ERROR(cudaMemsetAsync(state->device_int4_stats.center, 0,
                                                     n * sizeof(float), stream));
                    CHECK_CUDA_ERROR(cudaMemsetAsync(state->device_int4_stats.spread, 0,
                                                     n * sizeof(float), stream));
                    CHECK_CUDA_ERROR(cudaMemsetAsync(state->device_int4_stats.counters, 0,
                                                     n * sizeof(std::uint32_t), stream));
                }
            }
            if (state->expected_next_seq && seq != *state->expected_next_seq) {
                const std::size_t history_bytes =
                    local_frequency_channels * state->beamform_dims.n_ant * pfb_history_samples;
                CHECK_CUDA_ERROR(
                    cudaMemsetAsync(state->device_history_samples, 0, history_bytes, stream));
                if (state->packet_loss_enabled)
                    CHECK_CUDA_ERROR(cudaMemsetAsync(state->device_history_validity, 0,
                                                     pfb_history_samples, stream));
                state->history_initialized = false;
            }
            state->expected_next_seq = seq + static_cast<std::int64_t>(state->raw_n_time);
        }

        if (state->packet_loss_enabled) {
            // n_coarse=1 explicitly inverts missing flags into compact [T_raw] validity.
            launch_expand_missing_to_validity(stream, d_missing, state->device_raw_validity,
                                               state->raw_n_time, 1);
            launch_pfb_validity(stream, state->device_raw_validity, state->device_history_validity,
                                state->history_initialized, state->device_fine_validity,
                                state->raw_n_time);
            launch_integrated_exposure(stream, state->device_fine_validity,
                                       static_cast<std::uint8_t*>(d_exposure),
                                       state->beamform_dims.n_time, state->integration_spectra);
            CHECK_CUDA_ERROR(cudaMemcpyAsync(
                state->device_history_validity,
                state->device_raw_validity + state->raw_n_time - pfb_history_samples,
                pfb_history_samples, cudaMemcpyDeviceToDevice, stream));
        }

        launch_fused_upchannelizer(stream, d_voltage, state->device_history_samples,
                                   state->history_initialized, state->device_fine_fp16,
                                   state->raw_n_time, local_frequency_channels,
                                   state->beamform_dims.n_ant, state->device_upchan_gain);
        if (d_fine)
            CHECK_CUDA_ERROR(cudaMemcpyAsync(d_fine, state->device_fine_fp16, fine_bytes,
                                             cudaMemcpyDeviceToDevice, stream));
        launch_pfb_history_update(stream, d_voltage, state->device_history_samples,
                                  state->raw_n_time, local_frequency_channels,
                                  state->beamform_dims.n_ant);
        state->history_initialized = true;

        float* fp32_target = (state->quantize_int8 || !state->intensity_output)
                                 ? state->device_fp32_scratch
                                 : static_cast<float*>(d_output);
        if (state->beamformer_kernel == "tensor_core") {
            launch_tensor_core_fp16_integrated_beamformer(
                stream, state->device_fine_fp16, state->device_weights_fp16,
                state->device_weight_scale, fp32_target, state->beamform_dims,
                state->integration_spectra);
        } else {
            launch_tiled_fp16_integrated_beamformer(stream, state->device_fine_fp16,
                                                    state->device_weights_fp16,
                                                    state->device_weight_scale,
                                                    fp32_target, state->beamform_dims,
                                                    state->integration_spectra);
        }

        if (state->quantize_int8) {
            launch_quantize_integrated_intensity(
                stream, fp32_target, static_cast<std::int8_t*>(d_output),
                d_quant_params ? d_quant_params : state->device_quant_params,
                state->output_dims, state->beam_groups);
        }

        if (state->int4_enabled) {
            const std::int64_t seq = meta->get_fpga_seq_num();
            const std::size_t n_time = state->output_dims.n_time;
            PirateRingView ring;
            if (state->pirate_ring_slots > 0) {
                // Open (fill with -8) the slot of every minichunk this frame touches first.
                const std::size_t n_beams = state->output_dims.n_beams;
                const std::size_t slot = pirate_slot_bytes(n_beams, fine_frequency_channels);
                const std::int64_t first = seq / int4_seq_per_sample;
                const std::int64_t m_first = first / int4_minichunk_samples;
                const std::int64_t m_last =
                    (first + static_cast<std::int64_t>(n_time) - 1) / int4_minichunk_samples;
                for (std::int64_t m = state->pirate_open_minichunk
                                          ? std::max(m_first, *state->pirate_open_minichunk + 1)
                                          : m_first;
                     m <= m_last; ++m) {
                    // WP11: never refill a slot before the copy of its previous minichunk.
                    const std::size_t s = static_cast<std::size_t>(m) % state->pirate_ring_slots;
                    CHECK_CUDA_ERROR(
                        cudaStreamWaitEvent(stream, state->pirate_link->slot_released[s], 0));
                    std::uint8_t* part_b = state->device_pirate_ring + s * slot
                                           + pirate_part_a_bytes(n_beams, fine_frequency_channels);
                    CHECK_CUDA_ERROR(cudaMemsetAsync(
                        part_b, 0x88, pirate_part_b_bytes(n_beams, fine_frequency_channels),
                        stream));
                    state->pirate_open_minichunk = m;
                }
                ring = {state->device_pirate_ring, state->pirate_ring_slots, first};
            }
            launch_int4_quantizer(stream, fp32_target, static_cast<const std::uint8_t*>(d_exposure),
                                  state->device_int4_flags, state->device_int4_stats,
                                  state->int4_config, n_time, fine_frequency_channels,
                                  state->output_dims.n_beams, d_sengine, ring);
            if (state->pirate_ring_slots > 0) {
                CHECK_CUDA_ERROR(cudaEventRecord(state->pirate_link->ring_written, stream));
                state->pirate_link->beamformer_last_seq = seq;
                state->pirate_link->beamformer_open_minichunk = state->pirate_open_minichunk;
            }
        }

        if (meta) {
            if (state->intensity_output)
                device.claim_gpu_memory_array_metadata(intensity_name, gpu_frame_id, meta);
            if (d_sengine)
                device.claim_gpu_memory_array_metadata(sengine_name, gpu_frame_id, meta);
            if (state->packet_loss_enabled)
                device.claim_gpu_memory_array_metadata(exposure_name, gpu_frame_id, meta);
            if (d_quant_params)
                device.claim_gpu_memory_array_metadata(quant_params_name, gpu_frame_id, meta);
            if (d_fine)
                device.claim_gpu_memory_array_metadata(fine_name, gpu_frame_id, meta);
        }
        CHECK_CUDA_ERROR(cudaEventRecord(state->workspace_ready, stream));
        state->workspace_submitted = true;
        return record_end_event();
    }

private:
    std::shared_ptr<chartsBeamformerState> state;
    std::string voltage_name;
    std::string intensity_name;
    std::string missing_name;
    std::string exposure_name;
    std::string quant_params_name;
    std::string sengine_name;
    std::string fine_name;
    std::size_t fine_bytes = 0;
    void* d_fine = nullptr;
    std::size_t mask_shard_id = 0;
    std::int64_t associated_seq = -1;
    Buffer* voltage_buf = nullptr;
    Buffer* missing_buf = nullptr;
    Buffer* output_buf = nullptr;
    const std::uint8_t* d_voltage = nullptr;
    void* d_output = nullptr;
    const std::uint8_t* d_missing = nullptr;
    void* d_exposure = nullptr;
    Int8QuantizationParameters* d_quant_params = nullptr;
    std::uint8_t* d_sengine = nullptr;
};

REGISTER_CUDA_COMMAND_WITH_STATE(cudaChartsBeamformerCommand, chartsBeamformerState);
