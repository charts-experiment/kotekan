// cudaChartsReferenceUpchannelizer: GPU reference of the CHARTS upchannelizer, for test
// configurations only. It reads the same raw voltage GPU
// array as cudaChartsBeamformerCommand and writes the float64-evaluated fine voltages as two
// float32 planes (Re, Im) [T_raw/32][10752][64], each copied out by an ordinary cudaOutputData.
// It never runs in a production configuration and has no effect on the production commands.
//
// Config keys:
//   gpu_mem_voltage              raw voltage GPU array (the one cudaInputData fills)
//   gpu_mem_fine_reference_real  output GPU array, Re plane
//   gpu_mem_fine_reference_imag  output GPU array, Im plane
//   in_buf                       optional host voltage buffer, frame size check only
//   out_buf_real, out_buf_imag   optional host output buffers, frame size check only
//   samples_per_data_set         T_raw, multiple of 32 and >= 96
//   num_elements                 64
//   upchan_gain                  32 values G[u] (the production key), default unity
// Two planes because rawFileWrite writes a frame with one write(), which Linux limits to
// 0x7ffff000 bytes; one complex float32 frame is 2.64 GB at T_raw = 15360.

#include "chartsMetadata.hpp"
#include "cudaChartsReferenceUpchannelizer.hpp"
#include "cudaCommand.hpp"
#include "cudaUtils.hpp"
#include "kotekanLogging.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using namespace charts_reference;

namespace {
void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::invalid_argument("cudaChartsReferenceUpchannelizer: " + message);
}
} // namespace

class chartsReferenceUpchannelizerState : public cudaCommandState {
public:
    std::size_t raw_n_time = 0;
    std::size_t n_element = 0;
    std::size_t raw_bytes = 0;
    std::size_t plane_bytes = 0;
    std::size_t history_bytes = 0;
    ReferenceGain gain{};
    std::vector<float> gain_values;
    double2* table = nullptr;
    std::uint8_t* history = nullptr;
    bool history_valid = false;
    std::optional<std::int64_t> expected_next_seq;
    cudaEvent_t state_ready = nullptr;
    bool state_submitted = false;
    bool warned_no_seq = false;

    chartsReferenceUpchannelizerState(Config& cfg, const std::string& name,
                                      bufferContainer& buffers, cudaDeviceInterface& device) :
        cudaCommandState(cfg, name, buffers, device) {
        raw_n_time = cfg.get<std::size_t>(name, "samples_per_data_set");
        n_element = cfg.get_default<std::size_t>(name, "num_elements", 64);
        require(raw_n_time % ref_upchan_factor == 0 && raw_n_time >= ref_history_samples,
                "samples_per_data_set must be a multiple of 32 and >= 96");
        require(n_element == 64, "num_elements must be 64");

        gain_values = cfg.get_default<std::vector<float>>(
            name, "upchan_gain", std::vector<float>(ref_upchan_factor, 1.0F));
        require(gain_values.size() == ref_upchan_factor, "upchan_gain must have 32 values");
        for (std::size_t u = 0; u < ref_upchan_factor; ++u) {
            require(std::isfinite(gain_values[u]) && gain_values[u] > 0.0F,
                    "upchan_gain values must be finite and > 0");
            gain.g[u] = gain_values[u];
        }

        const std::size_t row = ref_coarse_channels * n_element;
        raw_bytes = raw_n_time * row;
        plane_bytes = (raw_n_time / ref_upchan_factor) * ref_coarse_channels * ref_upchan_factor
                      * n_element * sizeof(float);
        history_bytes = ref_history_samples * row;

        table = static_cast<double2*>(device.get_gpu_memory(
            name + "/analysis_table", ref_prototype_taps * ref_upchan_factor * sizeof(double2)));
        history = static_cast<std::uint8_t*>(device.get_gpu_memory(name + "/history",
                                                                   history_bytes));
        CHECK_CUDA_ERROR(cudaMemset(history, 0, history_bytes));
        launch_reference_analysis_table(nullptr, table);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&state_ready, cudaEventDisableTiming));
    }
    ~chartsReferenceUpchannelizerState() {
        if (state_ready)
            cudaEventDestroy(state_ready);
    }
};

class cudaChartsReferenceUpchannelizer : public cudaCommand {
public:
    cudaChartsReferenceUpchannelizer(Config& cfg, const std::string& name,
                                     bufferContainer& buffers, cudaDeviceInterface& device,
                                     int inst, const std::shared_ptr<cudaCommandState>& shared) :
        cudaCommand(cfg, name, buffers, device, inst, shared, "charts_reference_upchannelizer"),
        state(std::static_pointer_cast<chartsReferenceUpchannelizerState>(shared)),
        voltage_name(cfg.get<std::string>(name, "gpu_mem_voltage")),
        real_name(cfg.get<std::string>(name, "gpu_mem_fine_reference_real")),
        imag_name(cfg.get<std::string>(name, "gpu_mem_fine_reference_imag")) {
        require(bool(state), "missing state");
        require(voltage_name != real_name && voltage_name != imag_name && real_name != imag_name,
                "gpu_mem_voltage, gpu_mem_fine_reference_real and _imag must be distinct");

        const std::string in_buf_name = cfg.get_default<std::string>(name, "in_buf", "");
        if (!in_buf_name.empty()) {
            Buffer* buf = buffers.get_buffer(in_buf_name);
            require(buf && buf->frame_size == state->raw_bytes,
                    "in_buf frame_size must be T_raw * 336 * 64 bytes");
        }
        for (const char* key : {"out_buf_real", "out_buf_imag"}) {
            const std::string buf_name = cfg.get_default<std::string>(name, key, "");
            if (buf_name.empty())
                continue;
            Buffer* buf = buffers.get_buffer(buf_name);
            require(buf && buf->frame_size == state->plane_bytes,
                    fmt::format("{:s} frame_size must be {:d} bytes (float32 [T_raw/32][10752]"
                                "[64])",
                                key, state->plane_bytes));
        }

        d_voltage = static_cast<const std::uint8_t*>(
            device.get_gpu_memory_array(voltage_name, inst, _gpu_buffer_depth, state->raw_bytes));
        d_real = static_cast<float*>(
            device.get_gpu_memory_array(real_name, inst, _gpu_buffer_depth, state->plane_bytes));
        d_imag = static_cast<float*>(
            device.get_gpu_memory_array(imag_name, inst, _gpu_buffer_depth, state->plane_bytes));
        register_gpu_buffer_user({voltage_name, true, true, false});
        register_gpu_buffer_user({real_name, true, false, true});
        register_gpu_buffer_user({imag_name, true, false, true});

        if (inst == 0)
            WARN("cudaChartsReferenceUpchannelizer is a float64 test reference (validation "
                 "only, never production): T_raw={:d}, G[0]={:g}, G[15]={:g}, 2 x {:d} bytes "
                 "per slot",
                 state->raw_n_time, state->gain_values[0], state->gain_values[15],
                 state->plane_bytes);
        set_command_type(gpuCommandType::KERNEL);
    }

    cudaEvent_t execute(cudaPipelineState&, const std::vector<cudaEvent_t>& pre_events) override {
        pre_execute();
        record_start_event();
        cudaStream_t stream = device.getStream(cuda_stream_id);
        for (auto event : pre_events)
            if (event)
                CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, event, 0));
        // Consecutive frames share the history across rotating slots.
        if (state->state_submitted)
            CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, state->state_ready, 0));

        auto meta = std::dynamic_pointer_cast<chartsMetadata>(
            device.get_gpu_memory_array_metadata(voltage_name, gpu_frame_id));
        if (meta && meta->has_fpga_seq_num()) {
            const std::int64_t seq = meta->get_fpga_seq_num();
            if (state->expected_next_seq && seq != *state->expected_next_seq)
                state->history_valid = false;
            state->expected_next_seq = seq + static_cast<std::int64_t>(state->raw_n_time);
        } else if (!state->warned_no_seq) {
            // Same rule as cudaChartsBeamformerCommand: without a sequence number the history
            // keeps being carried (only a seen discontinuity resets it).
            WARN("cudaChartsReferenceUpchannelizer: frame without FPGA_SEQ_NUM; history is "
                 "carried without a continuity check, as in the production command");
            state->warned_no_seq = true;
        }

        launch_reference_upchannelizer(stream, d_voltage, state->history, state->history_valid,
                                       state->table, state->gain, d_real, d_imag,
                                       state->raw_n_time, ref_coarse_channels, state->n_element);
        // Last 96 raw rows (time is the slowest axis) become the next frame's history.
        CHECK_CUDA_ERROR(cudaMemcpyAsync(
            state->history,
            d_voltage + (state->raw_n_time - ref_history_samples) * ref_coarse_channels
                            * state->n_element,
            state->history_bytes, cudaMemcpyDeviceToDevice, stream));
        state->history_valid = true;

        if (meta) {
            device.claim_gpu_memory_array_metadata(real_name, gpu_frame_id, meta);
            device.claim_gpu_memory_array_metadata(imag_name, gpu_frame_id, meta);
        }
        CHECK_CUDA_ERROR(cudaEventRecord(state->state_ready, stream));
        state->state_submitted = true;
        return record_end_event();
    }

private:
    std::shared_ptr<chartsReferenceUpchannelizerState> state;
    std::string voltage_name;
    std::string real_name;
    std::string imag_name;
    const std::uint8_t* d_voltage = nullptr;
    float* d_real = nullptr;
    float* d_imag = nullptr;
};

REGISTER_CUDA_COMMAND_WITH_STATE(cudaChartsReferenceUpchannelizer,
                                 chartsReferenceUpchannelizerState);
