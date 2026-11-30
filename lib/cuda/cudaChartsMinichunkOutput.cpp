// WP11 (WP11_MINICHUNK_COPY_PLAN.md): copies the closed pirate minichunks of one shard from
// the beamformer's GPU ring to a pirateNetworkSend host buffer.
//
// Placed in the cudaProcess command list BEFORE cudaChartsBeamformerCommand. In GPU frame n it
// copies every opened, not yet handled minichunk m < M_first(n) (completed by frame n - 1, or
// passed by a seq jump) and records the slot's release event, which the beamformer waits for
// before it refills that slot in the same frame. Minichunks that open before the start rule
// allows it are discarded; minichunks never opened are never sent. One host frame per
// emitted minichunk, claimed in order; the frame is marked full in finalize_frame after the
// copy has completed.

#include "buffer.hpp"
#include "chartsMetadata.hpp"
#include "chartsPirateMinichunks.hpp"
#include "cudaChartsBeamformer.hpp"
#include "cudaChartsUpchannelizer.hpp"
#include "cudaCommand.hpp"
#include "cudaUtils.hpp"
#include "kotekanLogging.hpp"
#include "metadata.hpp"

#include "fmt.hpp"
#include "json.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using namespace beamformer;

namespace {
const char* const copy_command_name = "cudaChartsMinichunkOutput";
const char* const beamformer_command_name = "cudaChartsBeamformerCommand";

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::invalid_argument(message);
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

struct RingWriter {
    std::string path; // config path of the beamformer entry, "<process>/commands/<j>"
    std::size_t index = 0;
};

// Finds the cudaChartsBeamformerCommand entry of this cudaProcess that writes `ring`, from the
// command unique name "<process>/commands/<i>" (gpuProcess::init) and the process's command
// list. Keys of the other entries are looked up as those commands see them.
RingWriter locate_ring_writer(Config& cfg, const std::string& self_name, const std::string& ring,
                              int gpu_id) {
    const std::string marker = "/commands/";
    const auto pos = self_name.rfind(marker);
    require(pos != std::string::npos,
            fmt::format("{:s}: cannot parse the command path {:s} (expected "
                        "<process>/commands/<index>)",
                        copy_command_name, self_name));
    const std::string process = self_name.substr(0, pos);
    std::size_t self_index = 0;
    try {
        self_index = std::stoul(self_name.substr(pos + marker.size()));
    } catch (const std::exception&) {
        require(false, fmt::format("{:s}: cannot parse the command index of {:s}",
                                   copy_command_name, self_name));
    }
    const auto commands = cfg.get<std::vector<nlohmann::json>>(process, "commands");
    std::vector<RingWriter> writers;
    std::size_t copiers = 0;
    for (std::size_t j = 0; j < commands.size(); ++j) {
        const auto& entry = commands[j];
        if (!entry.is_object() || !entry.contains("name") || !entry["name"].is_string())
            continue;
        const std::string cmd = entry["name"].get<std::string>();
        const std::string path = fmt::format("{:s}/commands/{:d}", process, j);
        if (cmd == beamformer_command_name) {
            if (cfg.get_default<std::int64_t>(path, "pirate_ring_minichunks", 0) > 0
                && cfg.get_default<std::string>(path, "gpu_mem_pirate_ring", "") == ring)
                writers.push_back({path, j});
        } else if (cmd == copy_command_name) {
            if (cfg.get_default<std::string>(path, "gpu_mem_pirate_ring", "") == ring)
                ++copiers;
        }
    }
    require(!writers.empty(),
            fmt::format("no cudaChartsBeamformerCommand with pirate_ring_minichunks > 0 and "
                        "gpu_mem_pirate_ring {:s} in {:s}",
                        ring, process));
    require(writers.size() == 1,
            fmt::format("more than one cudaChartsBeamformerCommand writes pirate ring {:s} in "
                        "{:s}",
                        ring, process));
    require(writers.front().index > self_index,
            "cudaChartsMinichunkOutput must come before cudaChartsBeamformerCommand in the "
            "command list");
    require(copiers <= 1, fmt::format("pirate ring {:s} on GPU {:d} already has a minichunk "
                                      "output command",
                                      ring, gpu_id));
    return writers.front();
}

// out_buf used by at most one copy command in the process.
void claim_output_buffer(const Buffer* buf, const std::string& owner) {
    static std::mutex mutex;
    static std::map<const Buffer*, std::string> owners;
    std::lock_guard<std::mutex> lock(mutex);
    const auto [it, inserted] = owners.emplace(buf, owner);
    require(inserted || it->second == owner,
            fmt::format("out_buf {:s} is already the output of {:s}", buf->buffer_name,
                        it->second));
}
} // namespace

class chartsMinichunkOutputState : public cudaCommandState {
public:
    chartsMinichunkOutputState(Config& cfg, const std::string& name, bufferContainer& buffers,
                               cudaDeviceInterface& device) :
        cudaCommandState(cfg, name, buffers, device) {
        require(!config_has(cfg, name, "required_flag"),
                "required_flag is not supported by cudaChartsMinichunkOutput");

        ring_name = cfg.get<std::string>(name, "gpu_mem_pirate_ring");
        beamformer = locate_ring_writer(cfg, name, ring_name, device.get_gpu_id());

        // The same lookup as the beamformer's.
        n_beams = cfg.get_default<std::size_t>(beamformer.path, "num_beams", beam_count);

        beam_begin = 0;
        beam_end = n_beams;
        std::optional<nlohmann::json> range;
        try {
            range = cfg.get_value(name, "copy_beam_range");
        } catch (const std::runtime_error&) {
        }
        const std::string range_message = fmt::format(
            "copy_beam_range must be [begin, end) with 0 <= begin < end <= num_beams = {:d}",
            n_beams);
        if (range) {
            require(range->is_array() && range->size() == 2 && (*range)[0].is_number_integer()
                        && (*range)[1].is_number_integer(),
                    range_message);
            const auto b0 = (*range)[0].get<std::int64_t>();
            const auto b1 = (*range)[1].get<std::int64_t>();
            require(0 <= b0 && b0 < b1 && b1 <= static_cast<std::int64_t>(n_beams),
                    range_message);
            beam_begin = static_cast<std::size_t>(b0);
            beam_end = static_cast<std::size_t>(b1);
        }

        const std::string in_name = cfg.get<std::string>(name, "in_buf");
        require(in_name == cfg.get_default<std::string>(beamformer.path, "in_buf", ""),
                "cudaChartsMinichunkOutput in_buf must be the beamformer's raw voltage buffer");
        in_buf = buffers.get_buffer(in_name);

        out_buf_name = cfg.get<std::string>(name, "out_buf");
        out_buf = buffers.get_buffer(out_buf_name);
        require(out_buf != in_buf,
                fmt::format("out_buf {:s} is already the in_buf of {:s}", out_buf->buffer_name,
                            name));
        const std::size_t nb = beam_end - beam_begin;
        frame_bytes = pirate_slot_bytes(nb, fine_frequency_channels);
        require(out_buf->frame_size == frame_bytes,
                fmt::format("pirate host buffer frame_size mismatch: expected {:d} bytes ({:d} "
                            "beams)",
                            frame_bytes, nb));
        require(out_buf->num_frames >= 2, "pirate host buffer needs at least 2 frames");
        require(metadata_is_charts(out_buf, 0),
                "pirate host buffer needs a chartsMetadata metadata_pool");
        claim_output_buffer(out_buf, name);

        // Pin the host frames not yet registered (cudaProcess registers every frame later; its
        // second registration fails harmlessly, as for cudaOutputData).
        for (int i = 0; i < out_buf->num_frames; ++i) {
            unsigned int flags = 0;
            if (cudaHostGetFlags(&flags, out_buf->frames[i]) == cudaErrorInvalidValue) {
                (void)cudaGetLastError();
                CHECK_CUDA_ERROR(cudaHostRegister(out_buf->frames[i], out_buf->frame_size,
                                                  cudaHostRegisterDefault));
                registered_frames.push_back(i);
            }
        }

        link = pirate_ring_link(device.get_gpu_id(), ring_name);
        link->attach_copier({name, out_buf_name, out_buf->num_frames, beam_begin, beam_end,
                             frame_bytes});
    }

    ~chartsMinichunkOutputState() {
        if (!registered_frames.empty()) {
            // No copy may still be in flight into memory that is about to be unregistered.
            (void)cudaDeviceSynchronize();
            for (const int i : registered_frames)
                (void)cudaHostUnregister(out_buf->frames[i]);
        }
    }

    std::string ring_name;
    RingWriter beamformer;
    Buffer* in_buf = nullptr;  // raw voltage (frame association and provenance)
    Buffer* out_buf = nullptr; // pirate minichunks
    std::string out_buf_name;  // as named in the cudaProcess
    std::size_t n_beams = 0, beam_begin = 0, beam_end = 0, frame_bytes = 0;
    std::shared_ptr<PirateRingLink> link;
    std::optional<PirateEmissionSchedule> schedule; // built at the first frame
    std::map<std::int64_t, std::shared_ptr<metadataObject>> provenance; // opened, unhandled
    std::int64_t emitted = 0, discarded = 0;

    // First frame, main thread (every constructor has run). Returns an error or "".
    std::string start_schedule() {
        if (link->beamformer.empty())
            return fmt::format("no beamformer attached to pirate ring {:s}", ring_name);
        if (link->n_beams != n_beams || link->n_freq != fine_frequency_channels)
            return fmt::format("pirate ring {:s} geometry mismatch: beamformer {:d} beams x {:d} "
                               "channels, expected {:d} x {:d}",
                               ring_name, link->n_beams, link->n_freq, n_beams,
                               fine_frequency_channels);
        if (out_buf->get_num_producers() != 1)
            return fmt::format("pirate host buffer {:s} has {:d} producers; "
                               "cudaChartsMinichunkOutput must be the only one",
                               out_buf->buffer_name, out_buf->get_num_producers());
        try {
            schedule.emplace(link->schedule);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "";
    }

    // Main thread; -1 on shutdown. Host frames are claimed in order h = 0, 1, ... into slot
    // h % N; the previous claim of that slot must have been marked full first (§2.6 S5).
    int claim_host_frame(const std::string& producer) {
        const std::int64_t h = next_claim;
        {
            std::unique_lock<std::mutex> lock(host_mutex);
            while (h - marked_full >= out_buf->num_frames) {
                if (out_buf->shutdown_signal)
                    return -1;
                host_cv.wait_for(lock, std::chrono::milliseconds(100));
            }
        }
        const int id = static_cast<int>(h % out_buf->num_frames);
        if (!out_buf->wait_for_empty_frame(producer, id))
            return -1;
        ++next_claim;
        return id;
    }

    // Results thread, after mark_frame_full of a claimed host frame.
    void host_frame_full() {
        {
            std::lock_guard<std::mutex> lock(host_mutex);
            ++marked_full;
        }
        host_cv.notify_all();
    }

private:
    std::vector<int> registered_frames; // host frames this state pinned
    std::mutex host_mutex;
    std::condition_variable host_cv;
    std::int64_t next_claim = 0;  // main thread
    std::int64_t marked_full = 0; // guarded by host_mutex
};

class cudaChartsMinichunkOutput : public cudaCommand {
public:
    cudaChartsMinichunkOutput(Config& cfg, const std::string& name, bufferContainer& buffers,
                              cudaDeviceInterface& device, int inst,
                              const std::shared_ptr<cudaCommandState>& shared) :
        cudaCommand(cfg, name, buffers, device, inst, shared, "charts_minichunk_output"),
        state(std::static_pointer_cast<chartsMinichunkOutputState>(shared)) {
        require(bool(state), "missing chartsMinichunkOutputState");
        if (inst == 0) {
            state->in_buf->register_consumer(unique_name);
            state->out_buf->register_producer(unique_name);
        }
        register_gpu_buffer_user({state->ring_name, false, true, false});
        set_command_type(gpuCommandType::COPY_OUT);
        if (inst == 0
            && cuda_stream_id == cfg.get_default<int>(state->beamformer.path, "cuda_stream", 2))
            WARN("CHARTS pirate minichunks: cuda_stream {:d} is the beamformer's; the copies "
                 "delay the compute stream",
                 cuda_stream_id);
        set_name("pirate minichunks: " + state->ring_name);
    }

    int wait_on_precondition() override {
        pending.clear();
        const int raw_id = gpu_frame_id % state->in_buf->num_frames;
        if (!state->in_buf->wait_for_full_frame(unique_name, raw_id))
            return -1;
        auto raw = std::dynamic_pointer_cast<chartsMetadata>(state->in_buf->get_metadata(raw_id));
        if (!raw || !raw->has_fpga_seq_num())
            FATAL_ERROR("CHARTS pirate minichunks need chartsMetadata with FPGA_SEQ_NUM on {:s}",
                        state->in_buf->buffer_name);
        if (!state->schedule) {
            const std::string error = state->start_schedule();
            if (!error.empty())
                FATAL_ERROR("CHARTS pirate minichunks: {:s}", error);
            INFO("CHARTS pirate minichunks of ring {:s} (written by {:s}) -> {:s}: {:d} x {:d} B "
                 "host frames, beams [{:d}, {:d}) of {:d}, stream {:d}, warm-up {:d} frames, "
                 "reset gap {:d} frames, alignment {:d} minichunks",
                 state->ring_name, state->beamformer.path, state->out_buf->buffer_name,
                 state->out_buf->num_frames, state->frame_bytes, state->beam_begin,
                 state->beam_end, state->n_beams, cuda_stream_id,
                 state->link->schedule.warmup_frames, state->link->schedule.reset_gap_frames,
                 pirate_align_minichunks);
        }
        frame_prev_seq = state->schedule->previous_seq();
        frame_prev_open = state->schedule->open_minichunk();
        const std::int64_t seq = raw->get_fpga_seq_num();
        PirateFrameDecision d;
        try {
            d = state->schedule->next_frame(seq);
        } catch (const std::invalid_argument& e) {
            FATAL_ERROR("CHARTS pirate minichunks: {:s}", e.what());
            return -1;
        }
        for (const auto& h : d.handled) { // ascending m
            std::shared_ptr<metadataObject> prov;
            const auto it = state->provenance.find(h.minichunk);
            if (it != state->provenance.end()) {
                prov = it->second;
                state->provenance.erase(it);
            }
            if (!h.emit) {
                ++state->discarded;
                DEBUG("CHARTS pirate minichunks: discard minichunk {:d} (opened before the start "
                      "rule allowed it)",
                      h.minichunk);
                continue;
            }
            if (!prov)
                FATAL_ERROR("CHARTS pirate minichunks: no provenance for minichunk {:d}",
                            h.minichunk);
            const int id = state->claim_host_frame(unique_name);
            if (id < 0)
                return -1;
            pending.push_back({h.minichunk, id, h.unwritten_samples, state->emitted++, prov});
        }
        for (const auto m : d.opened) { // snapshot the opening raw frame's provenance
            auto snap = state->out_buf->metadata_pool->request_metadata_object();
            snap->deepCopy(raw);
            state->provenance[m] = snap;
        }
        if (d.statistics_reset)
            INFO("CHARTS pirate minichunks of ring {:s}: statistics reset at FPGA_SEQ_NUM {:d}; "
                 "minichunks resume when warm again",
                 state->ring_name, seq);
        return 0;
    }

    cudaEvent_t execute(cudaPipelineState&, const std::vector<cudaEvent_t>&) override {
        pre_execute();
        auto& link = *state->link;
        if (link.beamformer_last_seq != frame_prev_seq
            || link.beamformer_open_minichunk != frame_prev_open)
            FATAL_ERROR("CHARTS pirate minichunks: the beamformer of ring {:s} has not run "
                        "exactly the frames before this one; cudaChartsMinichunkOutput must run "
                        "before cudaChartsBeamformerCommand in the same cudaProcess",
                        link.ring_name);
        if (pending.empty())
            return nullptr;
        cudaStream_t stream = device.getStream(cuda_stream_id);
        record_start_event();
        CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, link.ring_written, 0));
        const auto pieces =
            pirate_host_copy(link.n_beams, link.n_freq, state->beam_begin, state->beam_end);
        const std::size_t slot_bytes = pirate_slot_bytes(link.n_beams, link.n_freq);
        for (const auto& p : pending) {
            fill_metadata(p);
            const std::size_t s = static_cast<std::size_t>(p.minichunk) % link.slots;
            const std::uint8_t* slot = link.base + s * slot_bytes;
            std::uint8_t* host = state->out_buf->frames[p.host_id];
            for (const auto& piece : pieces)
                CHECK_CUDA_ERROR(cudaMemcpyAsync(host + piece.host_offset,
                                                 slot + piece.slot_offset, piece.bytes,
                                                 cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_ERROR(cudaEventRecord(link.slot_released[s], stream));
            DEBUG("CHARTS pirate minichunks: minichunk {:d} (fpga_seq_num {:d}) slot {:d} -> "
                  "host frame {:d}, {:d} unwritten samples",
                  p.minichunk, p.minichunk * int4_minichunk_seq, s, p.host_id, p.unwritten);
            if (p.counter == 0)
                INFO("CHARTS pirate minichunks: first minichunk {:d} (fpga_seq_num {:d}) of ring "
                     "{:s}",
                     p.minichunk, p.minichunk * int4_minichunk_seq, link.ring_name);
        }
        // The end event is kept for finalize_frame and profiling but not returned: returning
        // it would make the beamformer (which waits on every stream's last event) wait for this
        // D2H. The ring is protected by the slot release events, the host frames by
        // finalize_frame.
        (void)record_end_event();
        return nullptr;
    }

    void finalize_frame() override {
        if (!pending.empty() && end_event)
            CHECK_CUDA_ERROR(cudaEventSynchronize(end_event)); // independent of the final signal
        cudaCommand::finalize_frame(); // profiling, destroys start/end events
        for (const auto& p : pending) {
            state->out_buf->mark_frame_full(unique_name, p.host_id);
            state->host_frame_full();
        }
        pending.clear();
        state->in_buf->mark_frame_empty(unique_name, gpu_frame_id % state->in_buf->num_frames);
    }

    std::string get_performance_metric_string() override {
        return fmt::format("Time: {:.3f} ms, emitted {:d}, discarded {:d}",
                           get_last_gpu_execution_time() * 1e3, state->emitted, state->discarded);
    }

private:
    struct Pending {
        std::int64_t minichunk;
        int host_id;
        int unwritten;
        std::int64_t counter;
        std::shared_ptr<metadataObject> provenance;
    };

    void fill_metadata(const Pending& p) {
        Buffer* out = state->out_buf;
        out->allocate_new_metadata_object(p.host_id);
        auto meta = get_charts_metadata(out, p.host_id);
        if (!meta)
            FATAL_ERROR("CHARTS pirate minichunks: no chartsMetadata on {:s}[{:d}]",
                        out->buffer_name, p.host_id);
        meta->deepCopy(p.provenance);
        meta->set_fpga_seq_num(p.minichunk * int4_minichunk_seq);
        meta->set_time_downsampling_fpga(static_cast<int>(int4_seq_per_sample));
        meta->set_lost_timesamples(p.unwritten);
        meta->set_frame_counter(static_cast<int>(p.counter));
        meta->dims = -1;
        meta->type = kotekan::unknown_type;
        meta->set_name("");
    }

    std::shared_ptr<chartsMinichunkOutputState> state;
    std::vector<Pending> pending; // this GPU frame's emissions, <= 2
    std::optional<std::int64_t> frame_prev_seq, frame_prev_open; // run-time order check
};

REGISTER_CUDA_COMMAND_WITH_STATE(cudaChartsMinichunkOutput, chartsMinichunkOutputState);
