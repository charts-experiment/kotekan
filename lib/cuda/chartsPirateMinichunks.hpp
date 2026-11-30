#ifndef CHARTS_PIRATE_MINICHUNKS_HPP
#define CHARTS_PIRATE_MINICHUNKS_HPP

// WP11 (WP11_MINICHUNK_COPY_PLAN.md): emission schedule of the pirate minichunks and the link
// between the beamformer, which owns and writes the GPU minichunk ring, and the
// cudaChartsMinichunkOutput command, which copies closed minichunks to the pirate host buffer.
// Host C++ only (not included by any .cu file).

#include "cudaChartsInt4Quantizer.hpp"

#include "fmt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace beamformer {

struct PirateScheduleParams {
    std::int64_t raw_n_time = 0;       // T_raw: multiple of 320, <= 15360
    std::int64_t warmup_frames = 0;    // int4_warmup_frames >= 1
    std::int64_t reset_gap_frames = 0; // int4_reset_gap_frames >= 1
};

struct PirateHandled {          // a minichunk that this frame no longer touches
    std::int64_t minichunk = 0; // m; fpga_seq_num = 81920 m
    bool emit = false;          // false: discarded (opened before the start rule allowed it)
    int unwritten_samples = 0;  // positions no frame wrote (left -8), 0..255
};

struct PirateFrameDecision {
    std::int64_t first_minichunk = 0, last_minichunk = 0; // written by this frame
    std::vector<PirateHandled> handled;                    // ascending, at most 2
    std::vector<std::int64_t> opened;                      // ascending, at most 2 (the memsets)
    bool statistics_reset = false;
    std::optional<std::int64_t> open_before; // last minichunk opened before this frame
};

// WP11_MINICHUNK_COPY_PLAN.md §3.1, mirrored by test_charts/sim/int4_quantizer.py.
class PirateEmissionSchedule {
public:
    explicit PirateEmissionSchedule(const PirateScheduleParams& p) : p_(p) {
        if (p.raw_n_time <= 0 || p.raw_n_time % int4_seq_per_sample != 0
            || p.raw_n_time / int4_seq_per_sample > static_cast<std::int64_t>(int4_max_windows))
            throw std::invalid_argument(
                fmt::format("pirate schedule: T_raw {:d} must be a positive multiple of 320 and "
                            "<= 15360",
                            p.raw_n_time));
        if (p.warmup_frames < 1 || p.reset_gap_frames < 1)
            throw std::invalid_argument(
                "pirate schedule: warmup_frames and reset_gap_frames must be >= 1");
        n_time_ = p.raw_n_time / int4_seq_per_sample;
    }

    PirateFrameDecision next_frame(std::int64_t seq) {
        if (seq < 0 || seq % int4_seq_per_sample != 0)
            throw std::invalid_argument(
                fmt::format("FPGA_SEQ_NUM {:d} must be >= 0 and a multiple of 320", seq));
        if (expected_ && seq < *expected_)
            throw std::invalid_argument(
                fmt::format("FPGA_SEQ_NUM {:d} goes back or overlaps the previous frame "
                            "(expected >= {:d})",
                            seq, *expected_));
        const auto chunk = static_cast<std::int64_t>(int4_minichunk_samples);
        const std::int64_t s = seq / int4_seq_per_sample;
        const std::int64_t last = s + n_time_ - 1;
        PirateFrameDecision d;
        d.first_minichunk = s / chunk;
        d.last_minichunk = last / chunk;
        d.open_before = open_;

        // (1) minichunks this frame no longer touches: completed by an earlier frame or passed
        // by a jump.
        for (auto it = unhandled_.begin();
             it != unhandled_.end() && it->first < d.first_minichunk;) {
            d.handled.push_back({it->first, it->second.eligible,
                                 static_cast<int>(chunk) - it->second.covered});
            it = unhandled_.erase(it);
        }

        // (2) statistics epoch: the beamformer's reset rule.
        d.statistics_reset = expected_ && (seq - *expected_) / p_.raw_n_time >= p_.reset_gap_frames;
        if (d.statistics_reset) {
            epoch_frames_ = 0;
            warm_sample_.reset();
        }
        if (!warm_sample_ && epoch_frames_ >= p_.warmup_frames)
            warm_sample_ = s;

        // (3) minichunks this frame writes; eligibility is decided when a minichunk opens.
        for (std::int64_t m = d.first_minichunk; m <= d.last_minichunk; ++m) {
            const std::int64_t n =
                std::min(last, chunk * m + chunk - 1) - std::max(s, chunk * m) + 1;
            auto it = unhandled_.find(m);
            if (it == unhandled_.end()) { // = the beamformer's slot-opening set
                const bool eligible = warm_sample_ && chunk * m >= *warm_sample_
                                      && (started_ || m % pirate_align_minichunks == 0);
                started_ = started_ || eligible;
                it = unhandled_.emplace(m, Open{eligible, 0}).first;
                d.opened.push_back(m);
            }
            it->second.covered += static_cast<int>(n);
        }
        open_ = d.last_minichunk;
        prev_seq_ = seq;
        expected_ = seq + p_.raw_n_time;
        ++epoch_frames_;
        return d;
    }

    std::optional<std::int64_t> open_minichunk() const {
        return open_;
    }
    std::optional<std::int64_t> previous_seq() const {
        return prev_seq_;
    }

private:
    struct Open {
        bool eligible;
        int covered;
    };
    PirateScheduleParams p_;
    std::int64_t n_time_ = 0;
    std::optional<std::int64_t> expected_, prev_seq_, open_, warm_sample_;
    std::int64_t epoch_frames_ = 0;
    bool started_ = false;
    std::map<std::int64_t, Open> unhandled_;
};

struct PirateHostOutput { // published by the copy command, recorded by the beamformer descriptor
    std::string command;  // unique name of the cudaChartsMinichunkOutput entry
    std::string buffer;   // out_buf as named in the cudaProcess (descriptor convention)
    int num_frames = 0;
    std::size_t beam_begin = 0, beam_end = 0, frame_bytes = 0;
};

// Shared by the beamformer state (owner of the ring) and the copy command state of one ring.
// Every field is touched only by the cudaProcess main thread, after construction.
class PirateRingLink {
public:
    PirateRingLink(int gpu_id_, std::string ring_name_) :
        gpu_id(gpu_id_), ring_name(std::move(ring_name_)) {}
    ~PirateRingLink() {
        for (auto event : slot_released)
            if (event)
                (void)cudaEventDestroy(event);
        if (ring_written)
            (void)cudaEventDestroy(ring_written);
    }
    PirateRingLink(const PirateRingLink&) = delete;
    PirateRingLink& operator=(const PirateRingLink&) = delete;

    // chartsBeamformerState::configure_int4, once per ring. Creates slots + 1 events.
    void attach_beamformer(const std::string& owner, std::uint8_t* base_, std::size_t slots_,
                           std::size_t n_beams_, std::size_t n_freq_,
                           const PirateScheduleParams& schedule_) {
        if (!beamformer.empty())
            throw std::invalid_argument(
                fmt::format("pirate ring {:s} on GPU {:d} is already written by {:s}", ring_name,
                            gpu_id, beamformer));
        slot_released.assign(slots_, nullptr);
        for (auto& event : slot_released)
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&ring_written, cudaEventDisableTiming));
        beamformer = owner;
        base = base_;
        slots = slots_;
        n_beams = n_beams_;
        n_freq = n_freq_;
        schedule = schedule_;
    }

    // chartsMinichunkOutputState, once per ring.
    void attach_copier(const PirateHostOutput& output) {
        if (host_output)
            throw std::invalid_argument(
                fmt::format("pirate ring {:s} on GPU {:d} already has a minichunk output command",
                            ring_name, gpu_id));
        host_output = output;
    }

    const int gpu_id;
    const std::string ring_name;
    // beamformer side (construction)
    std::string beamformer; // empty until attached
    std::uint8_t* base = nullptr;
    std::size_t slots = 0, n_beams = 0, n_freq = 0;
    PirateScheduleParams schedule;
    // copy side (construction)
    std::optional<PirateHostOutput> host_output;
    // events, persistent
    std::vector<cudaEvent_t> slot_released; // [slots]
    cudaEvent_t ring_written = nullptr;
    // run time, cudaProcess main thread only
    std::optional<std::int64_t> beamformer_last_seq;       // seq of the last beamformer frame
    std::optional<std::int64_t> beamformer_open_minichunk; // its pirate_open_minichunk after it

private:
    static void check(cudaError_t err) {
        if (err != cudaSuccess)
            throw std::runtime_error(fmt::format("pirate ring link: {:s}",
                                                 cudaGetErrorString(err)));
    }
};

// Process-wide registry of weak references keyed by (gpu_id, ring_name); creates on first use.
inline std::shared_ptr<PirateRingLink> pirate_ring_link(int gpu_id, const std::string& ring_name) {
    static std::mutex mutex;
    static std::map<std::pair<int, std::string>, std::weak_ptr<PirateRingLink>> links;
    std::lock_guard<std::mutex> lock(mutex);
    auto& weak = links[{gpu_id, ring_name}];
    if (auto link = weak.lock())
        return link;
    auto link = std::make_shared<PirateRingLink>(gpu_id, ring_name);
    weak = link;
    return link;
}

} // namespace beamformer

#endif
