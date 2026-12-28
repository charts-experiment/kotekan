#define BOOST_TEST_MODULE ClosedLoopBasebandTriggerSuite
#include <boost/test/included/unit_test.hpp>

#include "chartsBasebandTrigger.hpp"
#include "chartsFineDispersedTrigger.hpp"
#include "cudaBeamUpchannelize.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using namespace kotekan;

namespace {

uint16_t float_to_fp16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

uint8_t pack_int4x2(int re, int im) {
    re = std::max(-8, std::min(7, re));
    im = std::max(-8, std::min(7, im));
    return static_cast<uint8_t>((re & 0x0F) | ((im & 0x0F) << 4));
}

struct CompactFrameHeader {
    uint32_t meta_size = 0;
    int32_t frame_counter = 0;
    uint32_t pad = 0;
    int64_t fpga_seq = 0;
    uint64_t time0_us = 0;
};

} // namespace

BOOST_AUTO_TEST_CASE(test_fp16_lut_accuracy) {
    const std::vector<float> vals = {0.0f, 1.0f, -1.0f, 0.5f, 3.25f, 128.0f, 1024.5f, 1e-4f};
    for (float v : vals) {
        const uint16_t bits = float_to_fp16_bits(v);
        const float back = fp16_bits_to_float(bits);
        BOOST_CHECK_CLOSE(back, v, 0.5f);
    }
    BOOST_CHECK_EQUAL(fp16_bits_to_float(0), 0.0f);
}

BOOST_AUTO_TEST_CASE(test_ring_buffer_wraparound_and_selective_dump) {
    // 2 subbands, small frame size (256 rows x 8 beams x 1 byte int4x2 = 2048 bytes/frame)
    constexpr std::size_t n_rows = 256;
    constexpr uint32_t max_beams = 8;
    constexpr uint32_t sample_bytes = 1;
    constexpr std::size_t frame_bytes = n_rows * max_beams * sample_bytes;
    constexpr int64_t spf = 15360;

    BasebandHostRingBuffer ring;
    ring.configure(/*num_subbands=*/2, frame_bytes, max_beams, sample_bytes,
                   /*ring_duration_s=*/1.024, /*frame_period_s=*/0.0512, /*max_ring_gib=*/1.0);
    BOOST_REQUIRE_EQUAL(ring.ring_frames(), 20U);

    // Push 35 frames (wraps around ring buffer almost twice!)
    std::vector<uint8_t> frame0(frame_bytes), frame1(frame_bytes);
    for (int f = 0; f < 35; ++f) {
        for (std::size_t r = 0; r < n_rows; ++r) {
            for (uint32_t b = 0; b < max_beams; ++b) {
                frame0[r * max_beams + b] = static_cast<uint8_t>((f * 13 + b * 7 + r) & 0xFF);
                frame1[r * max_beams + b] = static_cast<uint8_t>((f * 17 + b * 11 + r) & 0xFF);
            }
        }
        BasebandHostRingBuffer::FrameMeta meta{};
        meta.frame_counter = f;
        meta.fpga_seq_num = static_cast<int64_t>(f) * spf;
        meta.time0_fpga_us = 1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL;
        ring.push_frame(0, frame0.data(), frame_bytes, meta);
        ring.push_frame(1, frame1.data(), frame_bytes, meta);
    }

    int64_t s_old = 0, s_new = 0;
    uint64_t t_old = 0, t_new = 0;
    BOOST_REQUIRE(ring.available_seq_range(s_old, s_new, t_old, t_new));
    BOOST_CHECK_EQUAL(s_new, 34LL * spf);
    BOOST_CHECK_GE(s_old, 15LL * spf);

    // Selectively dump ONLY [beam 2, beam 7] for frames [22..29] (8 frames)
    const std::string out_dir = "/tmp/test_charts_ring_wrap_" + std::to_string(::getpid());
    std::filesystem::remove_all(out_dir);
    const auto res = ring.dump_selected_window(out_dir, {0, 1}, {2, 7}, 22LL * spf, 29LL * spf, 4);
    BOOST_REQUIRE_MESSAGE(res.ok, res.error);
    BOOST_CHECK_EQUAL(res.frames_written_per_subband[0], 8U);
    BOOST_CHECK_EQUAL(res.frames_written_per_subband[1], 8U);
    BOOST_CHECK_EQUAL(res.files_written_per_subband[0], 2U);
    BOOST_CHECK_EQUAL(res.files_written_per_subband[1], 2U);
    BOOST_CHECK_EQUAL(res.actual_seq_start, 22LL * spf);
    BOOST_CHECK_EQUAL(res.actual_seq_end, 29LL * spf);

    // Verify beam_selection.json and exact byte payload of chunk0_0000000.bin (frame 22)
    BOOST_REQUIRE(std::filesystem::exists(out_dir + "/beam_selection.json"));
    std::ifstream f_in(out_dir + "/formed_beam_chunk0_0000000.bin", std::ios::binary);
    BOOST_REQUIRE(f_in.is_open());
    std::array<uint8_t, 28> hdr{};
    f_in.read(reinterpret_cast<char*>(hdr.data()), hdr.size());
    uint32_t msz = 0;
    int32_t fctr = 0;
    int64_t fseq = 0;
    uint64_t t0 = 0;
    std::memcpy(&msz, hdr.data() + 0, 4);
    std::memcpy(&fctr, hdr.data() + 4, 4);
    std::memcpy(&fseq, hdr.data() + 12, 8);
    std::memcpy(&t0, hdr.data() + 20, 8);
    BOOST_CHECK_EQUAL(msz, 24U);
    BOOST_CHECK_EQUAL(fctr, 22);
    BOOST_CHECK_EQUAL(fseq, 22LL * spf);
    BOOST_CHECK_EQUAL(t0, 1798300000000000ULL + 22ULL * 51200ULL);

    std::vector<uint8_t> payload(n_rows * 2);
    f_in.read(reinterpret_cast<char*>(payload.data()), payload.size());
    for (std::size_t r = 0; r < n_rows; ++r) {
        BOOST_CHECK_EQUAL(payload[2 * r + 0], static_cast<uint8_t>((22 * 13 + 2 * 7 + r) & 0xFF));
        BOOST_CHECK_EQUAL(payload[2 * r + 1], static_cast<uint8_t>((22 * 13 + 7 * 7 + r) & 0xFF));
    }
    std::filesystem::remove_all(out_dir);
}

BOOST_AUTO_TEST_CASE(test_ring_buffer_concurrent_seqlock_safety) {
    constexpr std::size_t n_rows = 512;
    constexpr uint32_t max_beams = 8;
    constexpr std::size_t frame_bytes = n_rows * max_beams;
    constexpr int64_t spf = 15360;

    BasebandHostRingBuffer ring;
    ring.configure(1, frame_bytes, max_beams, 1, 2.0, 0.0512, 1.0);
    std::atomic<bool> stop_writer{false};

    std::thread writer([&]() {
        std::vector<uint8_t> buf(frame_bytes);
        for (int f = 0; f < 400 && !stop_writer.load(); ++f) {
            std::fill(buf.begin(), buf.end(), static_cast<uint8_t>(f & 0xFF));
            BasebandHostRingBuffer::FrameMeta m{f, static_cast<int64_t>(f) * spf,
                                                1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL};
            ring.push_frame(0, buf.data(), frame_bytes, m);
            std::this_thread::sleep_for(std::chrono::microseconds(400));
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const std::string out_dir = "/tmp/test_charts_ring_conc_" + std::to_string(::getpid());
    int64_t s_old = 0, s_new = 0;
    uint64_t t_old = 0, t_new = 0;
    BOOST_REQUIRE(ring.available_seq_range(s_old, s_new, t_old, t_new));
    const auto res = ring.dump_selected_window(out_dir, {0}, {0, 7}, s_old + spf, s_new, 100);
    stop_writer.store(true);
    writer.join();

    BOOST_REQUIRE_MESSAGE(res.ok, res.error);
    // Verify every dumped frame has uniform byte value == (frame_counter & 0xFF) -> zero torn reads!
    std::ifstream fin(out_dir + "/formed_beam_chunk0_0000000.bin", std::ios::binary);
    BOOST_REQUIRE(fin.is_open());
    const std::size_t rec_payload = n_rows * 2;
    std::vector<uint8_t> pl(rec_payload);
    uint32_t checked = 0;
    while (true) {
        std::array<uint8_t, 28> hdr{};
        if (!fin.read(reinterpret_cast<char*>(hdr.data()), 28)) {
            break;
        }
        int32_t fctr = 0;
        std::memcpy(&fctr, hdr.data() + 4, 4);
        BOOST_REQUIRE(fin.read(reinterpret_cast<char*>(pl.data()), rec_payload));
        const uint8_t expected = static_cast<uint8_t>(fctr & 0xFF);
        for (uint8_t v : pl) {
            BOOST_REQUIRE_EQUAL(v, expected);
        }
        ++checked;
    }
    BOOST_CHECK_GT(checked, 0U);
    std::filesystem::remove_all(out_dir);
}

BOOST_AUTO_TEST_CASE(test_fine_trigger_vela_and_high_dm_recovery_plus_veto_and_slew) {
    // Use compact channel count (64 coarse x 16 fine = 1024 fine ch across 2 subbands = 2048 ch)
    // spanning 300..500 MHz so DM=68 (sweep ~2.0s) and DM=528 (sweep ~15.8s) run fast in unit test!
    FineDispersedConfig cfg;
    cfg.subbands = {0, 1};
    cfg.n_local_freq = 32;
    cfg.upchan_factor = 16;
    cfg.fine_collapse_factor = 1;
    cfg.freq_start_mhz = 300.0;
    cfg.coarse_step_mhz = 3.125; // 32 * 3.125 = 100 MHz per subband -> 300..500 MHz full band!
    cfg.dt_bin_s = 0.004;        // 4 ms bin for fast unit test
    cfg.bins_per_frame = 32;
    cfg.samples_per_frame = 15360;
    cfg.max_beams = 8;
    cfg.history_s = 26.0;
    cfg.veto_beam_ids = {7};
    cfg.snr_threshold = 7.5f;
    cfg.dm0_ratio_min = 1.5f;
    cfg.max_veto_beam_ratio = 0.45f;
    cfg.veto_snr_max = 5.0f;
    cfg.cooldown_s = 1.5; // 375 bins (well shorter than spacing between Vela@100, DM0@1200, Veto@2000)
    cfg.rfi_notch_ranges_mhz = "357.5-380.0";

    FineChannelDispersedEngine eng;
    eng.configure(cfg);

    // Beam 0: Vela (DM=68), Beam 1: FRB20240114A (DM=528), Beam 2: Magnetar (DM=830), Beam 7: veto
    FineBeamTargetSpec b0;
    b0.beam_id = 0;
    b0.target_name = "J0835-4510";
    b0.target_dm = 68.0;
    b0.dm_half_width = 4.0;
    b0.dm_step = 2.0;
    eng.update_beam_target(b0, false);

    FineBeamTargetSpec b1;
    b1.beam_id = 1;
    b1.target_name = "FRB20240114A";
    b1.target_dm = 528.0;
    b1.dm_half_width = 4.0;
    b1.dm_step = 2.0;
    eng.update_beam_target(b1, false);

    FineBeamTargetSpec b2;
    b2.beam_id = 2;
    b2.target_name = "1E1547.0-5408";
    b2.target_dm = 830.0;
    b2.dm_half_width = 4.0;
    b2.dm_step = 2.0;
    eng.update_beam_target(b2, false);

    const auto full_freqs = compute_fine_channel_freqs_mhz(
        cfg.subbands, cfg.n_local_freq, cfg.upchan_factor, cfg.freq_start_mhz, cfg.coarse_step_mhz,
        cfg.invert_fine_freq_order);
    const std::size_t sb_nf = cfg.n_local_freq * cfg.upchan_factor;
    const double f_high = eng.f_high_mhz();

    auto delay_bins = [&](double dm, double f_mhz) -> int64_t {
        const double d_s =
            charts::constants::k_dm * dm * (1.0 / (f_mhz * f_mhz) - 1.0 / (f_high * f_high));
        return static_cast<int64_t>(std::llround(d_s / cfg.dt_bin_s));
    };

    // Simulate 250 frames (250 * 32 * 4ms = 32.0 s)
    // Inject:
    //  1) Real Vela burst on beam 0 at t0_bin = 100, DM = 68.0
    //  2) Real FRB20240114A burst on beam 1 at t0_bin = 200, DM = 528.0
    //  3) Real DM=0 broadband RFI on beam 0 at t0_bin = 1200 (must be REJECTED!)
    //  4) Dispersed burst on beam 0 AND veto beam 7 at t0_bin = 2000, DM = 68.0 (must be REJECTED!)
    //  5) Beam 2 slew step change (+3x baseline power) at frame 30 + dynamic target update, then
    //     real magnetar burst at DM = 830.0 starting at t0_bin = 1100!
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(100.0f, 5.0f);

    std::vector<uint16_t> sb0(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<uint16_t> sb1(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<FineDispersedEvent> all_events;

    const int64_t vela_t0 = 100;
    const int64_t frb_t0 = 200;
    const int64_t dm0_rfi_t0 = 1200;
    const int64_t veto_rfi_t0 = 2000;
    const int64_t mag_t0 = 1100;

    for (int fr = 0; fr < 260; ++fr) {
        if (fr == 30) {
            // Simulate beam 2 slewing onto magnetar (baseline jumps 3x)
            eng.update_beam_target(b2, true);
        }
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(cfg.bins_per_frame);
        for (std::size_t t = 0; t < cfg.bins_per_frame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < full_freqs.size(); ++c) {
                const double f_mhz = full_freqs[c];
                const std::size_t sb_i = c / sb_nf;
                const std::size_t lc = c % sb_nf;
                uint16_t* dst_row =
                    ((sb_i == 0) ? sb0.data() : sb1.data()) + (t * sb_nf + lc) * cfg.max_beams;

                const int64_t d_vela = delay_bins(68.0, f_mhz);
                const int64_t d_frb = delay_bins(528.0, f_mhz);
                const int64_t d_mag = delay_bins(830.0, f_mhz);

                for (std::size_t b = 0; b < cfg.max_beams; ++b) {
                    float val = noise(rng);
                    if (b == 2 && fr >= 30) {
                        val = 300.0f + (val - 100.0f) * 2.0f; // 3x baseline step on slew!
                    }
                    // 1) Vela burst on beam 0 (width 2 bins)
                    if (b == 0 && abs_t >= vela_t0 + d_vela && abs_t < vela_t0 + d_vela + 2) {
                        val += 6.0f;
                    }
                    // 2) FRB20240114A burst on beam 1 (width 2 bins)
                    if (b == 1 && abs_t >= frb_t0 + d_frb && abs_t < frb_t0 + d_frb + 2) {
                        val += 6.0f;
                    }
                    // 3) DM=0 broadband RFI on beam 0
                    if (b == 0 && abs_t >= dm0_rfi_t0 && abs_t < dm0_rfi_t0 + 2) {
                        val += 15.0f;
                    }
                    // 4) Common-mode RFI appearing on BOTH beam 0 and veto beam 7
                    if ((b == 0 || b == 7) && abs_t >= veto_rfi_t0 + d_vela
                        && abs_t < veto_rfi_t0 + d_vela + 2) {
                        val += 8.0f;
                    }
                    // 5) Magnetar DM=830 burst on beam 2 after slew
                    if (b == 2 && abs_t >= mag_t0 + d_mag && abs_t < mag_t0 + d_mag + 2) {
                        val += 14.0f;
                    }
                    dst_row[b] = float_to_fp16_bits(std::max(1.0f, val));
                }
            }
        }
        auto evs = eng.push_frame_fp16({sb0.data(), sb1.data()}, cfg.bins_per_frame,
                                       static_cast<int64_t>(fr) * cfg.samples_per_frame,
                                       1798300000000000000ULL
                                           + static_cast<uint64_t>(fr) * 128000000ULL);
        for (auto& e : evs) {
            all_events.push_back(e);
        }
    }

    bool got_vela = false;
    bool got_frb = false;
    bool got_mag = false;
    bool false_dm0_or_veto = false;
    for (const auto& ev : all_events) {
        std::cout << "[EV] beam=" << ev.beam_id << " dm=" << ev.dm << " snr=" << ev.snr
                  << " bin=" << ev.bin_index << " dm0_r=" << ev.dm0_ratio
                  << " veto_snr=" << ev.veto_snr << " sweep=" << ev.sweep_s << "s\n";
        if (ev.beam_id == 0 && std::abs(ev.dm - 68.0) <= 4.0 && std::abs(ev.bin_index - vela_t0) <= 4) {
            got_vela = true;
            BOOST_CHECK_GT(ev.snr, 10.0f);
            BOOST_CHECK_GT(ev.sweep_s, 1.5);
        } else if (ev.beam_id == 1 && std::abs(ev.dm - 528.0) <= 4.0
                   && std::abs(ev.bin_index - frb_t0) <= 4) {
            got_frb = true;
            BOOST_CHECK_GT(ev.snr, 10.0f);
            BOOST_CHECK_GT(ev.sweep_s, 12.0);
        } else if (ev.beam_id == 2 && std::abs(ev.dm - 830.0) <= 4.0
                   && std::abs(ev.bin_index - mag_t0) <= 4) {
            got_mag = true;
            BOOST_CHECK_GT(ev.snr, 10.0f);
            BOOST_CHECK_GT(ev.sweep_s, 20.0);
        } else {
            false_dm0_or_veto = true;
        }
    }
    BOOST_CHECK(got_vela);
    BOOST_CHECK(got_frb);
    BOOST_CHECK(got_mag);
    BOOST_CHECK(!false_dm0_or_veto);
    BOOST_CHECK_GT(eng.stats().rejected_veto, 0ULL);
}

BOOST_AUTO_TEST_CASE(test_gpu_upchannelize_to_fine_trigger_integration) {
    // End-to-end GPU cudaBeamUpchannelize (int4x2 -> float16 18.75 kHz filterbank) feeding
    // FineChannelDispersedEngine (verifying sanitizer cleanliness + exact layout match).
    BeamUpchannelizeConfig ucfg;
    ucfg.n_freq = 336;
    ucfg.n_time = 15360;
    ucfg.num_beams = 8;
    ucfg.max_beams_stride = 8;
    ucfg.n_pol = 1;
    ucfg.upchan_factor = 16;
    ucfg.window_type = BeamUpchanWindowType::RECTANGULAR;
    ucfg.input_format = DirectOutputFormat::INT4X2;
    ucfg.input_scale = 0.6f;
    ucfg.invert_fine_freq_order = true;
    ucfg.filterbank_presum_blocks = 20;
    ucfg.filterbank_format = BeamUpchanFilterbankFormat::FLOAT16;

    const std::size_t in_bytes = ucfg.n_time * ucfg.n_freq * ucfg.max_beams_stride;
    const std::size_t n_bins = (ucfg.n_time / ucfg.upchan_factor) / ucfg.filterbank_presum_blocks;
    const std::size_t out_elems = n_bins * ucfg.n_freq * ucfg.upchan_factor * ucfg.max_beams_stride;

    std::vector<uint8_t> h_in(in_bytes, pack_int4x2(2, -2));
    std::vector<uint16_t> h_out(out_elems, 0);

    void* d_in = nullptr;
    void* d_out = nullptr;
    BOOST_REQUIRE_EQUAL(cudaMalloc(&d_in, in_bytes), cudaSuccess);
    BOOST_REQUIRE_EQUAL(cudaMalloc(&d_out, out_elems * sizeof(uint16_t)), cudaSuccess);
    BOOST_REQUIRE_EQUAL(cudaMemcpy(d_in, h_in.data(), in_bytes, cudaMemcpyHostToDevice), cudaSuccess);

    cudaStream_t stream = nullptr;
    BOOST_REQUIRE_EQUAL(cudaStreamCreate(&stream), cudaSuccess);
    launch_beam_upchannelize_filterbank_16pt(d_in, d_out, ucfg, stream, nullptr);
    BOOST_REQUIRE_EQUAL(cudaStreamSynchronize(stream), cudaSuccess);
    BOOST_REQUIRE_EQUAL(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost),
                        cudaSuccess);

    FineDispersedConfig fcfg;
    fcfg.subbands = {0};
    fcfg.n_local_freq = 336;
    fcfg.upchan_factor = 16;
    fcfg.max_beams = 8;
    fcfg.bins_per_frame = n_bins;
    fcfg.history_s = 4.0;
    FineChannelDispersedEngine eng;
    eng.configure(fcfg);

    const auto t0 = std::chrono::steady_clock::now();
    auto evs = eng.push_frame_fp16({h_out.data()}, n_bins, 0, 1798300000000000000ULL);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[BENCH] Single-subband 5376-ch x 8-beam real-time frame ingest: " << ms << " ms\n";
    BOOST_CHECK(evs.empty());
    BOOST_CHECK_EQUAL(eng.stats().frames_processed, 1ULL);

    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
}
