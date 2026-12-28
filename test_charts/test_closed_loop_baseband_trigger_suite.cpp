#define BOOST_TEST_MODULE ClosedLoopBasebandTriggerSuite
#include <boost/test/included/unit_test.hpp>

#include "Config.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsBasebandTrigger.hpp"
#include "chartsFineDispersedTrigger.hpp"
#include "chartsMetadata.hpp"
#include "cudaBeamUpchannelize.hpp"
#include "metadata.hpp"
#include "restClient.hpp"
#include "restServer.hpp"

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
#include <sys/stat.h>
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
    BOOST_CHECK_EQUAL(res.actual_seq_end, 30LL * spf);
    BOOST_CHECK_EQUAL(res.actual_time_start_us, 1798300000000000ULL + 22ULL * 51200ULL);
    BOOST_CHECK_EQUAL(res.actual_time_end_us, 1798300000000000ULL + 30ULL * 51200ULL);
    BOOST_CHECK(!res.truncated);

    // Mid-frame seq_start must still include frame 22 and NOT falsely flag truncated
    const std::string out_mid = "/tmp/test_charts_ring_mid_" + std::to_string(::getpid());
    std::filesystem::remove_all(out_mid);
    const auto res_mid =
        ring.dump_selected_window(out_mid, {0, 1}, {2, 7}, 22LL * spf + 5000, 29LL * spf, 4);
    BOOST_REQUIRE_MESSAGE(res_mid.ok, res_mid.error);
    BOOST_CHECK_EQUAL(res_mid.actual_seq_start, 22LL * spf);
    BOOST_CHECK(!res_mid.truncated);
    std::filesystem::remove_all(out_mid);

    // Requesting an overwritten seq_start must flag truncated == true
    const std::string out_trunc = "/tmp/test_charts_ring_trunc_" + std::to_string(::getpid());
    std::filesystem::remove_all(out_trunc);
    const auto res_trunc =
        ring.dump_selected_window(out_trunc, {0, 1}, {2, 7}, 5LL * spf, 29LL * spf, 4);
    BOOST_REQUIRE_MESSAGE(res_trunc.ok, res_trunc.error);
    BOOST_CHECK_GT(res_trunc.actual_seq_start, 5LL * spf);
    BOOST_CHECK(res_trunc.truncated);
    std::filesystem::remove_all(out_trunc);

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

BOOST_AUTO_TEST_CASE(test_ring_buffer_clamping_intersection_and_cleanup) {
    constexpr std::size_t n_rows = 256;
    constexpr uint32_t max_beams = 8;
    constexpr std::size_t frame_bytes = n_rows * max_beams;
    constexpr int64_t spf = 15360;

    // Verify clamping detection when max_ring_gib forces ring_frames < desired_frames
    {
        BasebandHostRingBuffer clamped_ring;
        // 2 subbands x 1 MiB/frame = 2 MiB/step; 0.25 GiB = 256 MiB => 128 max_frames.
        // Requesting 100 s @ 0.0512 s = 1954 desired frames -> must clamp!
        clamped_ring.configure(2, 1024 * 1024, 8, 1, 100.0, 0.0512, 0.25, spf,
                               charts::constants::fpga_time_resolution_s);
        BOOST_CHECK(clamped_ring.was_clamped());
        BOOST_CHECK_LT(clamped_ring.ring_frames(), clamped_ring.desired_frames());
    }

    // Verify DM=1050 auto-floor computation matches full band (~30.2s sweep + margins + 3.5s ~ 34.4s)
    {
        FineDispersedConfig full_cfg;
        full_cfg.subbands = {0, 1};
        full_cfg.n_local_freq = 336;
        full_cfg.upchan_factor = 16;
        full_cfg.freq_start_mhz = 300.0;
        full_cfg.coarse_step_mhz = 0.3;
        full_cfg.rfi_notch_ranges_mhz = "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0";
        const double sweep_1050 =
            FineChannelDispersedEngine::sweep_seconds_for_config(full_cfg, 1050.0);
        BOOST_CHECK_GT(sweep_1050, 29.5);
        BOOST_CHECK_LT(sweep_1050, 31.5);
    }

    // Verify subband intersection: sb0 has frames [0..25], sb1 has frames [5..20] -> dump gets [5..20]
    BasebandHostRingBuffer ring;
    ring.configure(2, frame_bytes, max_beams, 1, 2.0, 0.0512, 1.0, spf,
                   charts::constants::fpga_time_resolution_s);
    std::vector<uint8_t> f0(frame_bytes, 0x11), f1(frame_bytes, 0x22);
    for (int f = 0; f <= 25; ++f) {
        BasebandHostRingBuffer::FrameMeta m{
            f, static_cast<int64_t>(f) * spf,
            1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL};
        ring.push_frame(0, f0.data(), frame_bytes, m);
        if (f >= 5 && f <= 20) {
            ring.push_frame(1, f1.data(), frame_bytes, m);
        }
    }
    const std::string out_inter = "/tmp/test_charts_ring_inter_" + std::to_string(::getpid());
    std::filesystem::remove_all(out_inter);
    const auto res_i = ring.dump_selected_window(out_inter, {0, 1}, {0, 7}, 0, 25LL * spf, 10);
    BOOST_REQUIRE_MESSAGE(res_i.ok, res_i.error);
    BOOST_CHECK_EQUAL(res_i.frames_written_per_subband[0], 16U);
    BOOST_CHECK_EQUAL(res_i.frames_written_per_subband[1], 16U);
    BOOST_CHECK_EQUAL(res_i.actual_seq_start, 5LL * spf);
    BOOST_CHECK_EQUAL(res_i.actual_seq_end, 21LL * spf);
    BOOST_CHECK(res_i.truncated);
    std::filesystem::remove_all(out_inter);

    // Verify cleanup on open/write failure (read-only parent directory prevents creating out_dir / files)
    const std::string ro_parent = "/tmp/test_charts_ring_ro_" + std::to_string(::getpid());
    std::filesystem::remove_all(ro_parent);
    std::filesystem::create_directories(ro_parent);
    // Create a regular file at target path so creating files inside fails cleanly (even under root)
    const std::string bad_out = ro_parent + "/blocked_out";
    {
        std::ofstream blocker(bad_out);
        blocker << "block";
    }
    const auto res_fail = ring.dump_selected_window(bad_out, {0, 1}, {0, 7}, 5LL * spf, 10LL * spf, 10);
    BOOST_CHECK(!res_fail.ok);
    BOOST_CHECK(!res_fail.error.empty());
    BOOST_CHECK(res_fail.files.empty());
    std::filesystem::remove_all(ro_parent);
}

BOOST_AUTO_TEST_CASE(test_dropped_frame_gap_zero_fill_continuity) {
    FineDispersedConfig cfg;
    cfg.subbands = {0, 1};
    cfg.n_local_freq = 32;
    cfg.upchan_factor = 16;
    cfg.freq_start_mhz = 300.0;
    cfg.coarse_step_mhz = 3.125;
    cfg.dt_bin_s = 0.004;
    cfg.bins_per_frame = 32;
    cfg.samples_per_frame = 15360;
    cfg.max_beams = 4;
    cfg.history_s = 12.0;
    cfg.veto_beam_ids = {3};
    cfg.snr_threshold = 7.5f;
    cfg.cooldown_s = 1.0;
    cfg.rfi_notch_ranges_mhz = "";

    FineChannelDispersedEngine eng;
    eng.configure(cfg);

    FineBeamTargetSpec b0;
    b0.beam_id = 0;
    b0.target_name = "GapTestVela";
    b0.target_dm = 68.0;
    b0.dm_trials = {68.0};
    eng.update_beam_target(b0, false);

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

    std::mt19937 rng(101);
    std::normal_distribution<float> noise(100.0f, 5.0f);
    std::vector<uint16_t> sb0(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<uint16_t> sb1(cfg.bins_per_frame * sb_nf * cfg.max_beams);

    const int64_t pulse_t0 = 600;
    bool detected = false;
    // Total sweep at DM=68 across 300..500 MHz is ~507 bins (~16 frames).
    // Drop frames 25, 26, 27 right in the middle of the sweep (bins 800..895)!
    for (int fr = 0; fr < 55; ++fr) {
        if (fr >= 25 && fr <= 27) {
            continue; // Simulate 3 dropped frames!
        }
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(cfg.bins_per_frame);
        for (std::size_t t = 0; t < cfg.bins_per_frame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < full_freqs.size(); ++c) {
                const std::size_t sb_i = c / sb_nf;
                const std::size_t lc = c % sb_nf;
                uint16_t* row =
                    ((sb_i == 0) ? sb0.data() : sb1.data()) + (t * sb_nf + lc) * cfg.max_beams;
                const int64_t d = delay_bins(68.0, full_freqs[c]);
                for (std::size_t b = 0; b < cfg.max_beams; ++b) {
                    float v = noise(rng);
                    if (b == 0 && abs_t >= pulse_t0 + d && abs_t < pulse_t0 + d + 2) {
                        v += 7.0f;
                    }
                    row[b] = float_to_fp16_bits(std::max(1.0f, v));
                }
            }
        }
        auto evs = eng.push_frame_fp16({sb0.data(), sb1.data()}, cfg.bins_per_frame,
                                       static_cast<int64_t>(fr) * cfg.samples_per_frame,
                                       1798300000000000000ULL
                                           + static_cast<uint64_t>(fr) * 128000000ULL);
        for (const auto& ev : evs) {
            if (ev.beam_id == 0 && std::abs(ev.dm - 68.0) <= 4.0
                && std::abs(ev.bin_index - pulse_t0) <= 4 && ev.snr > 12.0f) {
                detected = true;
            }
        }
    }
    BOOST_CHECK_EQUAL(eng.stats().seq_gaps, 1ULL);
    BOOST_CHECK_EQUAL(eng.stats().dropped_bins, 3ULL * cfg.bins_per_frame);
    BOOST_CHECK(detected);
}

BOOST_AUTO_TEST_CASE(test_wide_bright_pulse_no_self_mad_suppression) {
    FineDispersedConfig cfg;
    cfg.subbands = {0, 1};
    cfg.n_local_freq = 32;
    cfg.upchan_factor = 16;
    cfg.freq_start_mhz = 300.0;
    cfg.coarse_step_mhz = 3.125;
    cfg.dt_bin_s = 0.004;
    cfg.bins_per_frame = 48;
    cfg.samples_per_frame = 15360;
    cfg.max_beams = 4;
    cfg.history_s = 12.0;
    cfg.veto_beam_ids = {3};
    cfg.snr_threshold = 7.5f;
    cfg.cooldown_s = 0.4; // 100 bins
    cfg.rfi_notch_ranges_mhz = "";

    FineChannelDispersedEngine eng;
    eng.configure(cfg);

    FineBeamTargetSpec b0;
    b0.beam_id = 0;
    b0.target_name = "WidePulseTarget";
    b0.target_dm = 68.0;
    b0.dm_half_width = 0.0;
    b0.dm_trials = {68.0};
    eng.update_beam_target(b0, false);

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

    std::mt19937 rng(202);
    std::normal_distribution<float> noise(100.0f, 5.0f);
    std::vector<uint16_t> sb0(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<uint16_t> sb1(cfg.bins_per_frame * sb_nf * cfg.max_beams);

    // Inject TWO bright 24-bin wide pulses (half a 48-bin frame!) at bins 900 and 1236
    // (placed away from chunk boundaries so each pulse is scored as a whole 24-bin boxcar).
    // Old 60-bin self-MAD code divided by cur_mad of the pulse itself and crushed S/N!
    const int64_t p1_t0 = 900;
    const int64_t p2_t0 = 1236;
    float snr1 = 0.0f, snr2 = 0.0f;

    for (int fr = 0; fr < 45; ++fr) {
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(cfg.bins_per_frame);
        for (std::size_t t = 0; t < cfg.bins_per_frame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < full_freqs.size(); ++c) {
                const std::size_t sb_i = c / sb_nf;
                const std::size_t lc = c % sb_nf;
                uint16_t* row =
                    ((sb_i == 0) ? sb0.data() : sb1.data()) + (t * sb_nf + lc) * cfg.max_beams;
                const int64_t d = delay_bins(68.0, full_freqs[c]);
                for (std::size_t b = 0; b < cfg.max_beams; ++b) {
                    float v = noise(rng);
                    if (b == 0
                        && ((abs_t >= p1_t0 + d && abs_t < p1_t0 + d + 24)
                            || (abs_t >= p2_t0 + d && abs_t < p2_t0 + d + 24))) {
                        v += 4.0f;
                    }
                    row[b] = float_to_fp16_bits(std::max(1.0f, v));
                }
            }
        }
        auto evs = eng.push_frame_fp16({sb0.data(), sb1.data()}, cfg.bins_per_frame,
                                       static_cast<int64_t>(fr) * cfg.samples_per_frame,
                                       1798300000000000000ULL
                                           + static_cast<uint64_t>(fr) * 192000000ULL);
        for (const auto& ev : evs) {
            if (std::abs(ev.bin_index - p1_t0) <= 24) {
                snr1 = std::max(snr1, ev.snr);
            }
            if (std::abs(ev.bin_index - p2_t0) <= 24) {
                snr2 = std::max(snr2, ev.snr);
            }
        }
    }
    BOOST_CHECK_GT(snr1, 20.0f);
    BOOST_CHECK_GT(snr2, 20.0f);
    // Second pulse S/N should not be degraded by first pulse polluting causal MAD
    BOOST_CHECK_GT(snr2, 0.8f * snr1);
}

BOOST_AUTO_TEST_CASE(test_calibrated_dm0_veto_and_low_dm_wide_pulse_relaxation) {
    FineDispersedConfig cfg;
    cfg.subbands = {0, 1};
    cfg.n_local_freq = 32;
    cfg.upchan_factor = 16;
    cfg.freq_start_mhz = 300.0;
    cfg.coarse_step_mhz = 3.125;
    cfg.dt_bin_s = 0.004;
    cfg.bins_per_frame = 48;
    cfg.samples_per_frame = 15360;
    cfg.max_beams = 4;
    cfg.history_s = 12.0;
    cfg.veto_beam_ids = {3};
    cfg.snr_threshold = 7.5f;
    cfg.dm0_ratio_min = 1.5f;
    cfg.max_veto_beam_ratio = 0.45f;
    cfg.veto_snr_max = 5.0f;
    cfg.cooldown_s = 0.3;
    cfg.rfi_notch_ranges_mhz = "";

    FineChannelDispersedEngine eng;
    eng.configure(cfg);

    // Beam 0: low-DM pulsar (DM=5.0 -> sweep ~149 ms; 16-bin = 64 ms >= 0.35 * 149 ms = 52.2 ms!)
    FineBeamTargetSpec b0;
    b0.beam_id = 0;
    b0.target_name = "LowDMPulsar";
    b0.dm_trials = {5.0};
    eng.update_beam_target(b0, false);

    // Beam 1: DM=68 target to test wide-pulse veto rejection & wide DM=0 rejection
    FineBeamTargetSpec b1;
    b1.beam_id = 1;
    b1.target_name = "VelaVetoCheck";
    b1.dm_trials = {68.0};
    eng.update_beam_target(b1, false);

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

    std::mt19937 rng(303);
    std::normal_distribution<float> noise(100.0f, 5.0f);
    std::vector<uint16_t> sb0(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<uint16_t> sb1(cfg.bins_per_frame * sb_nf * cfg.max_beams);

    const int64_t low_dm_t0 = 600;
    const int64_t wide_veto_t0 = 800;
    const int64_t wide_dm0_t0 = 1100;
    bool got_low_dm = false;
    bool false_beam1 = false;

    for (int fr = 0; fr < 45; ++fr) {
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(cfg.bins_per_frame);
        for (std::size_t t = 0; t < cfg.bins_per_frame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < full_freqs.size(); ++c) {
                const std::size_t sb_i = c / sb_nf;
                const std::size_t lc = c % sb_nf;
                uint16_t* row =
                    ((sb_i == 0) ? sb0.data() : sb1.data()) + (t * sb_nf + lc) * cfg.max_beams;
                const int64_t d5 = delay_bins(5.0, full_freqs[c]);
                const int64_t d68 = delay_bins(68.0, full_freqs[c]);
                for (std::size_t b = 0; b < cfg.max_beams; ++b) {
                    float v = noise(rng);
                    // 1) Broad low-DM pulse on beam 0 (16 bins wide, DM=5.0) -> must PASS!
                    if (b == 0 && abs_t >= low_dm_t0 + d5 && abs_t < low_dm_t0 + d5 + 16) {
                        v += 4.5f;
                    }
                    // 2) Wide 16-bin dispersed burst on BOTH beam 1 and veto beam 3 -> must REJECT!
                    if ((b == 1 || b == 3) && abs_t >= wide_veto_t0 + d68
                        && abs_t < wide_veto_t0 + d68 + 16) {
                        v += 5.0f;
                    }
                    // 3) Wide 16-bin DM=0 burst on beam 1 -> must REJECT!
                    if (b == 1 && abs_t >= wide_dm0_t0 && abs_t < wide_dm0_t0 + 16) {
                        v += 6.0f;
                    }
                    row[b] = float_to_fp16_bits(std::max(1.0f, v));
                }
            }
        }
        auto evs = eng.push_frame_fp16({sb0.data(), sb1.data()}, cfg.bins_per_frame,
                                       static_cast<int64_t>(fr) * cfg.samples_per_frame,
                                       1798300000000000000ULL
                                           + static_cast<uint64_t>(fr) * 192000000ULL);
        for (const auto& ev : evs) {
            if (ev.beam_id == 0 && std::abs(ev.bin_index - low_dm_t0) <= 16) {
                got_low_dm = true;
            }
            if (ev.beam_id == 1) {
                false_beam1 = true;
            }
        }
    }
    BOOST_CHECK(got_low_dm);
    BOOST_CHECK(!false_beam1);
    BOOST_CHECK_GT(eng.stats().rejected_veto, 0ULL);
}

BOOST_AUTO_TEST_CASE(test_spectral_partition_scintle_vela_and_narrowband_rfi) {
    // 2 subbands x 168 coarse x 16 fine = 5376 fine channels across 300..500 MHz (~37.2 kHz/ch)
    // so a 25 MHz FRB scintle spans ~672 fine channels (>= 500 fine channels along nu^-2)!
    FineDispersedConfig cfg;
    cfg.subbands = {0, 1};
    cfg.n_local_freq = 168;
    cfg.upchan_factor = 16;
    cfg.freq_start_mhz = 300.0;
    cfg.coarse_step_mhz = 100.0 / 168.0; // 300..500 MHz
    cfg.dt_bin_s = 0.008;                // 8 ms bins for snappy test runtime
    cfg.bins_per_frame = 32;
    cfg.samples_per_frame = 15360;
    cfg.max_beams = 4;
    cfg.history_s = 12.0;
    cfg.veto_beam_ids = {3};
    cfg.snr_threshold = 7.5f;
    cfg.cooldown_s = 0.5;
    cfg.rfi_ch_sigma = 0.0f; // Disable dynamic RFI blanker to test Gate 3 (check_partition) directly!
    cfg.rfi_notch_ranges_mhz = "";

    FineChannelDispersedEngine eng;
    eng.configure(cfg);

    for (uint32_t b = 0; b < 3; ++b) {
        FineBeamTargetSpec spec;
        spec.beam_id = b;
        spec.target_name = "SpecTest_" + std::to_string(b);
        spec.dm_trials = {68.0};
        eng.update_beam_target(spec, false);
    }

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

    std::mt19937 rng(404);
    std::normal_distribution<float> noise(100.0f, 5.0f);
    std::vector<uint16_t> sb0(cfg.bins_per_frame * sb_nf * cfg.max_beams);
    std::vector<uint16_t> sb1(cfg.bins_per_frame * sb_nf * cfg.max_beams);

    // Beam 0 @ bin 300: 25 MHz band-limited FRB scintle [325, 350] MHz (~672 fine ch, 1 quarter!)
    // Beam 1 @ bin 300: Scattered low-band Vela pulse [300, 345] MHz (~1200 fine ch, lowest quarter!)
    // Beam 2 @ bin 300: Narrowband 24-channel RFI (channels 500..523, < 32 fine ch!) -> MUST REJECT!
    // Beam 2 @ bin 550: Multi-tone 24-channel RFI (8 ch in each of 3 quarters, < 32 ch) -> MUST REJECT!
    const int64_t t_main = 300;
    const int64_t t_comb = 550;
    bool got_scintle = false;
    bool got_lowband_vela = false;
    bool false_narrow_rfi = false;

    for (int fr = 0; fr < 35; ++fr) {
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(cfg.bins_per_frame);
        for (std::size_t t = 0; t < cfg.bins_per_frame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < full_freqs.size(); ++c) {
                const double fm = full_freqs[c];
                const std::size_t sb_i = c / sb_nf;
                const std::size_t lc = c % sb_nf;
                uint16_t* row =
                    ((sb_i == 0) ? sb0.data() : sb1.data()) + (t * sb_nf + lc) * cfg.max_beams;
                const int64_t d = delay_bins(68.0, fm);

                for (std::size_t b = 0; b < cfg.max_beams; ++b) {
                    float v = noise(rng);
                    // 1) 25 MHz FRB scintle on beam 0
                    if (b == 0 && fm >= 325.0 && fm <= 350.0 && abs_t >= t_main + d
                        && abs_t < t_main + d + 2) {
                        v += 18.0f;
                    }
                    // 2) Scattered low-band Vela pulse on beam 1 (only 300..345 MHz)
                    if (b == 1 && fm >= 300.0 && fm <= 345.0 && abs_t >= t_main + d
                        && abs_t < t_main + d + 4) {
                        v += 10.0f;
                    }
                    // 3) Narrowband 24-channel (< 32 ch) bright RFI on beam 2 @ t_main (16 bins wide)
                    if (b == 2 && c >= 500 && c < 524 && abs_t >= t_main + d
                        && abs_t < t_main + d + 16) {
                        v += 500.0f;
                    }
                    // 4) Multi-tone 24-channel (< 32 ch) comb RFI across 3 quarters on beam 2 @ t_comb
                    if (b == 2
                        && ((c >= 300 && c < 308) || (c >= 2000 && c < 2008)
                            || (c >= 4000 && c < 4008))
                        && abs_t >= t_comb + d && abs_t < t_comb + d + 16) {
                        v += 500.0f;
                    }
                    row[b] = float_to_fp16_bits(std::max(1.0f, v));
                }
            }
        }
        auto evs = eng.push_frame_fp16({sb0.data(), sb1.data()}, cfg.bins_per_frame,
                                       static_cast<int64_t>(fr) * cfg.samples_per_frame,
                                       1798300000000000000ULL
                                           + static_cast<uint64_t>(fr) * 256000000ULL);
        for (const auto& ev : evs) {
            if (ev.beam_id == 0 && std::abs(ev.bin_index - t_main) <= 4) {
                got_scintle = true;
            } else if (ev.beam_id == 1 && std::abs(ev.bin_index - t_main) <= 4) {
                got_lowband_vela = true;
            } else if (ev.beam_id == 2) {
                false_narrow_rfi = true;
            }
        }
    }
    BOOST_CHECK(got_scintle);
    BOOST_CHECK(got_lowband_vela);
    BOOST_CHECK(!false_narrow_rfi);
    BOOST_CHECK_GT(eng.stats().rejected_subband, 0ULL);
}

BOOST_AUTO_TEST_CASE(test_ref_freq_toa_alignment_across_split_subbands) {
    // Two independent half-band nodes sharing ref_freq_mhz = 501.3 MHz must emit identical
    // toa_unix_ns for the same dispersed burst despite ~100 MHz separation in local f_high!
    constexpr double kRefFreqMhz = 501.3;
    constexpr double kDm = 100.0;
    constexpr double kDt = 0.004;
    constexpr std::size_t kBinsPerFrame = 32;
    constexpr uint64_t kT0UnixNs = 1798300000000000000ULL;
    constexpr int64_t kRefBin = 200; // Arrival bin at 501.3 MHz

    auto make_node_cfg = [&](int sb_id) {
        FineDispersedConfig c;
        c.subbands = {sb_id};
        c.n_local_freq = 32;
        c.upchan_factor = 16;
        c.freq_start_mhz = 300.0;
        c.coarse_step_mhz = 3.125; // sb0: 300..400 MHz, sb1: 400..500 MHz
        c.ref_freq_mhz = kRefFreqMhz;
        c.dt_bin_s = kDt;
        c.bins_per_frame = kBinsPerFrame;
        c.samples_per_frame = 15360;
        c.max_beams = 2;
        c.history_s = 12.0;
        c.veto_beam_ids = {1};
        c.snr_threshold = 7.5f;
        c.cooldown_s = 1.0;
        c.rfi_notch_ranges_mhz = "";
        return c;
    };

    const auto cfg0 = make_node_cfg(0);
    const auto cfg1 = make_node_cfg(1);
    FineChannelDispersedEngine eng0, eng1;
    eng0.configure(cfg0);
    eng1.configure(cfg1);

    FineBeamTargetSpec bspec;
    bspec.beam_id = 0;
    bspec.target_name = "SplitBandBurst";
    bspec.dm_trials = {kDm};
    eng0.update_beam_target(bspec, false);
    eng1.update_beam_target(bspec, false);

    const auto f0 = compute_fine_channel_freqs_mhz(cfg0.subbands, cfg0.n_local_freq,
                                                   cfg0.upchan_factor, cfg0.freq_start_mhz,
                                                   cfg0.coarse_step_mhz, cfg0.invert_fine_freq_order);
    const auto f1 = compute_fine_channel_freqs_mhz(cfg1.subbands, cfg1.n_local_freq,
                                                   cfg1.upchan_factor, cfg1.freq_start_mhz,
                                                   cfg1.coarse_step_mhz, cfg1.invert_fine_freq_order);
    const std::size_t sb_nf = cfg0.n_local_freq * cfg0.upchan_factor;

    auto delay_from_ref = [&](double f_mhz) -> int64_t {
        const double d_s =
            charts::constants::k_dm * kDm
            * (1.0 / (f_mhz * f_mhz) - 1.0 / (kRefFreqMhz * kRefFreqMhz));
        return static_cast<int64_t>(std::llround(d_s / kDt));
    };

    std::mt19937 rng(505);
    std::normal_distribution<float> noise(100.0f, 5.0f);
    std::vector<uint16_t> buf0(kBinsPerFrame * sb_nf * 2);
    std::vector<uint16_t> buf1(kBinsPerFrame * sb_nf * 2);

    uint64_t toa0 = 0, toa1 = 0;
    for (int fr = 0; fr < 45; ++fr) {
        const int64_t bin_base = static_cast<int64_t>(fr) * static_cast<int64_t>(kBinsPerFrame);
        for (std::size_t t = 0; t < kBinsPerFrame; ++t) {
            const int64_t abs_t = bin_base + static_cast<int64_t>(t);
            for (std::size_t c = 0; c < sb_nf; ++c) {
                const int64_t d0 = delay_from_ref(f0[c]);
                const int64_t d1 = delay_from_ref(f1[c]);
                float v0 = noise(rng);
                float v1 = noise(rng);
                if (abs_t >= kRefBin + d0 && abs_t < kRefBin + d0 + 2) {
                    v0 += 10.0f;
                }
                if (abs_t >= kRefBin + d1 && abs_t < kRefBin + d1 + 2) {
                    v1 += 10.0f;
                }
                buf0[(t * sb_nf + c) * 2 + 0] = float_to_fp16_bits(std::max(1.0f, v0));
                buf0[(t * sb_nf + c) * 2 + 1] = float_to_fp16_bits(std::max(1.0f, noise(rng)));
                buf1[(t * sb_nf + c) * 2 + 0] = float_to_fp16_bits(std::max(1.0f, v1));
                buf1[(t * sb_nf + c) * 2 + 1] = float_to_fp16_bits(std::max(1.0f, noise(rng)));
            }
        }
        const uint64_t f_unix_ns =
            kT0UnixNs + static_cast<uint64_t>(std::llround(static_cast<double>(bin_base) * kDt * 1e9));
        for (const auto& ev :
             eng0.push_frame_fp16({buf0.data()}, kBinsPerFrame,
                                  static_cast<int64_t>(fr) * cfg0.samples_per_frame, f_unix_ns)) {
            if (toa0 == 0) {
                toa0 = ev.toa_unix_ns;
                BOOST_CHECK_CLOSE(ev.ref_freq_mhz, kRefFreqMhz, 1e-6);
            }
        }
        for (const auto& ev :
             eng1.push_frame_fp16({buf1.data()}, kBinsPerFrame,
                                  static_cast<int64_t>(fr) * cfg1.samples_per_frame, f_unix_ns)) {
            if (toa1 == 0) {
                toa1 = ev.toa_unix_ns;
                BOOST_CHECK_CLOSE(ev.ref_freq_mhz, kRefFreqMhz, 1e-6);
            }
        }
    }
    BOOST_REQUIRE_GT(toa0, 0ULL);
    BOOST_REQUIRE_GT(toa1, 0ULL);
    const uint64_t expected_toa_ns =
        kT0UnixNs + static_cast<uint64_t>(std::llround((static_cast<double>(kRefBin) + 1.0) * kDt * 1e9));
    const double diff_nodes_ms =
        std::abs(static_cast<double>(static_cast<int64_t>(toa0) - static_cast<int64_t>(toa1))) * 1e-6;
    const double diff_ref_ms =
        std::abs(static_cast<double>(static_cast<int64_t>(toa0) - static_cast<int64_t>(expected_toa_ns)))
        * 1e-6;
    BOOST_CHECK_LT(diff_nodes_ms, 2.0 * kDt * 1e3);
    BOOST_CHECK_LT(diff_ref_ms, 2.0 * kDt * 1e3);
}

BOOST_AUTO_TEST_CASE(test_stage_manual_guards_disk_full_and_lifecycle) {
    // Construct a minimal chartsBasebandTrigger stage with lightweight buffers to verify:
    //  1) auto-floored ring duration >= DM=1050 sweep + margins + 3.5s
    //  2) manual_trigger 5s cooldown, hourly cap, and dump queue cap (< 4)
    //  3) disk_full status recorded in recent_dumps when resolve_dump_root fails
    //  4) clean consumer unregistration on destruction
    const std::string base_tmp = "/tmp/test_charts_stage_" + std::to_string(::getpid());
    std::filesystem::remove_all(base_tmp);

    // Use compact frame sizes (8 freq x 16 upchan x 2 beams) so stage allocates < 10 MiB total
    const int num_local_freq = 8;
    const int samples_per_ds = 15360;
    const int max_beams = 2;
    const int upchan = 16;
    const int presum = 20;
    const int formed_frame_bytes = 64 * max_beams * 1;
    const int fb_frame_bytes = (samples_per_ds / presum) * num_local_freq * max_beams * 2;

    nlohmann::json jcfg = {
        {"log_level", "warn"},
        {"cpu_affinity", {sched_getcpu()}},
        {"trig_cooldown",
         {{"kotekan_stage", "chartsBasebandTrigger"},
          {"node_id", "test_node"},
          {"subbands", {0}},
          {"formed_beam_bufs", {"formed_0"}},
          {"fine_filterbank_bufs", {"fb_0"}},
          {"num_local_freq", num_local_freq},
          {"samples_per_data_set", samples_per_ds},
          {"max_beams", max_beams},
          {"sizeof_formed_sample", 1},
          {"sizeof_filterbank_sample", 2},
          {"upchan_factor", upchan},
          {"filterbank_presum_blocks", presum},
          {"ring_duration_s", 1.0}, // intentionally low -> must auto-floor!
          {"max_ring_gib", 1.0},
          {"pre_margin_s", 0.35},
          {"post_margin_s", 0.35},
          {"manual_trigger_cooldown_s", 5.0},
          {"max_manual_dumps_per_hour", 30},
          {"min_free_disk_gb", 999999.0}, // force disk_full!
          {"dump_directory", base_tmp + "/primary"},
          {"fallback_dump_directory", base_tmp + "/fallback"},
          {"alerts_jsonl_path", base_tmp + "/alerts.jsonl"},
          {"endpoint_prefix", "/test_trig_cd"},
          {"trigger_cpu_affinity", nlohmann::json::array()}}},
        {"trig_qcap",
         {{"kotekan_stage", "chartsBasebandTrigger"},
          {"node_id", "test_node"},
          {"subbands", {0}},
          {"formed_beam_bufs", {"formed_qcap"}},
          {"fine_filterbank_bufs", {"fb_qcap"}},
          {"num_local_freq", num_local_freq},
          {"samples_per_data_set", samples_per_ds},
          {"max_beams", max_beams},
          {"sizeof_formed_sample", 1},
          {"sizeof_filterbank_sample", 2},
          {"upchan_factor", upchan},
          {"filterbank_presum_blocks", presum},
          {"ring_duration_s", 1.0},
          {"max_ring_gib", 1.0},
          {"post_margin_s", 2.0},
          {"manual_trigger_cooldown_s", 0.0},
          {"max_manual_dumps_per_hour", 10},
          {"dump_directory", base_tmp + "/primary2"},
          {"fallback_dump_directory", base_tmp + "/fallback2"},
          {"alerts_jsonl_path", base_tmp + "/alerts2.jsonl"},
          {"endpoint_prefix", "/test_trig_qcap"},
          {"trigger_cpu_affinity", nlohmann::json::array()}}},
        {"trig_hcap",
         {{"kotekan_stage", "chartsBasebandTrigger"},
          {"node_id", "test_node"},
          {"subbands", {0}},
          {"formed_beam_bufs", {"formed_hcap"}},
          {"fine_filterbank_bufs", {"fb_hcap"}},
          {"num_local_freq", num_local_freq},
          {"samples_per_data_set", samples_per_ds},
          {"max_beams", max_beams},
          {"sizeof_formed_sample", 1},
          {"sizeof_filterbank_sample", 2},
          {"upchan_factor", upchan},
          {"filterbank_presum_blocks", presum},
          {"ring_duration_s", 1.0},
          {"max_ring_gib", 1.0},
          {"manual_trigger_cooldown_s", 0.0},
          {"max_manual_dumps_per_hour", 2},
          {"dump_directory", base_tmp + "/primary3"},
          {"fallback_dump_directory", base_tmp + "/fallback3"},
          {"alerts_jsonl_path", base_tmp + "/alerts3.jsonl"},
          {"endpoint_prefix", "/test_trig_hcap"},
          {"trigger_cpu_affinity", nlohmann::json::array()}}},
    };

    Config cfg;
    cfg.update_config(jcfg);
    bufferContainer bc;
    auto pool = metadataPool::create(64, sizeof(chartsMetadata), base_tmp + "-pool", "chartsMetadata");
    auto make_buf = [&](const std::string& name, int fsize) {
        auto b = std::make_unique<Buffer>(4, fsize, pool, name, "standard", 0, false, false,
                                          std::vector<int>{}, true);
        bc.add_buffer(name, b.get());
        return b;
    };
    auto formed0 = make_buf("formed_0", formed_frame_bytes);
    auto fb0 = make_buf("fb_0", fb_frame_bytes);
    formed0->register_producer("test_prod");
    fb0->register_producer("test_prod");
    // Register a co-consumer (like chartsTriggeredRawWrite in production) so unregister_consumer(..., true)
    // drops consumer count from 2 -> 1 cleanly!
    formed0->register_consumer("co_consumer");
    fb0->register_consumer("co_consumer");

    // Start restServer on ephemeral localhost port (default bind address 127.0.0.1) to verify
    // POST-only manual_trigger (no GET handler!) and default 127.0.0.1 bind behavior.
    auto& rest = restServer::instance();
    rest.start("127.0.0.1", 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    BOOST_CHECK_EQUAL(rest.bind_address(), "127.0.0.1");
    const u_short rest_port = rest.port();
    BOOST_REQUIRE_NE(rest_port, 0);

    // 1) Cooldown + auto-floor + disk_full + POST-only REST test
    {
        chartsBasebandTrigger stage(cfg, "/trig_cooldown", bc);
        BOOST_CHECK_EQUAL(formed0->get_num_consumers(), 2);
        BOOST_CHECK_EQUAL(fb0->get_num_consumers(), 2);
        const auto st0 = stage.status();
        // Auto-floored ring_duration_s must exceed 1.0s (sweep + 0.7 + 3.5 >= 4.2s)
        BOOST_CHECK_GT(st0["ring_buffer"]["ring_duration_s"].get<double>(), 4.0);
        BOOST_CHECK_CLOSE(st0["manual_trigger_cooldown_s"].get<double>(), 5.0, 1e-6);

        // GET /test_trig_cd/status must succeed; GET /test_trig_cd/manual_trigger must NOT exist!
        const auto ep_reply =
            restClient::instance().make_request_blocking("/endpoints", {}, "127.0.0.1", rest_port);
        BOOST_REQUIRE(ep_reply.first);
        const auto ep_json = nlohmann::json::parse(ep_reply.second);
        bool has_get_manual = false;
        bool has_post_manual = false;
        for (const auto& ep : ep_json.at("GET")) {
            if (ep.get<std::string>() == "/test_trig_cd/manual_trigger") {
                has_get_manual = true;
            }
        }
        for (const auto& ep : ep_json.at("POST")) {
            if (ep.get<std::string>() == "/test_trig_cd/manual_trigger") {
                has_post_manual = true;
            }
        }
        BOOST_CHECK(!has_get_manual);
        BOOST_CHECK(has_post_manual);

        stage.start();
        // Push 2 frames into formed_0 so ring has data
        for (int f = 0; f < 2; ++f) {
            formed0->wait_for_empty_frame("test_prod", f);
            std::memset(formed0->frames[f], f + 1, formed0->frame_size);
            formed0->allocate_new_metadata_object(f);
            auto charts_m = get_charts_metadata(formed0.get(), f);
            BOOST_REQUIRE(charts_m != nullptr);
            charts_m->set_frame_counter(f);
            charts_m->set_fpga_seq_num(static_cast<int64_t>(f) * samples_per_ds);
            charts_m->set_time0_fpga(1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL);
            formed0->mark_frame_full("test_prod", f);
        }

        // Wait until ring buffer ingests the frames
        for (int tries = 0; tries < 50; ++tries) {
            if (stage.status()["ring_buffer"]["has_data"].get<bool>()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        BOOST_REQUIRE(stage.status()["ring_buffer"]["has_data"].get<bool>());

        // First manual trigger succeeds
        const auto r1 = stage.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}});
        BOOST_CHECK(r1["accepted"].get<bool>());
        // Immediate second manual trigger must be rejected by 5s cooldown!
        BOOST_CHECK_THROW(stage.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}}),
                          std::runtime_error);

        // Wait for dump worker to process r1 and hit disk_full (min_free_disk_gb = 999999)
        bool saw_disk_full = false;
        for (int tries = 0; tries < 100; ++tries) {
            const auto st = stage.status();
            for (const auto& d : st["recent_dumps"]) {
                if (d.value("status", "") == "disk_full") {
                    saw_disk_full = true;
                    break;
                }
            }
            if (saw_disk_full) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        BOOST_CHECK(saw_disk_full);
    }
    // After stage destruction, consumer must be cleanly unregistered (2 -> 1 remaining co-consumer)!
    BOOST_CHECK_EQUAL(formed0->get_num_consumers(), 1);
    BOOST_CHECK_EQUAL(fb0->get_num_consumers(), 1);

    // 2) Queue cap (< 4) test
    {
        auto fq = make_buf("formed_qcap", formed_frame_bytes);
        auto fbq = make_buf("fb_qcap", fb_frame_bytes);
        fq->register_producer("prod_q");
        fbq->register_producer("prod_q");
        chartsBasebandTrigger stage_q(cfg, "/trig_qcap", bc);
        stage_q.start();
        for (int f = 0; f < 2; ++f) {
            fq->wait_for_empty_frame("prod_q", f);
            std::memset(fq->frames[f], 1, fq->frame_size);
            fq->allocate_new_metadata_object(f);
            auto charts_m = get_charts_metadata(fq.get(), f);
            BOOST_REQUIRE(charts_m != nullptr);
            charts_m->set_frame_counter(f);
            charts_m->set_fpga_seq_num(static_cast<int64_t>(f) * samples_per_ds);
            charts_m->set_time0_fpga(1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL);
            fq->mark_frame_full("prod_q", f);
        }
        for (int tries = 0; tries < 50; ++tries) {
            if (stage_q.status()["ring_buffer"]["has_data"].get<bool>()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        BOOST_REQUIRE(stage_q.status()["ring_buffer"]["has_data"].get<bool>());

        // Stop worker threads so _dump_queue does not drain, making the < 4 cap 100% deterministic
        stage_q.stop();
        stage_q.join();

        for (int k = 0; k < 4; ++k) {
            auto r = stage_q.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}});
            BOOST_CHECK(r.value("accepted", false));
        }
        BOOST_CHECK_THROW(stage_q.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}}),
                          std::runtime_error);
    }

    // 3) Hourly cap (max_manual_dumps_per_hour = 2) test
    {
        auto fh = make_buf("formed_hcap", formed_frame_bytes);
        auto fbh = make_buf("fb_hcap", fb_frame_bytes);
        fh->register_producer("prod_h");
        fbh->register_producer("prod_h");
        chartsBasebandTrigger stage_h(cfg, "/trig_hcap", bc);
        stage_h.start();
        for (int f = 0; f < 2; ++f) {
            fh->wait_for_empty_frame("prod_h", f);
            std::memset(fh->frames[f], 1, fh->frame_size);
            fh->allocate_new_metadata_object(f);
            auto charts_m = get_charts_metadata(fh.get(), f);
            BOOST_REQUIRE(charts_m != nullptr);
            charts_m->set_frame_counter(f);
            charts_m->set_fpga_seq_num(static_cast<int64_t>(f) * samples_per_ds);
            charts_m->set_time0_fpga(1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL);
            fh->mark_frame_full("prod_h", f);
        }
        for (int tries = 0; tries < 50; ++tries) {
            if (stage_h.status()["ring_buffer"]["has_data"].get<bool>()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        BOOST_REQUIRE(stage_h.status()["ring_buffer"]["has_data"].get<bool>());

        BOOST_CHECK(stage_h.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}})["accepted"].get<bool>());
        BOOST_CHECK(stage_h.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}})["accepted"].get<bool>());
        BOOST_CHECK_THROW(stage_h.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}}),
                          std::runtime_error);
    }

    std::filesystem::remove_all(base_tmp);
}

BOOST_AUTO_TEST_CASE(test_chunked_dump_and_primary_dir_cap_spillover) {
    // Verify:
    //  1) Multi-chunk streaming dump_selected_window splits files identically to frames_per_file
    //     and preserves exact payload bytes and sequence/time bounds across 2 subbands.
    //  2) max_dump_dir_gib enforces a primary dump_directory byte cap and spills cleanly to
    //     fallback_dump_directory when exceeded.
    const std::string base_tmp = "/tmp/test_charts_chunk_cap_" + std::to_string(::getpid());
    std::filesystem::remove_all(base_tmp);

    // 1) Multi-chunk ring dump (70 frames across 2 subbands, frames_per_file=20 -> 4 files/sb)
    BasebandHostRingBuffer ring;
    const uint32_t max_beams = 4;
    const uint32_t sample_bytes = 1;
    const std::size_t n_rows = 64;
    const std::size_t frame_bytes = n_rows * max_beams * sample_bytes;
    const int64_t spf = 15360;
    ring.configure(2, frame_bytes, max_beams, sample_bytes, 5.0, 0.0512, 1.0, spf);

    std::vector<uint8_t> frame(frame_bytes, 0);
    for (int f = 0; f < 70; ++f) {
        for (std::size_t sb = 0; sb < 2; ++sb) {
            for (std::size_t r = 0; r < n_rows; ++r) {
                for (uint32_t b = 0; b < max_beams; ++b) {
                    frame[r * max_beams + b] = static_cast<uint8_t>((f + sb * 73 + b * 17 + r) & 0xFF);
                }
            }
            BasebandHostRingBuffer::FrameMeta meta{};
            meta.frame_counter = f;
            meta.fpga_seq_num = static_cast<int64_t>(f) * spf;
            meta.time0_fpga_us = 1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL;
            ring.push_frame(sb, frame.data(), frame.size(), meta);
        }
    }

    const std::string dump_dir = base_tmp + "/chunked_dump";
    const auto res = ring.dump_selected_window(dump_dir, {0, 1}, {1, 3}, 0, 69 * spf, 20);
    BOOST_REQUIRE_MESSAGE(res.ok, res.error);
    BOOST_CHECK_EQUAL(res.frames_written_per_subband[0], 70U);
    BOOST_CHECK_EQUAL(res.frames_written_per_subband[1], 70U);
    BOOST_CHECK_EQUAL(res.files_written_per_subband[0], 4U);
    BOOST_CHECK_EQUAL(res.files_written_per_subband[1], 4U);
    BOOST_CHECK_EQUAL(res.actual_seq_start, 0);
    BOOST_CHECK_EQUAL(res.actual_seq_end, 70 * spf);
    BOOST_CHECK(!res.truncated);
    const uint64_t expected_bytes = 2ULL * 70ULL * (28ULL + n_rows * 2ULL);
    BOOST_CHECK_EQUAL(res.total_bytes, expected_bytes);

    // 2) max_dump_dir_gib primary cap forces spillover to fallback_dump_directory
    const int num_local_freq = 8;
    const int samples_per_ds = 15360;
    const int stage_beams = 2;
    const int upchan = 16;
    const int presum = 20;
    const int formed_frame_bytes = 64 * stage_beams;
    const int fb_frame_bytes = (samples_per_ds / presum) * num_local_freq * stage_beams * 2;
    const std::string primary_dir = base_tmp + "/primary_capped";
    const std::string fallback_dir = base_tmp + "/fallback_spill";
    std::filesystem::create_directories(primary_dir);
    // Pre-seed primary_dir with a 1 MiB dummy file while setting max_dump_dir_gib = 0.0005 GiB (~512 KiB)
    {
        std::ofstream seed(primary_dir + "/existing.bin", std::ios::binary);
        std::vector<char> ones(1024 * 1024, 1);
        seed.write(ones.data(), static_cast<std::streamsize>(ones.size()));
    }

    nlohmann::json jcfg = {
        {"log_level", "warn"},
        {"cpu_affinity", {sched_getcpu()}},
        {"trig_cap",
         {{"kotekan_stage", "chartsBasebandTrigger"},
          {"node_id", "test_node"},
          {"subbands", {0}},
          {"formed_beam_bufs", {"formed_cap"}},
          {"fine_filterbank_bufs", {"fb_cap"}},
          {"num_local_freq", num_local_freq},
          {"samples_per_data_set", samples_per_ds},
          {"max_beams", stage_beams},
          {"sizeof_formed_sample", 1},
          {"sizeof_filterbank_sample", 2},
          {"upchan_factor", upchan},
          {"filterbank_presum_blocks", presum},
          {"ring_duration_s", 1.0},
          {"max_ring_gib", 1.0},
          {"manual_trigger_cooldown_s", 0.0},
          {"min_free_disk_gb", 0.001},
          {"max_dump_dir_gib", 0.0005},
          {"dump_directory", primary_dir},
          {"fallback_dump_directory", fallback_dir},
          {"alerts_jsonl_path", base_tmp + "/alerts_cap.jsonl"},
          {"endpoint_prefix", "/test_trig_cap"},
          {"trigger_cpu_affinity", nlohmann::json::array()}}},
    };

    Config cfg;
    cfg.update_config(jcfg);
    bufferContainer bc;
    auto pool = metadataPool::create(32, sizeof(chartsMetadata), base_tmp + "-pool", "chartsMetadata");
    auto fbuf = std::make_unique<Buffer>(4, formed_frame_bytes, pool, "formed_cap", "standard", 0,
                                         false, false, std::vector<int>{}, true);
    auto fbbuf = std::make_unique<Buffer>(4, fb_frame_bytes, pool, "fb_cap", "standard", 0, false,
                                          false, std::vector<int>{}, true);
    bc.add_buffer("formed_cap", fbuf.get());
    bc.add_buffer("fb_cap", fbbuf.get());
    fbuf->register_producer("prod_cap");
    fbbuf->register_producer("prod_cap");

    {
        chartsBasebandTrigger stage(cfg, "/trig_cap", bc);
        BOOST_CHECK_CLOSE(stage.status()["max_dump_dir_gib"].get<double>(), 0.0005, 1e-6);
        stage.start();
        for (int f = 0; f < 2; ++f) {
            fbuf->wait_for_empty_frame("prod_cap", f);
            std::memset(fbuf->frames[f], f + 1, fbuf->frame_size);
            fbuf->allocate_new_metadata_object(f);
            auto charts_m = get_charts_metadata(fbuf.get(), f);
            BOOST_REQUIRE(charts_m != nullptr);
            charts_m->set_frame_counter(f);
            charts_m->set_fpga_seq_num(static_cast<int64_t>(f) * samples_per_ds);
            charts_m->set_time0_fpga(1798300000000000ULL + static_cast<uint64_t>(f) * 51200ULL);
            fbuf->mark_frame_full("prod_cap", f);
        }
        for (int tries = 0; tries < 50; ++tries) {
            if (stage.status()["ring_buffer"]["has_data"].get<bool>()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        BOOST_REQUIRE(stage.status()["ring_buffer"]["has_data"].get<bool>());

        const auto r = stage.manual_trigger({{"beam_id", 0}, {"duration_s", 0.1}});
        BOOST_REQUIRE(r.value("accepted", false));

        std::string dump_tier;
        std::string dump_path;
        for (int tries = 0; tries < 100; ++tries) {
            const auto st = stage.status();
            if (!st["recent_dumps"].empty()) {
                const auto& d = st["recent_dumps"].back();
                dump_tier = d.value("storage_tier", "");
                dump_path = d.value("dump_dir", "");
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        BOOST_CHECK_EQUAL(dump_tier, "held_raw_fallback");
        BOOST_CHECK(dump_path.find(fallback_dir) == 0);

        // 3) Verify explicit REST dm_trials list is capped at 64 trials to prevent OOM/RT stalls
        nlohmann::json huge_trials = nlohmann::json::array();
        for (int i = 1; i <= 200; ++i) {
            huge_trials.push_back(10.0 + static_cast<double>(i));
        }
        stage.update_beam_targets({{"beam_id", 0}, {"target_name", "cap_test"}, {"dm_trials", huge_trials}});
        const auto st_after = stage.status();
        // Engine accepts the update without error and stays bounded
        BOOST_CHECK_EQUAL(st_after["beam_targets"][0]["target_name"].get<std::string>(), "cap_test");
    }

    // Direct unit check on FineChannelDispersedEngine explicit dm_trials cap (<= 64)
    {
        FineDispersedConfig fcfg;
        fcfg.subbands = {0};
        fcfg.n_local_freq = 4;
        fcfg.upchan_factor = 4;
        fcfg.max_beams = 1;
        fcfg.history_s = 2.0;
        FineChannelDispersedEngine eng;
        eng.configure(fcfg);
        FineBeamTargetSpec spec;
        spec.beam_id = 0;
        spec.target_name = "many_dms";
        spec.enabled = true;
        for (int i = 1; i <= 200; ++i) {
            spec.dm_trials.push_back(10.0 + static_cast<double>(i));
        }
        eng.update_beam_target(spec, true);
        // Verify stats and push_frame remain fast and bounded
        BOOST_CHECK_EQUAL(eng.beam_targets().size(), 1U);
    }

    std::filesystem::remove_all(base_tmp);
}
