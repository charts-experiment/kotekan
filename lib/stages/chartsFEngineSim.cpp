#include "chartsFEngineSim.hpp"

#include "StageFactory.hpp"
#include "chartsConstants.hpp"
#include "chartsMetadata.hpp"
#include "chordMetadata.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <unistd.h>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(chartsFEngineSim);

namespace {
constexpr double C_LIGHT = kotekan::charts::constants::speed_of_light_m_per_s;
constexpr double PI = 3.14159265358979323846;
constexpr double K_DM = kotekan::charts::constants::k_dm;

struct TargetInfo {
    const char* name;
    double ra_deg;
    double dec_deg;
    double nominal_amp;
    double dm;
    double drift_dl;
    double drift_dm;
    bool is_frb;
};

const TargetInfo* lookup_target(const std::string& scenario_name) {
    static const std::vector<std::pair<std::string, TargetInfo>> catalog = {
        {"fornax_a", {"Fornax A", 50.675, -37.208, 5.0, 0.0, 0.0, 0.0, false}},
        {"vela", {"Vela Pulsar", 128.836, -45.176, 3.0, 0.0, 0.0, 0.0, false}},
        {"sun", {"The Sun", 0.0, 0.0, 5.5, 0.0, 0.0, 0.0, false}},
        {"sgr_a", {"Sagittarius A*", 266.417, -29.008, 4.5, 0.0, 0.0, 0.0, false}},
        {"cen_a", {"Centaurus A", 201.365, -43.019, 4.0, 0.0, 0.0, 0.0, false}},
        {"crab", {"Taurus A / Crab", 83.633, +22.014, 3.5, 0.0, 0.0, 0.0, false}},
        {"pictor_a", {"Pictor A", 79.958, -45.779, 3.2, 0.0, 0.0, 0.0, false}},
        {"puppis_a", {"Puppis A", 125.617, -42.983, 3.2, 0.0, 0.0, 0.0, false}},
        {"psr_j0437", {"PSR J0437-4715", 69.316, -47.252, 2.8, 2.64, 0.0, 0.0, false}},
        {"psr_j1644", {"PSR J1644-4559", 251.205, -45.987, 2.5, 478.0, 0.0, 0.0, false}},
        {"psr_j0737", {"PSR J0737-3039", 114.463, -30.661, 2.2, 48.9, 0.0, 0.0, false}},
        {"zenith", {"Zenith Calibration", 24.346, kotekan::charts::constants::charts_caren_lat_deg, 3.0, 0.0, 0.0, 0.0, false}},
        {"frb", {"Fast Radio Burst", 150.0, -35.0, 6.0, 300.0, 0.0, 0.0, true}},
        {"rfi_leo", {"RFI LEO Satellite", 0.0, kotekan::charts::constants::charts_caren_lat_deg, 15.0, 0.0, 5.0e-5, 2.5e-5, false}}};

    std::string key = scenario_name;
    // Normalize key: remove _no_noise, _with_noise, _saturated
    auto remove_substr = [&](const std::string& sub) {
        size_t pos = key.find(sub);
        if (pos != std::string::npos)
            key.erase(pos, sub.length());
    };
    remove_substr("_no_noise");
    remove_substr("_with_noise");
    remove_substr("_saturated");
    remove_substr("saturated_");

    for (const auto& entry : catalog) {
        if (key == entry.first) {
            return &entry.second;
        }
    }
    // Default fallback to zenith
    return &catalog[10].second;
}

inline uint8_t pack_int4x2(int8_t real, int8_t imag) {
    // Live F-engine format (kotekan::int4x2): 4-bit two's complement,
    // real in high nibble, imag in low nibble.
    uint8_t r_nibble = static_cast<uint8_t>((real & 0x0F) << 4);
    uint8_t i_nibble = static_cast<uint8_t>(imag & 0x0F);
    return r_nibble | i_nibble;
}
} // namespace

chartsFEngineSim::chartsFEngineSim(Config& config, const std::string& unique_name,
                                   bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&chartsFEngineSim::main_thread, this)) {

    out_buf = get_buffer("out_buf");
    out_buf->register_producer(unique_name);

    _scenario = config.get_default<std::string>(unique_name, "scenario", "vela");
    _use_noise = config.get_default<bool>(unique_name, "use_noise", true);
    if (_scenario.find("_no_noise") != std::string::npos)
        _use_noise = false;

    _saturate = config.get_default<bool>(unique_name, "saturate", false);
    if (_scenario.find("saturated") != std::string::npos)
        _saturate = true;

    _saturated_antennas = config.get_default<std::vector<int>>(unique_name, "saturated_antennas",
                                                               std::vector<int>{7, 23, 42, 55});

    _num_elements = config.get_default<int>(unique_name, "num_elements", 64);
    _num_local_freq = config.get_default<int>(unique_name, "num_local_freq", 336);
    _samples_per_data_set = config.get_default<int>(unique_name, "samples_per_data_set", 1536);
    _num_frames = config.get_default<int>(unique_name, "num_frames", 1);

    _freq_start_mhz = config.get_default<double>(
        unique_name, "freq_start_mhz",
        kotekan::charts::constants::subband0_freq_start_hz / 1e6);
    _delta_freq_mhz = config.get_default<double>(
        unique_name, "delta_freq_mhz",
        kotekan::charts::constants::charts_channel_width_mhz);
    _delta_time_us = config.get_default<double>(
        unique_name, "delta_time_us",
        kotekan::charts::constants::fpga_time_resolution_s * 1e6);
    _spacing_m = config.get_default<double>(
        unique_name, "spacing_m",
        kotekan::charts::constants::charts_default_spacing_m);
    _site_lat_deg = config.get_default<double>(
        unique_name, "site_lat_deg",
        kotekan::charts::constants::charts_caren_lat_deg);
    _seed = config.get_default<int>(unique_name, "seed", 42);
    _frb_dm = config.get_default<double>(unique_name, "frb_dm", 2.0);
    _frb_arrival_time_s = config.get_default<double>(unique_name, "frb_arrival_time_s", 0.005);
    _frb_pulse_width_s = config.get_default<double>(unique_name, "frb_pulse_width_s", 0.0008);
    _time0_fpga = config.get_default<uint64_t>(unique_name, "time0_fpga", 1774000000000000ULL);

    INFO("chartsFEngineSim: Initialized for scenario '{:s}' (noise={:d}, saturate={:d}, "
         "antennas={:d}, freq={:d}, samples={:d}, frames={:d})",
         _scenario, _use_noise ? 1 : 0, _saturate ? 1 : 0, _num_elements, _num_local_freq,
         _samples_per_data_set, _num_frames);
}

chartsFEngineSim::~chartsFEngineSim() {}

void chartsFEngineSim::main_thread() {
    std::mt19937 rng(_seed);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> noise_sigma_dist(0.40f, 0.70f);

    const TargetInfo* target = lookup_target(_scenario);
    INFO("chartsFEngineSim: Running target '{:s}' (RA={:.2f} deg, Dec={:.2f} deg, amp={:.2f})",
         target->name, target->ra_deg, target->dec_deg, target->nominal_amp);

    // Antenna physical ENU grid positions (8x8): col 0 is East edge, col 7 is West (-col * spacing)
    std::vector<double> pos_x(_num_elements), pos_y(_num_elements);
    for (int a = 0; a < _num_elements; ++a) {
        int dish = a % 64;
        int col = dish & 7;
        int row = dish >> 3;
        pos_x[a] = -col * _spacing_m;
        pos_y[a] = row * _spacing_m;
    }

    // Per-antenna noise variance
    std::vector<float> ant_noise_sigmas(_num_elements, 0.0f);
    if (_use_noise) {
        for (int a = 0; a < _num_elements; ++a) {
            ant_noise_sigmas[a] = noise_sigma_dist(rng);
        }
    }

    // Transit direction cosines
    double delta_rad = (target->dec_deg - _site_lat_deg) * (PI / 180.0);
    double l0 = 0.0;
    double m0 = std::sin(delta_rad);
    if (std::string(target->name).find("Zenith") != std::string::npos) {
        m0 = 0.0;
    }

    // Precalculate frequency array [Hz]
    std::vector<double> freqs_hz(_num_local_freq);
    for (int f = 0; f < _num_local_freq; ++f) {
        freqs_hz[f] = (_freq_start_mhz + f * _delta_freq_mhz) * 1e6;
    }

    const double dt_s = _delta_time_us * 1e-6;
    const double c_inv = 1.0 / C_LIGHT;
    const double two_pi = 2.0 * PI;

    int frame_id = 0;

    for (int frame_idx = 0; frame_idx < _num_frames && !stop_thread; ++frame_idx) {
        uint8_t* frame_ptr = (uint8_t*)out_buf->wait_for_empty_frame(unique_name, frame_id);
        if (frame_ptr == nullptr)
            break;

        // Initialize metadata object for downstream stages (rawFileWrite, cudaInputData)
        out_buf->allocate_new_metadata_object(frame_id);
        auto meta_obj = out_buf->get_metadata(frame_id);
        auto charts_meta = std::dynamic_pointer_cast<chartsMetadata>(meta_obj);
        auto meta = std::dynamic_pointer_cast<chordMetadata>(meta_obj);

        const int coarse_start = static_cast<int>(std::lround(
            (_freq_start_mhz * 1e6 - kotekan::charts::constants::charts_frequency_start_hz)
            / (_delta_freq_mhz * 1e6)));
        std::vector<int> coarse_freq(_num_local_freq);
        for (int f = 0; f < _num_local_freq; ++f) {
            coarse_freq[f] = coarse_start + f;
        }

        const uint64_t frame_seq = static_cast<uint64_t>(frame_idx) * _samples_per_data_set;
        const uint64_t frame_time0_fpga = _time0_fpga + (frame_seq * 10ULL + 1ULL) / 3ULL;

        struct timeval tv;
        tv.tv_sec = static_cast<time_t>(frame_time0_fpga / 1000000ULL);
        tv.tv_usec = static_cast<suseconds_t>(frame_time0_fpga % 1000000ULL);

        if (charts_meta) {
            charts_meta->set_fpga_seq_num(frame_seq);
            charts_meta->set_time_downsampling_fpga(1);
            charts_meta->set_time0_fpga(frame_time0_fpga);
            charts_meta->set_lost_timesamples(0);
            charts_meta->set_first_packet_recv_time(tv);
            charts_meta->set_name("E");
            charts_meta->dims = 3;
            charts_meta->set_array_dimension(0, _samples_per_data_set, "T");
            charts_meta->set_array_dimension(1, _num_local_freq, "F");
            charts_meta->set_array_dimension(2, _num_elements, "E");
            charts_meta->set_strides_simple();
            charts_meta->type = kotekan::int4x2;
            charts_meta->set_coarse_freq(coarse_freq);
        } else if (meta) {
            meta->set_fpga_seq_num(frame_seq);
            meta->set_time_downsampling_fpga(1);
            meta->set_lost_timesamples(0);
            meta->set_first_packet_recv_time(tv);
            meta->set_name("E");
            meta->dims = 3;
            meta->set_array_dimension(0, _samples_per_data_set, "T", 1);
            meta->set_array_dimension(1, _num_local_freq, "F", 1);
            meta->set_array_dimension(2, _num_elements, "E", 1);
            meta->set_strides_simple();
            meta->type = kotekan::int4x2;
            meta->set_coarse_freq(coarse_freq);
            std::vector<int> freq_upchan_factor(_num_local_freq, 1);
            meta->set_freq_upchan_factor(freq_upchan_factor);
            std::vector<int> freq_upchan_index(_num_local_freq, 0);
            meta->set_freq_upchan_index(freq_upchan_index);
        }

        int64_t global_t_start = static_cast<int64_t>(frame_idx) * _samples_per_data_set;

#pragma omp parallel for collapse(2) schedule(static)
        for (int t = 0; t < _samples_per_data_set; ++t) {
            for (int f = 0; f < _num_local_freq; ++f) {
                int64_t t_global = global_t_start + t;
                double freq_hz = freqs_hz[f];

                double l_t = l0 + target->drift_dl * t;
                double m_t = m0 + target->drift_dm * t;

                double base_phase = two_pi * (t_global * 0.005) * (freq_hz * 1e-8);

                double frb_envelope = 1.0;
                if (target->is_frb) {
                    double f_ref = freqs_hz.back();
                    double dm_delay_s =
                        (K_DM * 1e-6) * _frb_dm
                        * (1.0 / std::pow(freq_hz / 1e9, 2.0) - 1.0 / std::pow(f_ref / 1e9, 2.0));
                    double t_physical_s = t * dt_s;
                    double pulse_center_s = _frb_arrival_time_s;
                    double t_diff = t_physical_s - (pulse_center_s + dm_delay_s);
                    frb_envelope = std::exp(-0.5 * std::pow(t_diff / _frb_pulse_width_s, 2.0));
                }

                for (int a = 0; a < _num_elements; ++a) {
                    // CHARTS F-engine raw sample convention: x proportional to exp(+i k p . s),
                    // stored in descending logical antenna order r = (N - 1) - a.
                    double delay_s = (l_t * pos_x[a] + m_t * pos_y[a]) * c_inv;
                    double total_phase = base_phase + (two_pi * freq_hz * delay_s);

                    float v_r = 0.0f;
                    float v_i = 0.0f;

                    if (_use_noise) {
                        float n_r = norm_dist(rng) * ant_noise_sigmas[a];
                        float n_i = norm_dist(rng) * ant_noise_sigmas[a];
                        v_r += n_r;
                        v_i += n_i;
                    }

                    float sig_amp = static_cast<float>(target->nominal_amp * frb_envelope);
                    v_r += sig_amp * std::cos(total_phase);
                    v_i += sig_amp * std::sin(total_phase);

                    if (_saturate) {
                        for (int bad_ant : _saturated_antennas) {
                            if (a == bad_ant) {
                                v_r *= 12.0f;
                                v_i *= 12.0f;
                                break;
                            }
                        }
                    }

                    // Quantize to [-7, +7]
                    int r_q = std::clamp(static_cast<int>(std::round(v_r)), -7, 7);
                    int i_q = std::clamp(static_cast<int>(std::round(v_i)), -7, 7);

                    const int raw_elem = (_num_elements - 1) - a;
                    size_t out_offset =
                        (static_cast<size_t>(t) * _num_local_freq + f) * _num_elements + raw_elem;
                    frame_ptr[out_offset] =
                        pack_int4x2(static_cast<int8_t>(r_q), static_cast<int8_t>(i_q));
                }
            }
        }

        out_buf->mark_frame_full(unique_name, frame_id);
        INFO("chartsFEngineSim: Frame {:d}/{:d} successfully generated into buffer", frame_idx + 1,
             _num_frames);
        frame_id = (frame_id + 1) % out_buf->num_frames;
    }

    // Keep stage alive until pipeline shutdown
    while (!stop_thread) {
        usleep(100000);
    }
}
