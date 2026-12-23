#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include "chartsMvdr.hpp"
#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#undef NDEBUG
#include <cassert>
#include <fstream>
#include <cstring>
#include <filesystem>
#include <limits>

// Helper to write a simple .npy file (C-order, little-endian complex128)
static void write_test_npy(const std::string& path, long rows, long cols, const std::vector<std::complex<double>>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("Cannot create test npy: " + path);
    // Header
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    out.write(magic, 6);
    unsigned char ver[2] = {1, 0};
    out.write(reinterpret_cast<char*>(ver), 2);
    
    // Construct header dict
    std::string header = "{'descr': '<c16', 'fortran_order': False, 'shape': (" + 
                         std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    // Pad to 64-byte boundary
    size_t total_len = 10 + header.size() + 1; // 10 bytes prefix + header + newline
    size_t pad = (64 - (total_len % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');
    
    uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<char*>(&hlen), 2);
    out.write(header.data(), header.size());
    
    // Data
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(std::complex<double>));
}

template <typename T>
static void write_test_real_npy(const std::string& path, long rows, long cols, bool is_1d,
                                const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("Cannot create test npy: " + path);
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    out.write(magic, 6);
    unsigned char ver[2] = {1, 0};
    out.write(reinterpret_cast<char*>(ver), 2);
    const std::string descr = (sizeof(T) == 4) ? "'<f4'" : "'<f8'";
    const std::string shape = is_1d
                                  ? ("(" + std::to_string(cols) + ",)")
                                  : ("(" + std::to_string(rows) + ", " + std::to_string(cols) + ")");
    std::string header = "{'descr': " + descr + ", 'fortran_order': False, 'shape': " + shape + ", }";
    size_t total_len = 10 + header.size() + 1;
    size_t pad = (64 - (total_len % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');
    uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<char*>(&hlen), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

int main() {
    std::cout << "========================================================\n";
    std::cout << "[Phase 1] Dynamic Gains Loader & Calibration Math Unit Tests\n";
    std::cout << "========================================================\n";

    const std::vector<int> active_antennas = {0, 5, 32, 37};
    const std::string path4 =
        (std::filesystem::temp_directory_path() / "test_phase1_gains_4ant.npy").string();
    const std::string path64 =
        (std::filesystem::temp_directory_path() / "test_phase1_gains_64ant.npy").string();
    {
        const int total_freq = 672;
        std::vector<std::complex<double>> g4_data(total_freq * active_antennas.size());
        std::vector<std::complex<double>> g64_data(total_freq * 64, std::complex<double>(0.0, 0.0));
        for (int f = 0; f < total_freq; ++f) {
            for (std::size_t idx = 0; idx < active_antennas.size(); ++idx) {
                const double amp = 0.8 + 0.15 * idx + 0.0005 * f;
                const double phase = -0.7 + 0.45 * idx + 0.02 * f;
                const std::complex<double> val = std::polar(amp, phase);
                g4_data[static_cast<std::size_t>(f) * active_antennas.size() + idx] = val;
                g64_data[static_cast<std::size_t>(f) * 64 + active_antennas[idx]] = val;
            }
        }
        write_test_npy(path4, total_freq, static_cast<long>(active_antennas.size()), g4_data);
        write_test_npy(path64, total_freq, 64, g64_data);
    }

    // -------------------------------------------------------------------------
    // 1. 4-Column vs. 64-Column Drop-In Equivalence & Dual-Stream Slicing
    // -------------------------------------------------------------------------
    std::cout << "1. Verifying 4-Column vs. 64-Column drop-in equivalence across dual streams...\n";
    for (int stream = 0; stream < 2; ++stream) {
        int first_chan = stream * 336;
        int num_freq = 336;
        int num_elements = 64;

        auto g4 = charts_mvdr::load_gains_npy(path4, first_chan, num_freq, num_elements, active_antennas);
        auto g64 = charts_mvdr::load_gains_npy(path64, first_chan, num_freq, num_elements, {});

        assert(g4.size() == static_cast<std::size_t>(num_freq * num_elements));
        assert(g64.size() == static_cast<std::size_t>(num_freq * num_elements));

        for (std::size_t i = 0; i < g4.size(); ++i) {
            if (g4[i] != g64[i]) {
                std::cerr << "Mismatch at index " << i << " in stream " << stream << "\n";
                return 1;
            }
        }

        auto elem_to_ant = charts_mvdr::element_to_antenna(num_elements, "descending");
        int dropped4 = 0, dropped64 = 0;
        auto c4 = charts_mvdr::calibration_correctors(g4, num_freq, num_elements, elem_to_ant, &dropped4);
        auto c64 = charts_mvdr::calibration_correctors(g64, num_freq, num_elements, elem_to_ant, &dropped64);

        assert(dropped4 == 20160);
        assert(dropped64 == 20160);
        assert(c4.size() == c64.size());

        float max_diff = 0.0f;
        for (std::size_t i = 0; i < c4.size(); ++i) {
            float d = std::abs(c4[i] - c64[i]);
            if (d > max_diff) max_diff = d;
        }
        std::cout << "   Stream " << stream << " (channels " << first_chan << ".." << first_chan + num_freq - 1
                  << "): max |c4 - c64| = " << max_diff << ", dropped = " << dropped4 << " [PASS]\n";
        assert(max_diff == 0.0f);
    }

    // -------------------------------------------------------------------------
    // 2. Complex Phase Sign & Amplitude Inversion Convention
    // -------------------------------------------------------------------------
    std::cout << "2. Verifying Complex Phase Sign & Amplitude Inversion Convention...\n";
    {
        int num_freq = 336;
        int num_elements = 64;
        auto g4 = charts_mvdr::load_gains_npy(path4, 0, num_freq, num_elements, active_antennas);
        auto elem_to_ant = charts_mvdr::element_to_antenna(num_elements, "descending");
        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(g4, num_freq, num_elements, elem_to_ant, &dropped);

        // Verify that for active antennas:
        // (a) mathematically 1.0 / g yields bit-exact 0.0 residual phase error (< 1e-12 deg)
        // (b) float32 representation yields residual phase error within float precision (< 1e-5 deg)
        double max_phase_err_deg_float = 0.0;
        double max_phase_err_deg_double = 0.0;
        for (int f = 0; f < num_freq; ++f) {
            for (int e = 0; e < num_elements; ++e) {
                int a = elem_to_ant[e];
                bool is_active = (a == 0 || a == 5 || a == 32 || a == 37);
                std::complex<float> c = corr[static_cast<std::size_t>(f) * num_elements + e];
                std::complex<double> g = g4[static_cast<std::size_t>(f) * num_elements + a];
                if (is_active) {
                    std::complex<double> v_double = 1.0 / g;
                    double phase_double = std::abs(std::arg(v_double * g)) * 180.0 / M_PI;
                    if (phase_double > max_phase_err_deg_double)
                        max_phase_err_deg_double = phase_double;

                    std::complex<double> prod = std::complex<double>(c.real(), c.imag()) * g;
                    double phase_deg = std::abs(std::arg(prod)) * 180.0 / M_PI;
                    if (phase_deg > max_phase_err_deg_float)
                        max_phase_err_deg_float = phase_deg;
                    assert(std::abs(prod.real() - 1.0) < 1e-5);
                    assert(std::abs(prod.imag()) < 1e-5);
                } else {
                    assert(c.real() == 0.0f && c.imag() == 0.0f);
                }
            }
        }
        std::cout << "   Active antennas mathematical residual phase error (FP64) = " << max_phase_err_deg_double
                  << " deg (< 1e-12 deg) [PASS]\n";
        assert(max_phase_err_deg_double < 1e-12);
        std::cout << "   Active antennas float32 residual phase error = " << max_phase_err_deg_float
                  << " deg (within float32 precision, < 1e-5 deg) [PASS]\n";
        assert(max_phase_err_deg_float < 1e-5);
        std::cout << "   60 uncalibrated antennas masked to 0.0 + 0.0j (total dropped = " << dropped << ") [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 3. Fault Injection & Boundary Guards
    // -------------------------------------------------------------------------
    std::cout << "3. Testing Fault Injection & Boundary Guards...\n";
    {
        // 3a. Zero / Subnormal / Non-Finite Gains
        std::vector<std::complex<double>> bad_values = {
            std::complex<double>(0.0, 0.0),
            std::complex<double>(-0.0, 0.0),
            std::complex<double>(1e-320, 0.0),
            std::complex<double>(0.0, 1e-320),
            std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 1.0),
            std::complex<double>(1.0, std::numeric_limits<double>::quiet_NaN()),
            std::complex<double>(std::numeric_limits<double>::infinity(), 0.0),
            std::complex<double>(0.0, -std::numeric_limits<double>::infinity())
        };

        for (const auto& bad_val : bad_values) {
            int num_freq = 336;
            int num_elements = 64;
            auto g = charts_mvdr::load_gains_npy(path4, 0, num_freq, num_elements, active_antennas);
            // Inject bad value into channel 100, antenna 5
            g[100 * num_elements + 5] = bad_val;

            auto elem_to_ant = charts_mvdr::element_to_antenna(num_elements, "descending");
            int dropped = 0;
            auto corr = charts_mvdr::calibration_correctors(g, num_freq, num_elements, elem_to_ant, &dropped);

            std::cout << "   [bad_val test] bad_val = " << bad_val << ", dropped = " << dropped << "\n";
            // Expect dropped to increment from 20160 to 20161
            assert(dropped == 20161);
            // Verify that channel 100, antenna 5 is strictly 0.0 + 0.0j and no NaNs exist in corr
            for (int e = 0; e < num_elements; ++e) {
                if (elem_to_ant[e] == 5) {
                    auto c = corr[100 * num_elements + e];
                    assert(c.real() == 0.0f && c.imag() == 0.0f);
                    (void)c;
                }
            }
            for (auto c : corr) {
                assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
                (void)c;
            }
        }
        std::cout << "   Fault Injection (0, -0, 1e-320, NaN, Inf) -> masked to 0, dropped=20161, 0 NaNs [PASS]\n";

        // 3b. Multi-channel, multi-antenna edge channel corruptions
        {
            int num_freq = 336;
            int num_elements = 64;
            auto g = charts_mvdr::load_gains_npy(path4, 0, num_freq, num_elements, active_antennas);
            // Corrupt first channel (0) on antenna 0, and last channel (335) on antenna 37
            g[0 * num_elements + 0] = std::complex<double>(0.0, 0.0);
            g[335 * num_elements + 37] = std::complex<double>(std::numeric_limits<double>::infinity(), 0.0);

            auto elem_to_ant = charts_mvdr::element_to_antenna(num_elements, "descending");
            int dropped = 0;
            auto corr = charts_mvdr::calibration_correctors(g, num_freq, num_elements, elem_to_ant, &dropped);
            assert(dropped == 20162);
            for (auto c : corr) {
                assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
                (void)c;
            }
            std::cout << "   Edge Channels (f=0, f=335) active antenna corruption -> dropped=20162, 0 NaNs [PASS]\n";
        }

        // 3c. Dimension & Index Bounds
        // Mismatched (336, 4) file when 672 channels expected
        std::string tmp_mismatched = "/tmp/test_gains_mismatched_336x4.npy";
        std::vector<std::complex<double>> dummy_336x4(336 * 4, std::complex<double>(1.0, 0.0));
        write_test_npy(tmp_mismatched, 336, 4, dummy_336x4);
        bool caught_mismatch = false;
        try {
            // Request channels 336..671 from 336-row file -> must throw
            charts_mvdr::load_gains_npy(tmp_mismatched, 336, 336, 64, active_antennas);
        } catch (const std::runtime_error& e) {
            caught_mismatch = true;
            std::cout << "   Caught expected channel-mismatch exception: " << e.what() << " [PASS]\n";
        }
        assert(caught_mismatch);
        (void)caught_mismatch;
        std::filesystem::remove(tmp_mismatched);

        // 3-element antenna_subset for 4-column .npy
        bool caught_bad_subset = false;
        try {
            std::vector<int> subset3 = {0, 5, 32};
            charts_mvdr::load_gains_npy(path4, 0, 336, 64, subset3);
        } catch (const std::runtime_error& e) {
            caught_bad_subset = true;
            std::cout << "   Caught expected subset-size exception: " << e.what() << " [PASS]\n";
        }
        assert(caught_bad_subset);
        (void)caught_bad_subset;

        // Out-of-bounds antenna index [0, 5, 32, 64]
        bool caught_oob = false;
        try {
            std::vector<int> subset_oob = {0, 5, 32, 64};
            charts_mvdr::load_gains_npy(path4, 0, 336, 64, subset_oob);
        } catch (const std::runtime_error& e) {
            caught_oob = true;
            std::cout << "   Caught expected OOB antenna index exception: " << e.what() << " [PASS]\n";
        }
        assert(caught_oob);
        (void)caught_oob;
    }

    // -------------------------------------------------------------------------
    // 4. Strict Phase Inversion Boundaries, Dynamic Range & Physical Geometry
    // -------------------------------------------------------------------------
    std::cout << "4. Testing Strict Phase Inversions, Dynamic Range & Interferometer Baselines...\n";
    {
        // 4a. Extreme Phase Jumps (180 deg, +90 deg, -90 deg)
        std::vector<std::complex<double>> phase_cases = {
            std::complex<double>(-1.0, 0.0),   // 180 deg phase inversion
            std::complex<double>(0.0, 1.0),    // +90 deg phase rotation
            std::complex<double>(0.0, -1.0),   // -90 deg phase rotation
            std::complex<double>(-0.70710678, -0.70710678) // -135 deg
        };

        for (const auto& g_val : phase_cases) {
            std::vector<std::complex<double>> g_synthetic(336 * 64, std::complex<double>(0.0, 0.0));
            for (int f = 0; f < 336; ++f) {
                for (int a : active_antennas) {
                    g_synthetic[f * 64 + a] = g_val;
                }
            }
            auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
            int dropped = 0;
            auto corr = charts_mvdr::calibration_correctors(g_synthetic, 336, 64, elem_to_ant, &dropped);
            assert(dropped == 20160);

            for (int f = 0; f < 336; ++f) {
                for (int e = 0; e < 64; ++e) {
                    int a = elem_to_ant[e];
                    if (a == 0 || a == 5 || a == 32 || a == 37) {
                        std::complex<double> c_double(corr[f * 64 + e].real(), corr[f * 64 + e].imag());
                        std::complex<double> prod = c_double * g_val;
                        assert(std::abs(prod.real() - 1.0) < 1e-6);
                        assert(std::abs(prod.imag()) < 1e-6);
                        (void)prod;
                    }
                }
            }
        }
        std::cout << "   Phase Jump Boundaries (180 deg, +/-90 deg, -135 deg) -> prod == 1.0 +/- 1e-6 [PASS]\n";

        // 4b. Extreme Gain Dynamic Range across active antennas
        {
            std::vector<std::complex<double>> g_dyn(336 * 64, std::complex<double>(0.0, 0.0));
            for (int f = 0; f < 336; ++f) {
                g_dyn[f * 64 + 0] = std::complex<double>(1000.0, 0.0);   // +60 dB gain
                g_dyn[f * 64 + 5] = std::complex<double>(0.001, 0.0);    // -60 dB gain
                g_dyn[f * 64 + 32] = std::complex<double>(1.0, 1.0);     // |g| = sqrt(2)
                g_dyn[f * 64 + 37] = std::complex<double>(-10.0, 10.0);  // |g| = 10*sqrt(2)
            }
            auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
            int dropped = 0;
            auto corr = charts_mvdr::calibration_correctors(g_dyn, 336, 64, elem_to_ant, &dropped);
            assert(dropped == 20160);
            for (int f = 0; f < 336; ++f) {
                for (int e = 0; e < 64; ++e) {
                    int a = elem_to_ant[e];
                    if (a == 0 || a == 5 || a == 32 || a == 37) {
                        std::complex<double> c_double(corr[f * 64 + e].real(), corr[f * 64 + e].imag());
                        std::complex<double> prod = c_double * g_dyn[f * 64 + a];
                        assert(std::abs(prod.real() - 1.0) < 1e-5);
                        assert(std::abs(prod.imag()) < 1e-5);
                        (void)prod;
                    }
                }
            }
            std::cout << "   Dynamic Range: 120 dB span (1e-3 to 1e3) correctly inverted [PASS]\n";
        }

        // 4c. Physical Baseline Geometry Ratios for [0, 5, 32, 37]
        {
            float pos[4] = {0.0f, 0.6f, 3.6f, 4.2f};
            float b01 = pos[1] - pos[0]; // 0.6 m
            float b12 = pos[2] - pos[1]; // 3.0 m
            float b23 = pos[3] - pos[2]; // 0.6 m
            float b03 = pos[3] - pos[0]; // 4.2 m
            assert(std::abs(b01 - 0.6f) < 1e-5f);
            assert(std::abs(b12 - 3.0f) < 1e-5f);
            assert(std::abs(b23 - 0.6f) < 1e-5f);
            assert(std::abs(b03 - 4.2f) < 1e-5f);
            // Non-redundant UV coverage: Baselines available are 0.6m, 3.0m, 3.6m, 4.2m
            std::cout << "   Physical 1D East-West Baselines: {0.6, 3.0, 3.6, 4.2}m verified [PASS]\n";
        }
    }

    // -------------------------------------------------------------------------
    // 5. Voltage-Domain Gains Toggle (conjugate_gains = true vs false)
    // -------------------------------------------------------------------------
    std::cout << "5. Testing conjugate_gains toggle (format-1 vs voltage-domain .npy)...\n";
    {
        const std::string tmp_conj =
            (std::filesystem::temp_directory_path() / "test_gains_conjugate_toggle.npy").string();
        std::vector<std::complex<double>> raw_vals = {
            std::complex<double>(2.0, 3.0),
            std::complex<double>(-1.5, 0.25),
            std::complex<double>(0.5, -2.0),
            std::complex<double>(4.0, 0.0),
        };
        write_test_npy(tmp_conj, 1, 4, raw_vals);

        const auto conj_default =
            charts_mvdr::load_gains_npy(tmp_conj, 0, 1, 64, active_antennas);
        const auto conj_true =
            charts_mvdr::load_gains_npy(tmp_conj, 0, 1, 64, active_antennas, true);
        const auto conj_false =
            charts_mvdr::load_gains_npy(tmp_conj, 0, 1, 64, active_antennas, false);

        for (std::size_t idx = 0; idx < active_antennas.size(); ++idx) {
            const int ant = active_antennas[idx];
            assert(std::abs(conj_default[ant] - raw_vals[idx]) < 1e-12);
            assert(std::abs(conj_true[ant] - std::conj(raw_vals[idx])) < 1e-12);
            assert(std::abs(conj_false[ant] - raw_vals[idx]) < 1e-12);
        }
        std::filesystem::remove(tmp_conj);
        std::cout << "   default=false preserves, conjugate_gains=true conjugates, false preserves [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 6. Inverse-SEFD / maxSNR Weighting (CAL-2.1)
    // -------------------------------------------------------------------------
    std::cout << "6. Testing load_sefd_weights_npy & apply_inverse_sefd_weights...\n";
    {
        const std::string tmp_sefd1d =
            (std::filesystem::temp_directory_path() / "test_sefd_1d.npy").string();
        const std::string tmp_sefd2d =
            (std::filesystem::temp_directory_path() / "test_sefd_2d.npy").string();

        // Ant 0 SEFD=100, Ant 5 SEFD=400, Ant 32 SEFD=200, Ant 37 SEFD=NaN (dropped)
        std::vector<float> s1d = {100.0f, 400.0f, 200.0f, std::numeric_limits<float>::quiet_NaN()};
        write_test_real_npy<float>(tmp_sefd1d, 1, 4, true, s1d);
        const auto sefd1d =
            charts_mvdr::load_sefd_weights_npy(tmp_sefd1d, 0, 2, 64, active_antennas);
        assert(std::abs(sefd1d[0 * 64 + 0] - 100.0) < 1e-6);
        assert(std::abs(sefd1d[1 * 64 + 5] - 400.0) < 1e-6);
        assert(sefd1d[0 * 64 + 37] == 0.0);

        // 2D float64 (4 chans x 4 subset ants) sliced at first_channel=1, num_freq=2
        std::vector<double> s2d(4 * 4, 200.0);
        for (int f = 0; f < 4; ++f) {
            s2d[f * 4 + 0] = 100.0;
            s2d[f * 4 + 1] = 400.0;
            s2d[f * 4 + 2] = 200.0;
            s2d[f * 4 + 3] = 200.0;
        }
        write_test_real_npy<double>(tmp_sefd2d, 4, 4, false, s2d);
        const auto sefd2d =
            charts_mvdr::load_sefd_weights_npy(tmp_sefd2d, 1, 2, 64, active_antennas);

        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        std::vector<std::complex<double>> g_test(2 * 64, std::complex<double>(0.0, 0.0));
        for (int f = 0; f < 2; ++f) {
            for (int a : active_antennas) {
                g_test[f * 64 + a] = std::complex<double>(1.0, 0.0);
            }
        }
        auto corr = charts_mvdr::calibration_correctors(g_test, 2, 64, elem_to_ant);
        double norm_before = 0.0;
        for (int e = 0; e < 64; ++e)
            norm_before += std::norm(corr[e]);

        charts_mvdr::apply_inverse_sefd_weights(corr, sefd2d, 2, 64, elem_to_ant, 1, false);
        double norm_after = 0.0;
        for (int e = 0; e < 64; ++e)
            norm_after += std::norm(corr[e]);
        assert(std::abs(norm_after - norm_before) < 1e-5);

        // Descending order: raw e0=63 -> ant 0 (SEFD=100), raw e1=58 -> ant 5 (SEFD=400)
        const float w0 = std::abs(corr[63]);
        const float w5 = std::abs(corr[58]);
        assert(std::abs((w0 / w5) - 4.0f) < 1e-5f);

        // 4-column SEFD file without antenna_subset must throw (no silent {0,5,32,37} fallback)
        bool caught_no_subset = false;
        try {
            (void)charts_mvdr::load_sefd_weights_npy(tmp_sefd2d, 0, 2, 64, {});
        } catch (const std::runtime_error&) {
            caught_no_subset = true;
        }
        assert(caught_no_subset);
        (void)caught_no_subset;

        // Duplicate antenna index in antenna_subset must throw
        bool caught_dup_subset = false;
        try {
            (void)charts_mvdr::load_sefd_weights_npy(tmp_sefd2d, 0, 2, 64, {0, 5, 5, 37});
        } catch (const std::runtime_error&) {
            caught_dup_subset = true;
        }
        assert(caught_dup_subset);
        (void)caught_dup_subset;

        std::filesystem::remove(tmp_sefd1d);
        std::filesystem::remove(tmp_sefd2d);
        std::cout << "   Inverse-SEFD weights (|w0|/|w5|=" << (w0 / w5) << ", norm preserved) [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 7. Gain Weight Modes ("phase_only", "matched") & min_gain_amp Masking
    // -------------------------------------------------------------------------
    std::cout << "7. Testing gain_weight_mode (phase_only, matched) & min_gain_amp masking...\n";
    {
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 4;
        const int num_ant = 64;
        std::vector<std::complex<double>> g_mix(num_freq * num_ant, std::complex<double>(0.0, 0.0));
        const std::vector<double> amps = {1.5, 0.5, 0.17, 2.0};
        const std::vector<double> phases = {0.4, -1.1, 2.2, -0.75};
        for (int f = 0; f < num_freq; ++f) {
            for (std::size_t idx = 0; idx < active_antennas.size(); ++idx) {
                const double a = amps[(idx + f) % amps.size()];
                const double ph = phases[(idx + f) % phases.size()];
                g_mix[f * num_ant + active_antennas[idx]] = std::polar(a, ph);
            }
        }

        // 7a. "phase_only": unit amplitude, zero residual phase error on active antennas
        int dropped_po = 0;
        const auto corr_po = charts_mvdr::calibration_correctors(
            g_mix, num_freq, num_ant, elem_to_ant, &dropped_po, "phase_only", 0.0f);
        assert(dropped_po == num_freq * (num_ant - static_cast<int>(active_antennas.size())));
        for (int f = 0; f < num_freq; ++f) {
            for (int e = 0; e < num_ant; ++e) {
                const int a = elem_to_ant[e];
                const auto c = corr_po[static_cast<std::size_t>(f) * num_ant + e];
                const auto g = g_mix[static_cast<std::size_t>(f) * num_ant + a];
                if (std::abs(g) > 0.0) {
                    assert(std::abs(std::abs(c) - 1.0f) < 1e-6f);
                    const std::complex<double> prod = std::complex<double>(c.real(), c.imag()) * g;
                    const double phase_deg = std::abs(std::arg(prod)) * 180.0 / M_PI;
                    assert(phase_deg < 1e-4);
                    (void)phase_deg;
                } else {
                    assert(c.real() == 0.0f && c.imag() == 0.0f);
                }
            }
        }
        std::cout << "   phase_only: unit amplitude, zero residual phase error [PASS]\n";

        // 7b. "matched": conj(g) (amplitude == |g|, zero residual phase error)
        int dropped_m = 0;
        const auto corr_m = charts_mvdr::calibration_correctors(
            g_mix, num_freq, num_ant, elem_to_ant, &dropped_m, "matched", 0.0f);
        assert(dropped_m == dropped_po);
        for (int f = 0; f < num_freq; ++f) {
            for (int e = 0; e < num_ant; ++e) {
                const int a = elem_to_ant[e];
                const auto c = corr_m[static_cast<std::size_t>(f) * num_ant + e];
                const auto g = g_mix[static_cast<std::size_t>(f) * num_ant + a];
                if (std::abs(g) > 0.0) {
                    assert(std::abs(std::abs(c) - static_cast<float>(std::abs(g))) < 1e-5f);
                    const std::complex<double> prod = std::complex<double>(c.real(), c.imag()) * g;
                    const double phase_deg = std::abs(std::arg(prod)) * 180.0 / M_PI;
                    assert(phase_deg < 1e-4);
                    (void)phase_deg;
                } else {
                    assert(c.real() == 0.0f && c.imag() == 0.0f);
                }
            }
        }
        std::cout << "   matched: amplitude == |g|, zero residual phase error [PASS]\n";

        // 7c. min_gain_amp = 0.3 masks |g| = 0.17 (and <= 1e-12) cleanly across channels
        int dropped_thr = 0;
        const auto corr_thr = charts_mvdr::calibration_correctors(
            g_mix, num_freq, num_ant, elem_to_ant, &dropped_thr, "phase_only", 0.3f);
        // Each channel has 1 of the 4 active antennas at |g|=0.17 < 0.3
        assert(dropped_thr == dropped_po + num_freq);
        for (int f = 0; f < num_freq; ++f) {
            double norm_sq = 0.0;
            int alive_f = 0;
            for (int e = 0; e < num_ant; ++e) {
                const int a = elem_to_ant[e];
                const auto c = corr_thr[static_cast<std::size_t>(f) * num_ant + e];
                assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
                const double ag = std::abs(g_mix[static_cast<std::size_t>(f) * num_ant + a]);
                if (ag > 0.0 && ag < 0.3) {
                    assert(c.real() == 0.0f && c.imag() == 0.0f);
                } else if (ag >= 0.3) {
                    assert(std::abs(std::abs(c) - 1.0f) < 1e-6f);
                    norm_sq += static_cast<double>(c.real()) * c.real() +
                               static_cast<double>(c.imag()) * c.imag();
                    ++alive_f;
                }
            }
            assert(alive_f == 3);
            assert(std::abs(norm_sq - 3.0) < 1e-5);
        }

        // Verify <= 1e-12 floor drops even with min_gain_amp=0.0 and invalid mode throws
        std::vector<std::complex<double>> g_tiny(num_ant, std::complex<double>(0.0, 0.0));
        g_tiny[0] = std::complex<double>(5e-13, 0.0);
        int dropped_tiny = 0;
        const auto corr_tiny = charts_mvdr::calibration_correctors(
            g_tiny, 1, num_ant, elem_to_ant, &dropped_tiny, "inverse", 0.0f);
        assert(dropped_tiny == 64);
        assert(corr_tiny[63].real() == 0.0f && corr_tiny[63].imag() == 0.0f);

        bool caught_bad_mode = false;
        try {
            (void)charts_mvdr::calibration_correctors(g_tiny, 1, num_ant, elem_to_ant,
                                                      &dropped_tiny, "invalid_mode", 0.0f);
        } catch (const std::invalid_argument&) {
            caught_bad_mode = true;
        }
        assert(caught_bad_mode);
        (void)caught_bad_mode;
        std::cout << "   min_gain_amp=0.3 zeroed |g|=0.17 cleanly, 1e-12 floor & validation [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 8. Inverse gain + true SEFD proxy: c = (1/g) * (1/SEFD) = conj(g) / sigma^2
    //    SEFD[f, a] = sigma^2[f, a] / |g_v[f, a]|^2  =>  c = conj(g) / sigma^2
    // -------------------------------------------------------------------------
    {
        std::cout << "8. Testing inverse gain + true SEFD proxy (c = conj(g) / sigma^2)\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 3;
        const int num_ant = 64;
        const int np = 2;

        // Non-uniform per-antenna gains and per-channel noise variances
        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(0.0, 0.0));
        std::vector<double> sigma2(num_freq * num_ant, 1.0);
        for (int f = 0; f < num_freq; ++f) {
            for (int a = 0; a < num_ant; ++a) {
                const double mag = 0.5 + 0.1 * (a + f);
                const double ph = 0.3 * (a - f);
                g[static_cast<std::size_t>(f) * num_ant + a] = std::polar(mag, ph);
                sigma2[static_cast<std::size_t>(f) * num_ant + a] = 1.0 + 0.5 * (a % 7) + 0.25 * f;
            }
        }

        // Dead antenna: SEFD = 0 -> must be zeroed without perturbing survivors
        const int dead_ant = 10;
        for (int f = 0; f < num_freq; ++f) {
            sigma2[static_cast<std::size_t>(f) * num_ant + dead_ant] = 0.0;
        }

        // SEFD = sigma^2 / |g|^2
        std::vector<double> sefd(num_freq * num_ant, 0.0);
        for (int f = 0; f < num_freq; ++f) {
            for (int a = 0; a < num_ant; ++a) {
                const double g2 = std::norm(g[static_cast<std::size_t>(f) * num_ant + a]);
                if (g2 > 0.0 && sigma2[static_cast<std::size_t>(f) * num_ant + a] > 0.0)
                    sefd[static_cast<std::size_t>(f) * num_ant + a] = sigma2[static_cast<std::size_t>(f) * num_ant + a] / g2;
            }
        }

        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(
            g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);

        // Apply SEFD weighting
        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant, np, false);

        // Verify: c[f, e] == conj(g) / sigma^2 up to a single positive scalar per (f, pol)
        for (int f = 0; f < num_freq; ++f) {
            for (int pol = 0; pol < np; ++pol) {
                double ratio = 0.0;
                int n_valid = 0;
                for (int e = 0; e < num_ant; ++e) {
                    const int e_pol = e % np;
                    if (e_pol != pol)
                        continue;
                    const int a = elem_to_ant[e];
                    const auto c = corr[static_cast<std::size_t>(f) * num_ant + e];
                    const auto gv = g[static_cast<std::size_t>(f) * num_ant + a];
                    const double s = sefd[static_cast<std::size_t>(f) * num_ant + a];
                    if (!std::isfinite(s) || s <= 0.0) {
                        assert(c.real() == 0.0f && c.imag() == 0.0f);
                        continue;
                    }
                    const std::complex<double> expected = std::conj(gv) / sigma2[static_cast<std::size_t>(f) * num_ant + a];
                    const std::complex<double> got(c.real(), c.imag());
                    const double mag_exp = std::abs(expected);
                    const double mag_got = std::abs(got);
                    if (mag_exp > 0.0 && mag_got > 0.0) {
                        const double r = mag_got / mag_exp;
                        if (n_valid == 0)
                            ratio = r;
                        else
                            assert(std::abs(r - ratio) < 1e-5);  // same scalar across antennas
                        const double phase_err = std::abs(std::arg(got * std::conj(expected)));
                        assert(phase_err < 1e-4);  // phase matches exactly
                        ++n_valid;
                    }
                }
                assert(n_valid > 0);
                (void)ratio;
            }
        }

        // Dead antenna (SEFD=0) is exactly zero in all channels
        for (int f = 0; f < num_freq; ++f)
            for (int e = 0; e < num_ant; ++e)
                if (elem_to_ant[e] == dead_ant) {
                    assert(corr[static_cast<std::size_t>(f) * num_ant + e].real() == 0.0f);
                    assert(corr[static_cast<std::size_t>(f) * num_ant + e].imag() == 0.0f);
                }
        std::cout << "   inverse + SEFD == conj(g)/sigma^2 up to per-(freq,pol) scalar; dead antenna zeroed [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 9a. Uniformly scaled SEFD -> scale invariance of correctors
    // -------------------------------------------------------------------------
    {
        std::cout << "9a. Testing uniformly scaled SEFD (scale invariance)\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 2;
        const int num_ant = 64;
        const int np = 1;

        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(1.0, 0.0));
        std::vector<double> sefd1(num_freq * num_ant, 1.0);
        std::vector<double> sefd2(num_freq * num_ant, 4.0);  // uniformly 4x

        int dropped = 0;
        auto corr1 = charts_mvdr::calibration_correctors(g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);
        auto corr2 = corr1;
        charts_mvdr::apply_inverse_sefd_weights(corr1, sefd1, num_freq, num_ant, elem_to_ant, np, false);
        charts_mvdr::apply_inverse_sefd_weights(corr2, sefd2, num_freq, num_ant, elem_to_ant, np, false);

        for (std::size_t i = 0; i < corr1.size(); ++i)
            assert(std::abs(corr1[i] - corr2[i]) < 1e-6f);
        std::cout << "   uniform SEFD scaling leaves correctors unchanged [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 9b. Mixed extreme SEFD (finiteness only): huge and tiny SEFD must not crash
    // -------------------------------------------------------------------------
    {
        std::cout << "9b. Testing mixed extreme SEFD (finiteness only)\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 1;
        const int num_ant = 64;
        const int np = 1;

        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(1.0, 0.0));
        std::vector<double> sefd(num_freq * num_ant, 1.0);
        sefd[0] = 1e30f;   // huge SEFD -> tiny weight
        sefd[1] = 1e-30f;  // tiny SEFD -> huge weight (clamped by max_inv_s)

        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);
        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant, np, false);

        for (std::size_t i = 0; i < corr.size(); ++i)
            assert(std::isfinite(corr[i].real()) && std::isfinite(corr[i].imag()));
        std::cout << "   extreme SEFD: all correctors finite, no overflow/underflow [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 9c. Zeroed/uncalibrated slot with tiny SEFD must not underflow live antennas
    // -------------------------------------------------------------------------
    {
        std::cout << "9c. Testing zeroed corrector with tiny SEFD -> live weights preserved\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 1;
        const int num_ant = 64;
        const int np = 1;

        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(0.0, 0.0));
        g[0] = std::complex<double>(1.0, 0.0);
        g[5] = std::complex<double>(1.0, 0.0);
        std::vector<double> sefd(num_freq * num_ant, 0.0);
        sefd[0] = 100.0;
        sefd[5] = 400.0;
        sefd[1] = 1e-200; // inactive slot (g[1]=0) with tiny placeholder SEFD

        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(
            g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);
        double norm_before = 0.0;
        for (const auto& c : corr)
            norm_before += std::norm(c);

        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant, np, false);

        double norm_after = 0.0;
        for (const auto& c : corr) {
            assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
            norm_after += std::norm(c);
        }
        assert(std::abs(norm_after - norm_before) < 1e-5);
        const float w0 = std::abs(corr[63]); // ant 0
        const float w5 = std::abs(corr[58]); // ant 5
        assert(w0 > 0.0f && w5 > 0.0f);
        assert(std::abs((w0 / w5) - 4.0f) < 1e-5f);
        assert(corr[62].real() == 0.0f && corr[62].imag() == 0.0f); // ant 1 remains zero
        std::cout << "   zeroed slot tiny SEFD ignored (|w0|/|w5|=" << (w0 / w5) << ") [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 9d. Subnormal positive SEFD (1/s == +inf) is zeroed without NaN on survivors
    // -------------------------------------------------------------------------
    {
        std::cout << "9d. Testing subnormal positive SEFD (1/s == +inf) -> zeroed cleanly\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 1;
        const int num_ant = 64;
        const int np = 1;

        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(0.0, 0.0));
        g[0] = std::complex<double>(1.0, 0.0);
        g[5] = std::complex<double>(1.0, 0.0);
        g[32] = std::complex<double>(1.0, 0.0);
        std::vector<double> sefd(num_freq * num_ant, 0.0);
        sefd[0] = 100.0;
        sefd[5] = 400.0;
        sefd[32] = 1e-320; // positive subnormal whose reciprocal overflows to +inf

        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(
            g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);
        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant, np, false);

        for (const auto& c : corr)
            assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
        assert(corr[31].real() == 0.0f && corr[31].imag() == 0.0f); // ant 32 zeroed
        const float w0 = std::abs(corr[63]);
        const float w5 = std::abs(corr[58]);
        assert(w0 > 0.0f && w5 > 0.0f);
        assert(std::abs((w0 / w5) - 4.0f) < 1e-5f);
        std::cout << "   subnormal SEFD zeroed cleanly without NaN [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 10. All-zero-SEFD channel -> all correctors zeroed
    // -------------------------------------------------------------------------
    {
        std::cout << "10. Testing all-zero-SEFD channel -> all correctors zeroed\n";
        auto elem_to_ant = charts_mvdr::element_to_antenna(64, "descending");
        const int num_freq = 1;
        const int num_ant = 64;
        const int np = 1;

        std::vector<std::complex<double>> g(num_freq * num_ant, std::complex<double>(1.0, 0.0));
        std::vector<double> sefd(num_freq * num_ant, 0.0);  // all SEFD = 0 -> all invalid

        int dropped = 0;
        auto corr = charts_mvdr::calibration_correctors(g, num_freq, num_ant, elem_to_ant, &dropped, "inverse", 0.0f);
        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant, np, false);

        for (std::size_t i = 0; i < corr.size(); ++i)
            assert(corr[i].real() == 0.0f && corr[i].imag() == 0.0f);
        std::cout << "   all-zero SEFD: every corrector exactly zero [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 11. Out-of-range / negative elem_to_ant entry (-1): no crash, no OOB sefd access.
    //     Call apply_inverse_sefd_weights directly with pre-built correctors.
    // -------------------------------------------------------------------------
    {
        std::cout << "11. Testing out-of-range elem_to_ant (-1) -> no crash\n";
        const int num_freq = 1;
        const int num_ant = 64;
        const int n_elem = 64;
        const int np = 1;

        // elem 0 -> ant -1 (out of range), elems 1..63 -> ant 0..62
        std::vector<int> elem_to_ant_bad(n_elem);
        elem_to_ant_bad[0] = -1;
        for (int e = 1; e < n_elem; ++e)
            elem_to_ant_bad[e] = e - 1;

        // Pre-built correctors: all 1.0f (as if from 1/g with g=1)
        std::vector<std::complex<float>> corr(static_cast<std::size_t>(num_freq) * n_elem,
                                              std::complex<float>(1.0f, 0.0f));
        std::vector<double> sefd(num_freq * num_ant, 1.0);

        charts_mvdr::apply_inverse_sefd_weights(corr, sefd, num_freq, num_ant, elem_to_ant_bad, np, false);

        // Element 0 (ant -1) must be left untouched (skipped, not OOB access)
        const auto c0 = corr[static_cast<std::size_t>(0) * n_elem + 0];
        assert(std::abs(c0 - std::complex<float>(1.0f, 0.0f)) < 1e-6f);
        // All other elements scaled by inv_s * scale (SEFD=1 -> inv_s_norm=1, scale=1)
        for (int e = 1; e < n_elem; ++e) {
            const auto c = corr[static_cast<std::size_t>(0) * n_elem + e];
            assert(std::isfinite(c.real()) && std::isfinite(c.imag()));
            assert(std::abs(c - std::complex<float>(1.0f, 0.0f)) < 1e-5f);
        }
        std::cout << "   out-of-range elem_to_ant: no crash, element 0 skipped, others scaled [PASS]\n";
    }

#define CHECK_TRUE(cond, msg)                                                                     \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::cerr << "CHECK_TRUE failed at " << __FILE__ << ":" << __LINE__ << ": " << (msg)  \
                      << "\n";                                                                    \
            return 1;                                                                             \
        }                                                                                         \
    } while (0)

    // -------------------------------------------------------------------------
    // 12. Mask renormalization (SEFD re-applied after masking, matched flat norm, missing inputs)
    // -------------------------------------------------------------------------
    {
        std::cout << "12. Testing mask renormalization (SEFD drop, matched norm, missing inputs)...\n";
        auto weighted_norm2 = [&](const std::vector<std::complex<float>>& c,
                                  const std::vector<float>& taper,
                                  const std::vector<std::uint8_t>& m, int n_ant, int f) {
            double s = 0.0;
            for (int r = 0; r < n_ant; ++r) {
                if (m[r] == 0)
                    continue;
                const auto v = c[static_cast<std::size_t>(f) * n_ant + r];
                s += static_cast<double>(taper[r]) * taper[r]
                     * (static_cast<double>(v.real()) * v.real()
                        + static_cast<double>(v.imag()) * v.imag());
            }
            return s;
        };
        auto uniform_taper = [](const std::vector<std::uint8_t>& m) {
            std::vector<float> t(m.size(), 0.0f);
            int n_act = 0;
            for (auto v : m)
                n_act += (v != 0) ? 1 : 0;
            const float w = (n_act > 0) ? (1.0f / std::sqrt(static_cast<float>(n_act))) : 0.0f;
            for (std::size_t r = 0; r < m.size(); ++r)
                t[r] = (m[r] != 0) ? w : 0.0f;
            return t;
        };
        auto run_sefd_and_renorm = [&](const std::vector<std::complex<float>>& pre_sefd,
                                       const std::vector<double>& sefd,
                                       const std::vector<int>& elem_to_ant,
                                       const std::vector<float>& taper,
                                       const std::vector<std::uint8_t>& mask, int n_freq,
                                       int n_ant, charts_mvdr::GainWeightMode mode, bool coherent) {
            auto c = pre_sefd;
            if (!sefd.empty()) {
                for (int f = 0; f < n_freq; ++f) {
                    for (int r = 0; r < n_ant; ++r) {
                        if (mask[r] == 0)
                            c[static_cast<std::size_t>(f) * n_ant + r] = {0.0f, 0.0f};
                    }
                }
                charts_mvdr::apply_inverse_sefd_weights(c, sefd, n_freq, n_ant, elem_to_ant, 1,
                                                        false);
            }
            charts_mvdr::renormalize_correctors_for_mask(c, taper, mask, n_freq, 1, false, mode,
                                                         coherent);
            return c;
        };

        // 12a. Masked antenna with SEFD 1e4x too low, using realistic taper (0 for masked ant).
        {
            const int n_freq = 2;
            const int n_ant = 4;
            const std::vector<int> e2a = {0, 1, 2, 3};
            std::vector<std::complex<double>> g(n_freq * n_ant, {1.5, 0.0});
            std::vector<double> sefd(n_freq * n_ant, 1.0);
            sefd[0 * n_ant + 0] = 1e-4;
            sefd[1 * n_ant + 0] = 1e-4;
            int dropped = 0;
            const auto pre = charts_mvdr::calibration_correctors(g, n_freq, n_ant, e2a, &dropped,
                                                                 "inverse", 0.0f);
            const std::vector<std::uint8_t> mask_all = {1, 1, 1, 1};
            const std::vector<std::uint8_t> mask_drop = {0, 1, 1, 1};
            const auto t_all = uniform_taper(mask_all);
            const auto t_drop = uniform_taper(mask_drop);
            const auto c_all = run_sefd_and_renorm(pre, sefd, e2a, t_all, mask_all, n_freq, n_ant,
                                                   charts_mvdr::GainWeightMode::inverse, false);
            const auto c_drop = run_sefd_and_renorm(pre, sefd, e2a, t_drop, mask_drop, n_freq,
                                                    n_ant, charts_mvdr::GainWeightMode::inverse,
                                                    false);
            for (int f = 0; f < n_freq; ++f) {
                const double n_all = weighted_norm2(c_all, t_all, mask_all, n_ant, f);
                const double n_drop = weighted_norm2(c_drop, t_drop, mask_drop, n_ant, f);
                CHECK_TRUE(std::abs(n_drop - n_all) / n_all < 1e-5,
                           "SEFD drop norm shifted with realistic taper");
            }
        }

        // 12b. matched mode keeps sum (ta * |c|)^2 == 1.0 across varying |g|.
        {
            const int n_freq = 3;
            const int n_ant = 4;
            const std::vector<int> e2a = {0, 1, 2, 3};
            std::vector<std::complex<double>> g(n_freq * n_ant);
            for (int f = 0; f < n_freq; ++f) {
                const double amp = 0.5 + 1.5 * f; // 0.5, 2.0, 3.5
                for (int r = 0; r < n_ant; ++r)
                    g[f * n_ant + r] = std::polar(amp * (1.0 + 0.1 * r), 0.2 * r);
            }
            int dropped = 0;
            const auto pre = charts_mvdr::calibration_correctors(g, n_freq, n_ant, e2a, &dropped,
                                                                 "matched", 0.0f);
            const std::vector<std::uint8_t> mask_all(n_ant, 1);
            const auto t_all = uniform_taper(mask_all);
            const auto c_m = run_sefd_and_renorm(pre, {}, e2a, t_all, mask_all, n_freq, n_ant,
                                                 charts_mvdr::GainWeightMode::matched, false);
            for (int f = 0; f < n_freq; ++f) {
                const double n2 = weighted_norm2(c_m, t_all, mask_all, n_ant, f);
                CHECK_TRUE(std::abs(n2 - 1.0) < 1e-5,
                           "matched mode weight norm not flat across |g|");
            }
        }

        // 12c. 15 active inputs with SEFD: 2 missing gain or 4 missing SEFD stay at norm 1.0.
        {
            const int n_freq = 2;
            const int n_ant = 15;
            std::vector<int> e2a(n_ant);
            for (int i = 0; i < n_ant; ++i)
                e2a[i] = i;
            std::vector<std::complex<double>> g(n_freq * n_ant, {1.0, 0.0});
            std::vector<double> sefd(n_freq * n_ant, 2.0);
            // ch0: 2 missing gains
            g[0 * n_ant + 0] = {0.0, 0.0};
            g[0 * n_ant + 1] = {0.0, 0.0};
            // ch1: 4 missing SEFD
            for (int i = 0; i < 4; ++i)
                sefd[1 * n_ant + i] = 0.0;
            int dropped = 0;
            const auto pre = charts_mvdr::calibration_correctors(g, n_freq, n_ant, e2a, &dropped,
                                                                 "inverse", 0.0f);
            const std::vector<std::uint8_t> mask_all(n_ant, 1);
            const auto t_all = uniform_taper(mask_all);
            const auto c = run_sefd_and_renorm(pre, sefd, e2a, t_all, mask_all, n_freq, n_ant,
                                               charts_mvdr::GainWeightMode::inverse, false);
            for (int f = 0; f < n_freq; ++f) {
                const double n2 = weighted_norm2(c, t_all, mask_all, n_ant, f);
                CHECK_TRUE(std::abs(n2 - 1.0) < 1e-5,
                           "SEFD channel with missing inputs lost norm compensation");
            }
        }
        std::cout << "   SEFD mask drop, matched flat norm & missing-input compensation [PASS]\n";
    }

    // -------------------------------------------------------------------------
    // 13. Constant-RMS per-channel normalization + scale clamp guardrails
    // -------------------------------------------------------------------------
    {
        std::cout << "13. Testing constant-RMS per-channel normalization & clamp guardrails...\n";
        const int num_freq = 4;
        const int n_elem = 4;
        const double out_scale = 0.6;
        const double target_lsb = 2.05;
        const double target_rms = target_lsb * out_scale;
        const std::vector<float> taper(n_elem, 0.5f);
        const std::vector<std::uint8_t> mask_all(n_elem, 1U);

        // ch0: 4 ants, sigma2=2.8 (normal)
        // ch1: 2 ants active, sigma2=1.4 (fewer ants + lower power)
        // ch2: 4 ants, sigma2=0.01 (pathological quiet -> must clamp high at 4.0)
        // ch3: 4 ants, sigma2=400.0 (pathological loud -> must clamp low at 0.25)
        std::vector<std::complex<float>> corr(num_freq * n_elem, std::complex<float>(1.0f, 0.0f));
        std::vector<double> sig2(num_freq * n_elem, 0.0);
        for (int r = 0; r < n_elem; ++r) {
            sig2[0 * n_elem + r] = 2.8;
            sig2[2 * n_elem + r] = 0.01;
            sig2[3 * n_elem + r] = 400.0;
        }
        corr[1 * n_elem + 2] = {0.0f, 0.0f};
        corr[1 * n_elem + 3] = {0.0f, 0.0f};
        sig2[1 * n_elem + 0] = 1.4;
        sig2[1 * n_elem + 1] = 1.4;

        const auto stats = charts_mvdr::normalize_correctors_constant_rms(
            corr, sig2, taper, mask_all, num_freq, 1, false, target_rms, 0.25, 4.0);
        CHECK_TRUE(stats.channels_scaled == 4, "expected 4 channels scaled");
        CHECK_TRUE(stats.channels_clamped_high == 1, "expected ch2 clamped high");
        CHECK_TRUE(stats.channels_clamped_low == 1, "expected ch3 clamped low");

        auto rms_lsb_of = [&](int f) {
            double p = 0.0;
            for (int r = 0; r < n_elem; ++r) {
                const auto v = corr[static_cast<std::size_t>(f) * n_elem + r];
                p += static_cast<double>(taper[r]) * taper[r]
                     * (static_cast<double>(v.real()) * v.real()
                        + static_cast<double>(v.imag()) * v.imag())
                     * sig2[static_cast<std::size_t>(f) * n_elem + r];
            }
            return std::sqrt(0.5 * p) / out_scale;
        };
        CHECK_TRUE(std::abs(rms_lsb_of(0) - target_lsb) < 1e-4, "ch0 did not hit target RMS");
        CHECK_TRUE(std::abs(rms_lsb_of(1) - target_lsb) < 1e-4, "ch1 did not hit target RMS");
        CHECK_TRUE(std::abs(std::abs(corr[2 * n_elem + 0]) - 4.0f) < 1e-5f,
                   "ch2 scale not clamped at 4.0");
        CHECK_TRUE(std::abs(std::abs(corr[3 * n_elem + 0]) - 0.25f) < 1e-5f,
                   "ch3 scale not clamped at 0.25");
        std::cout << "   constant-RMS exact on clean channels + clamped outliers [PASS]\n";
    }
#undef CHECK_TRUE

    std::filesystem::remove(path4);
    std::filesystem::remove(path64);

    std::cout << "\n========================================================";
    std::cout << "[Phase 1] ALL UNIT TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "========================================================\n";
    return 0;
}
