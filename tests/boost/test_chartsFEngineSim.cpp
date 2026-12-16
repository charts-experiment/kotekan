#define BOOST_TEST_MODULE "test_chartsFEngineSim"

#include "Config.hpp"
#include "StageFactory.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsConstants.hpp"
#include "chartsMetadata.hpp"
#include "kotekanLoggingFixture.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

inline std::complex<double> decode_fengine_x(std::uint8_t byte) {
    int re = static_cast<int>((byte >> 4) & 0x0Fu);
    int im = static_cast<int>(byte & 0x0Fu);
    if (re >= 8)
        re -= 16;
    if (im >= 8)
        im -= 16;
    return std::complex<double>(static_cast<double>(re), static_cast<double>(im));
}

} // namespace

BOOST_AUTO_TEST_CASE(fengine_sim_writes_int4x2_high_nibble_real_and_positive_sky_sign) {
    chartsMetadata metadata_dummy;
    constexpr int n_elem = 64;
    constexpr int n_freq = 8;
    constexpr int n_time = 16;
    constexpr double freq_start_mhz = 350.0;
    constexpr double delta_freq_mhz = 0.3;
    constexpr double spacing_m = kotekan::charts::constants::charts_default_spacing_m;
    constexpr double site_lat_deg = kotekan::charts::constants::charts_caren_lat_deg;

    // "vela" has dec = -45.176 deg -> m0 = sin(-45.176 - (-33.421)) < 0 (off-zenith).
    const double m0 = std::sin((-45.176 - site_lat_deg) * (M_PI / 180.0));

    auto pool = metadataPool::create(8, sizeof(chartsMetadata), "charts_pool", "chartsMetadata");
    Buffer out_buf(2, static_cast<std::size_t>(n_time) * n_freq * n_elem, pool, "out", "standard",
                   0, false, false, std::vector<int>{}, true);

    kotekan::bufferContainer buffers;
    buffers.add_buffer(out_buf.buffer_name, &out_buf);
    out_buf.register_consumer("test");

    kotekan::Config config;
    nlohmann::json cfg = {
        {"cpu_affinity", {0}},
        {"log_level", "ERROR"},
        {"sim",
         {{"out_buf", "out"},
          {"scenario", "vela_no_noise"},
          {"use_noise", false},
          {"num_elements", n_elem},
          {"num_local_freq", n_freq},
          {"samples_per_data_set", n_time},
          {"num_frames", 1},
          {"freq_start_mhz", freq_start_mhz},
          {"delta_freq_mhz", delta_freq_mhz},
          {"spacing_m", spacing_m},
          {"site_lat_deg", site_lat_deg}}},
    };
    config.update_config(cfg);

    auto makers = kotekan::StageFactoryRegistry::get_registered_stages();
    std::unique_ptr<kotekan::Stage> stage(makers.at("chartsFEngineSim")->create(config, "/sim", buffers));
    stage->start();

    int frame_id = 0;
    uint8_t* raw = out_buf.wait_for_full_frame("test", frame_id);
    BOOST_REQUIRE(raw != nullptr);

    auto meta = get_charts_metadata(&out_buf, frame_id);
    BOOST_REQUIRE(meta != nullptr);
    BOOST_CHECK(meta->type == kotekan::int4x2);
    BOOST_CHECK_EQUAL(meta->dims, 3);
    BOOST_CHECK_EQUAL(meta->dim[0], n_time);
    BOOST_CHECK_EQUAL(meta->dim[1], n_freq);
    BOOST_CHECK_EQUAL(meta->dim[2], n_elem);
    BOOST_CHECK_EQUAL(std::string(meta->dim_name[0]), "T");
    BOOST_CHECK_EQUAL(std::string(meta->dim_name[1]), "F");
    BOOST_CHECK_EQUAL(std::string(meta->dim_name[2]), "E");

    // Check beamformed power at (+l0=0, +m0) vs mirrored (-l0=0, -m0) using analysis convention:
    // v = conj(x) = exp(-i k p . s0) and steering exp(+i k p . s_steer) in descending element order.
    double p_true = 0.0;
    double p_mirror = 0.0;
    const double c_light = kotekan::charts::constants::speed_of_light_m_per_s;

    for (int t = 0; t < n_time; ++t) {
        for (int f = 0; f < n_freq; ++f) {
            const double freq_hz = (freq_start_mhz + f * delta_freq_mhz) * 1e6;
            const double k = 2.0 * M_PI * freq_hz / c_light;
            std::complex<double> b_true(0.0, 0.0), b_mirror(0.0, 0.0);
            for (int r = 0; r < n_elem; ++r) {
                const int a = (n_elem - 1) - r;
                const int col = a & 7;
                const int row = a >> 3;
                const double px = -static_cast<double>(col) * spacing_m;
                const double py = static_cast<double>(row) * spacing_m;
                (void)px;
                const std::uint8_t byte = raw[(static_cast<std::size_t>(t) * n_freq + f) * n_elem + r];
                const std::complex<double> v = std::conj(decode_fengine_x(byte));
                b_true += v * std::polar(1.0, k * py * m0);
                b_mirror += v * std::polar(1.0, k * py * (-m0));
            }
            p_true += std::norm(b_true);
            p_mirror += std::norm(b_mirror);
        }
    }

    // Coherent amplitude per spectrum = N_elem * 3.0 -> power ~ (64 * 3)^2 = 36864.
    const double mean_p_true = p_true / (n_time * n_freq);
    const double mean_p_mirror = p_mirror / (n_time * n_freq);
    BOOST_CHECK_GT(mean_p_true, 0.9 * (64.0 * 3.0) * (64.0 * 3.0));
    BOOST_CHECK_GT(mean_p_true, 10.0 * mean_p_mirror);

    out_buf.mark_frame_empty("test", frame_id);
    out_buf.send_shutdown_signal();
    stage->stop();
    stage->join();
}
