#define BOOST_TEST_MODULE "test_chartsMvdr"

#include "chartsMvdr.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using charts_mvdr::cplx;

namespace {

/// Write a complex64 .npy file of shape (rows, cols), C order.
std::string write_npy(const std::string& name, int rows, int cols, const std::vector<cplx>& v) {
    const std::string path = "/tmp/test_chartsMvdr_" + name + ".npy";
    std::string header = "{'descr': '<c8', 'fortran_order': False, 'shape': ("
                         + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    while ((10 + header.size() + 1) % 64 != 0)
        header += ' ';
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), header.size());
    for (const cplx& c : v) {
        const float re_im[2] = {static_cast<float>(c.real()), static_cast<float>(c.imag())};
        out.write(reinterpret_cast<const char*>(re_im), 8);
    }
    return path;
}

} // namespace

BOOST_AUTO_TEST_CASE(narrow_gains_file_needs_an_antenna_subset) {
    // 2 channels, 4 columns, values tagged by (channel, column)
    std::vector<cplx> v;
    for (int f = 0; f < 2; ++f)
        for (int c = 0; c < 4; ++c)
            v.emplace_back(1.0 + c, 0.5 * f);
    const std::string path = write_npy("narrow", 2, 4, v);

    // No subset: refused, also for the 4-column, 64-input case that used to be mapped
    // onto a fixed antenna set.
    BOOST_CHECK_THROW(charts_mvdr::load_gains_npy(path, 0, 2, 64), std::runtime_error);
    BOOST_CHECK_THROW(charts_mvdr::load_gains_npy(path, 0, 2, 8), std::runtime_error);
    // Subset of the wrong size, repeated or out of range: refused.
    BOOST_CHECK_THROW(charts_mvdr::load_gains_npy(path, 0, 2, 64, {0, 1, 32}), std::runtime_error);
    BOOST_CHECK_THROW(charts_mvdr::load_gains_npy(path, 0, 2, 64, {0, 1, 1, 33}),
                      std::runtime_error);
    BOOST_CHECK_THROW(charts_mvdr::load_gains_npy(path, 0, 2, 64, {0, 1, 32, 64}),
                      std::runtime_error);

    const std::vector<int> subset = {0, 1, 32, 33};
    const auto g = charts_mvdr::load_gains_npy(path, 1, 1, 64, subset);
    BOOST_REQUIRE_EQUAL(g.size(), 64u);
    for (int a = 0; a < 64; ++a) {
        int col = -1;
        for (int c = 0; c < 4; ++c)
            if (subset[c] == a)
                col = c;
        if (col < 0)
            BOOST_CHECK_EQUAL(std::abs(g[a]), 0.0);
        else
            BOOST_CHECK_SMALL(std::abs(g[a] - cplx(1.0 + col, 0.5)), 1e-6);
    }
    std::remove(path.c_str());
}

BOOST_AUTO_TEST_CASE(full_width_gains_file) {
    std::vector<cplx> v;
    for (int c = 0; c < 8; ++c)
        v.emplace_back(c, -c);
    const std::string path = write_npy("full", 1, 8, v);
    const auto g = charts_mvdr::load_gains_npy(path, 0, 1, 8);
    for (int a = 0; a < 8; ++a)
        BOOST_CHECK_SMALL(std::abs(g[a] - cplx(a, -a)), 1e-6);
    const auto gc = charts_mvdr::load_gains_npy(path, 0, 1, 8, {}, true);
    for (int a = 0; a < 8; ++a)
        BOOST_CHECK_SMALL(std::abs(gc[a] - cplx(a, a)), 1e-6);
    // A full-width file with a permutation subset is placed by the subset.
    const auto gp = charts_mvdr::load_gains_npy(path, 0, 1, 8, {7, 6, 5, 4, 3, 2, 1, 0});
    for (int a = 0; a < 8; ++a)
        BOOST_CHECK_SMALL(std::abs(gp[a] - cplx(7 - a, a - 7)), 1e-6);
    std::remove(path.c_str());
}

BOOST_AUTO_TEST_CASE(interpolate_missing_gains_recovers_a_delay) {
    // Antenna 0: one turn per 42 channels (the phase wraps across the band, but changes by
    // less than pi across the gap, the condition for unwrapping) and linear amplitude, missing
    // at both edges and in a block. The rule is exact for the phase everywhere and for the
    // amplitude inside the solved range; at the edges it keeps the amplitude of the nearest
    // solved channel.
    // Antenna 1: no solution at all; antenna 2: a single solved channel.
    const int F = 64, A = 3;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<cplx> truth(F), g(static_cast<std::size_t>(F) * A, cplx(nan, nan));
    for (int f = 0; f < F; ++f) {
        truth[f] = std::polar(2.0 + 0.01 * f, -2.0 * M_PI * f / 42.0 + 0.7);
        const bool missing = f < 3 || f > 58 || (f >= 20 && f < 37);
        if (!missing)
            g[f * A + 0] = truth[f];
    }
    g[10 * A + 2] = cplx(1.0, 1.0);
    const int changed = charts_mvdr::interpolate_missing_gains(g, F, A);
    BOOST_CHECK_EQUAL(changed, 3 + 5 + 17);
    for (int f = 0; f < F; ++f) {
        const int nearest = f < 3 ? 3 : (f > 58 ? 58 : f);
        BOOST_CHECK_SMALL(std::remainder(std::arg(g[f * A + 0]) - std::arg(truth[f]), 2 * M_PI),
                          1e-9);
        BOOST_CHECK_SMALL(std::abs(g[f * A + 0]) - std::abs(truth[nearest]), 1e-9);
        BOOST_CHECK(std::isnan(g[f * A + 1].real()));
        if (f != 10)
            BOOST_CHECK(std::isnan(g[f * A + 2].real()));
    }
}
