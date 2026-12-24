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

/// One correlation frame in the cudaCorrelatorAstron layout (block size 2) from integer
/// covariances R[f] (n x n, R_ij = sum v_i conj(v_j)); the kernel stores S = conj(R).
std::vector<int32_t> astron_frame(const std::vector<std::vector<cplx>>& R, int n) {
    const int bs = 2, n_rec = n / bs, n_blk = n_rec * (n_rec + 1) / 2;
    std::vector<int32_t> out;
    for (const auto& Rf : R) {
        std::vector<int32_t> ch(static_cast<std::size_t>(n_blk) * bs * bs * 2);
        for (int ry = 0; ry < n_rec; ++ry)
            for (int rx = 0; rx <= ry; ++rx)
                for (int py = 0; py < bs; ++py)
                    for (int px = 0; px < bs; ++px) {
                        const std::size_t blk = static_cast<std::size_t>(ry) * (ry + 1) / 2 + rx;
                        const std::size_t idx = ((blk * bs + py) * bs + px) * 2;
                        const cplx r = Rf[(ry * bs + py) * n + rx * bs + px];
                        ch[idx] = static_cast<int32_t>(std::lround(r.real()));
                        ch[idx + 1] = static_cast<int32_t>(std::lround(-r.imag()));
                    }
        out.insert(out.end(), ch.begin(), ch.end());
    }
    return out;
}

charts_mvdr::MvdrParams four_element_params(int num_freq) {
    charts_mvdr::MvdrParams p;
    p.num_elements = 4;
    p.num_freq = num_freq;
    p.samples_per_frame = 1.0;
    for (int f = 0; f < num_freq; ++f)
        p.freqs_hz.push_back(400e6 + 0.3e6 * f);
    p.pos_x_m = {0.0, -0.6, 0.0, -0.6};
    p.pos_y_m = {0.0, 0.0, 0.6, 0.6};
    p.beam_l = {0.1, -0.3};
    p.beam_m = {0.2, 0.0};
    return p;
}

/// Eigenvalues {2, 3, 3, 6}: block [[5, 1+i], [1-i, 4]] (eigenvalues 6, 3) and diag(3, 2).
std::vector<cplx> known_covariance() {
    std::vector<cplx> R(16, cplx(0.0, 0.0));
    R[0] = 5.0;
    R[1] = cplx(1.0, 1.0);
    R[4] = cplx(1.0, -1.0);
    R[5] = 4.0;
    R[10] = 3.0;
    R[15] = 2.0;
    return R;
}

std::vector<uint8_t> weights_of(const charts_mvdr::MvdrEngine& e, int64_t frame) {
    std::vector<uint8_t> w(e.weights_frame_size());
    e.write_weights(w.data(), frame, 1);
    return w;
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

BOOST_AUTO_TEST_CASE(interpolate_missing_gains_pi_step_after_wraps) {
    // Quarter-turn gains (as tools/apply_test_gains.py in charts-mvdr writes): the phase
    // advances by pi/2 per channel, wrapping twice, then the two solved channels around a gap
    // differ by exactly +pi. numpy.unwrap takes a +pi step as +pi, so the gap is filled
    // through phase 0 (gain +2 in the middle). Differences taken from the corrected phases
    // (the rule before this test) round the step to slightly more than pi and fill the gap
    // through pi instead (gain -2).
    const int F = 20, gap0 = 10, gap1 = 12;
    const cplx q[4] = {cplx(2, 0), cplx(0, 2), cplx(-2, 0), cplx(0, -2)};
    std::vector<cplx> g(F);
    for (int f = 0; f < gap0; ++f)
        g[f] = q[(f + 2) % 4]; // channel 9 has phase -pi/2
    for (int f = gap0; f <= gap1; ++f)
        g[f] = cplx(std::numeric_limits<double>::quiet_NaN(), 0.0);
    for (int f = gap1 + 1; f < F; ++f)
        g[f] = q[(f - gap1) % 4]; // channel 13 has phase +pi/2
    BOOST_CHECK_EQUAL(charts_mvdr::interpolate_missing_gains(g, F, 1), 3);
    BOOST_CHECK_SMALL(std::abs(g[gap0] - std::polar(2.0, -M_PI / 4)), 1e-12);
    BOOST_CHECK_SMALL(std::abs(g[gap0 + 1] - cplx(2.0, 0.0)), 1e-12);
    BOOST_CHECK_SMALL(std::abs(g[gap1] - std::polar(2.0, M_PI / 4)), 1e-12);
}

BOOST_AUTO_TEST_CASE(loading_ref_min_uses_the_smallest_eigenvalue) {
    BOOST_CHECK(charts_mvdr::parse_loading_ref("min") == charts_mvdr::LoadingRef::min);
    BOOST_CHECK_THROW(charts_mvdr::parse_loading_ref("median"), std::invalid_argument);
    const auto frame = astron_frame({known_covariance()}, 4);
    const std::vector<const int32_t*> window = {frame.data(), frame.data()};
    // delta = 3 in all three engines
    auto p_min = four_element_params(1), p_noise = p_min, p_abs = p_min;
    p_min.loading_ref = charts_mvdr::LoadingRef::min;
    p_min.loading = 1.5;
    p_noise.loading_ref = charts_mvdr::LoadingRef::noise;
    p_noise.loading = 1.0;
    p_abs.loading_ref = charts_mvdr::LoadingRef::absolute;
    p_abs.loading = 3.0;
    charts_mvdr::MvdrEngine e_min(p_min), e_noise(p_noise), e_abs(p_abs);
    BOOST_REQUIRE(e_min.update(window));
    BOOST_REQUIRE(e_noise.update(window));
    BOOST_REQUIRE(e_abs.update(window));
    const auto w_min = weights_of(e_min, 0), w_noise = weights_of(e_noise, 0),
               w_abs = weights_of(e_abs, 0);
    const float* a = reinterpret_cast<const float*>(w_min.data() + 16);
    const float* b = reinterpret_cast<const float*>(w_noise.data() + 16);
    const float* c = reinterpret_cast<const float*>(w_abs.data() + 16);
    for (int i = 0; i < 2 * 2 * 4; ++i) {
        BOOST_CHECK_SMALL(a[i] - c[i], 1e-6f);
        BOOST_CHECK_SMALL(b[i] - c[i], 1e-6f);
    }
}

BOOST_AUTO_TEST_CASE(a_failed_channel_does_not_block_the_others) {
    // Channel 1 has F = 0 (all samples blanked); with loading_ref min, delta = 0 there and the
    // Cholesky factorization fails. Channel 0 must still get weights.
    auto p = four_element_params(2);
    p.loading_ref = charts_mvdr::LoadingRef::min;
    p.loading = 1.0;
    const std::vector<cplx> zero(16, cplx(0.0, 0.0));
    const auto good = astron_frame({known_covariance(), known_covariance()}, 4);
    const auto blank = astron_frame({known_covariance(), zero}, 4);
    std::vector<float> power(2 * 2 * 2);
    const float* mvdr = power.data() + 2 * 2; // plane 1: [freq][beam]

    charts_mvdr::MvdrEngine e(p);
    BOOST_CHECK(e.update({blank.data(), blank.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 1);
    BOOST_CHECK(e.has_weights());
    e.beam_power(good.data(), power.data());
    BOOST_CHECK(std::isfinite(mvdr[0]) && std::isfinite(mvdr[1]));
    BOOST_CHECK(std::isnan(mvdr[2]) && std::isnan(mvdr[3]));

    // Weights from a good window, then a blanked one: channel 1 keeps the previous weights.
    BOOST_REQUIRE(e.update({good.data(), good.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 0);
    const auto w_good = weights_of(e, 0);
    BOOST_CHECK(e.update({blank.data(), blank.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 1);
    const auto w_after = weights_of(e, 0);
    BOOST_CHECK(w_good == w_after); // channel 0 recomputed from the same F, channel 1 kept

    // Every channel failing leaves the weights unchanged and reports it.
    const auto all_blank = astron_frame({zero, zero}, 4);
    BOOST_CHECK(!e.update({all_blank.data(), all_blank.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 2);
    BOOST_CHECK(weights_of(e, 0) == w_good);
}

BOOST_AUTO_TEST_CASE(loading_ref_noise_clamps_negative_median_on_rank_deficient_F) {
    // Covariance with negative median eigenvalue must clamp loading delta to >= 0 rather than
    // adding a negative diagonal load; once positive definite, weights and beam powers are finite
    // and MVDR power stays <= DFT power.
    auto p = four_element_params(1);
    p.loading_ref = charts_mvdr::LoadingRef::noise;
    p.loading = 10.0;
    charts_mvdr::MvdrEngine e(p);

    std::vector<cplx> R_indef(16, 0.0);
    R_indef[0] = 100.0;
    R_indef[5] = 0.0;
    R_indef[10] = -2.0;
    R_indef[15] = -2.0;
    const auto frame_indef = astron_frame({R_indef}, 4);
    BOOST_CHECK(!e.update({frame_indef.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 1);

    const std::vector<cplx> v = {cplx(10.0, 0.0), cplx(7.0, 7.0), cplx(-3.0, 9.0), cplx(5.0, -8.0)};
    std::vector<cplx> R(16, 0.0);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            R[i * 4 + j] = v[i] * std::conj(v[j]) + (i == j ? 2.0 : 0.0);
    const auto frame_pd = astron_frame({R}, 4);
    BOOST_REQUIRE(e.update({frame_pd.data()}));
    BOOST_CHECK_EQUAL(e.failed_channels(), 0);
    std::vector<float> pwr(2 * 1 * e.num_beams(), 0.0f);
    e.beam_power(frame_pd.data(), pwr.data());
    for (int b = 0; b < e.num_beams(); ++b) {
        const float dft_b = pwr[b];
        const float mvdr_b = pwr[e.num_beams() + b];
        BOOST_CHECK(std::isfinite(dft_b) && dft_b > 0.0f);
        BOOST_CHECK(std::isfinite(mvdr_b) && mvdr_b > 0.0f);
        BOOST_CHECK(mvdr_b <= dft_b + 1e-4f);
    }
}

BOOST_AUTO_TEST_CASE(loading_ref_min_and_noise_reject_rounding_noise_singular_F) {
    // Reproduce PR #94 review case: 16 inputs where 1 input gives only zeros while keeping its
    // gain. With loading_ref: min, rounding noise in the zero eigenvalue must not pass Cholesky.
    const int N = 16;
    const int F = 200;
    charts_mvdr::MvdrParams p;
    p.num_elements = N;
    p.num_freq = F;
    p.samples_per_frame = 1.0;
    for (int f = 0; f < F; ++f)
        p.freqs_hz.push_back(400e6 + 0.3e6 * f);
    p.pos_x_m.resize(N);
    p.pos_y_m.resize(N);
    for (int a = 0; a < N; ++a) {
        p.pos_x_m[a] = -0.6 * (a % 4);
        p.pos_y_m[a] = 0.6 * (a / 4);
    }
    p.beam_l = {0.1, -0.2};
    p.beam_m = {0.15, 0.0};
    p.gains.assign(static_cast<std::size_t>(F) * N, cplx(1.0, 0.0));
    p.loading = 1.0;

    // Non-trivial gains so Fm = G^-1 R G^-H introduces rounding noise in the zero eigenvalue.
    std::vector<std::vector<cplx>> R_one_dead(F, std::vector<cplx>(N * N, cplx(0.0, 0.0)));
    std::vector<std::vector<cplx>> R_many_dead(F, std::vector<cplx>(N * N, cplx(0.0, 0.0)));
    uint64_t seed = 123456789ULL;
    auto next_u = [&]() -> double {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(seed >> 11) * (1.0 / 9007199254740992.0) - 0.5;
    };
    for (int f = 0; f < F; ++f) {
        for (int a = 0; a < N; ++a) {
            const double amp = 0.5 + (a + 1) * 0.1 + 0.01 * (f % 7);
            const double ph = 0.37 * a + 0.19 * f;
            p.gains[static_cast<std::size_t>(f) * N + a] = std::polar(amp, ph);
        }
        // Rank-15 covariance with dead input 7 (exact zeros in raw R) and slight random rotation.
        for (int k = 0; k < 20; ++k) {
            std::vector<cplx> v(N, cplx(0.0, 0.0));
            for (int a = 0; a < N; ++a) {
                if (a == 7)
                    continue;
                v[a] = cplx(std::round(10.0 * next_u()), std::round(10.0 * next_u()));
            }
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    const cplx c = v[i] * std::conj(v[j]);
                    R_one_dead[f][i * N + j] += c;
                    if (i < 7 && j < 7)
                        R_many_dead[f][i * N + j] += c;
                }
        }
    }
    const auto frame_one_dead = astron_frame(R_one_dead, N);
    const auto frame_many_dead = astron_frame(R_many_dead, N);

    // 1) loading_ref: min with 1 dead input -> 0 of F channels get weights.
    p.loading_ref = charts_mvdr::LoadingRef::min;
    charts_mvdr::MvdrEngine e_min(p);
    BOOST_CHECK(!e_min.update({frame_one_dead.data()}));
    BOOST_CHECK_EQUAL(e_min.failed_channels(), F);
    BOOST_CHECK(!e_min.has_weights());

    // 2) loading_ref: noise with > half inputs dead (median eigenvalue at rounding level) -> 0/F.
    p.loading_ref = charts_mvdr::LoadingRef::noise;
    charts_mvdr::MvdrEngine e_noise_many(p);
    BOOST_CHECK(!e_noise_many.update({frame_many_dead.data()}));
    BOOST_CHECK_EQUAL(e_noise_many.failed_channels(), F);
    BOOST_CHECK(!e_noise_many.has_weights());

    // 3) Default loading_ref: noise with only 1 dead input -> unaffected (all F channels succeed).
    charts_mvdr::MvdrEngine e_noise_one(p);
    BOOST_CHECK(e_noise_one.update({frame_one_dead.data()}));
    BOOST_CHECK_EQUAL(e_noise_one.failed_channels(), 0);
    BOOST_CHECK(e_noise_one.has_weights());

    // 4) Direct cholesky_solve rejects rotated rank-deficient PSD matrix (rounding-noise pivot).
    // Build Q * diag(100, 50, 20, 0) * Q^H via a complex Householder reflection so no row is zero.
    std::vector<cplx> A_sing(16, cplx(0.0, 0.0));
    const std::vector<double> lam = {100.0, 50.0, 20.0, 0.0};
    std::vector<cplx> u = {cplx(1.0, 0.5), cplx(-0.7, 1.1), cplx(0.9, -0.3), cplx(0.4, 0.8)};
    double un2 = 0.0;
    for (const auto& z : u)
        un2 += std::norm(z);
    std::vector<cplx> Q(16, cplx(0.0, 0.0));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            Q[i * 4 + j] = (i == j ? 1.0 : 0.0) - (2.0 / un2) * u[i] * std::conj(u[j]);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                A_sing[i * 4 + j] += lam[k] * Q[i * 4 + k] * std::conj(Q[j * 4 + k]);
    std::vector<cplx> B(4, cplx(1.0, 0.0));
    BOOST_CHECK(!charts_mvdr::cholesky_solve(A_sing, B, 4, 1));

    // Also verify loading == 0.0 on a non-axis-aligned rank-deficient covariance fails via
    // cholesky_solve's rounding tolerance.
    auto p0 = four_element_params(1);
    p0.loading_ref = charts_mvdr::LoadingRef::min;
    p0.loading = 0.0;
    std::vector<cplx> R_rank1(16, cplx(0.0, 0.0));
    const std::vector<cplx> vr = {cplx(10, 1), cplx(11, -3), cplx(-9, 7), cplx(8, 8)};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            R_rank1[i * 4 + j] = vr[i] * std::conj(vr[j]);
    const auto f_rank1 = astron_frame({R_rank1}, 4);
    charts_mvdr::MvdrEngine e_zero(p0);
    BOOST_CHECK(!e_zero.update({f_rank1.data()}));
    BOOST_CHECK_EQUAL(e_zero.failed_channels(), 1);
}
