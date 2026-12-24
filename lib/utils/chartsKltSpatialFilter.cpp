#include "chartsKltSpatialFilter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace charts_klt {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kHoursToRad = kPi / 12.0;

bool tridiagonal_ql_with_vecs(std::vector<double>& d, std::vector<double>& e, std::vector<cplx>& U,
                              int n) {
    if (n <= 0)
        return true;
    e[static_cast<std::size_t>(n) - 1] = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= eps * dd)
                    break;
            }
            if (m != l) {
                if (iter++ >= 300) {
                    return false;
                }
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                int i = m - 1;
                for (; i >= l; --i) {
                    const double f = s * e[i];
                    const double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;

                    // Accumulate Givens rotation onto unitary columns U[:, i] and U[:, i+1]
                    for (int row = 0; row < n; ++row) {
                        const cplx ui = U[static_cast<std::size_t>(row) * n + i];
                        const cplx ui1 = U[static_cast<std::size_t>(row) * n + (i + 1)];
                        U[static_cast<std::size_t>(row) * n + (i + 1)] = s * ui + c * ui1;
                        U[static_cast<std::size_t>(row) * n + i] = c * ui - s * ui1;
                    }
                }
                if (r == 0.0 && i >= l)
                    continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    return true;
}

inline cplx astron_entry_scaled(const int64_t* base, int bs, int ey, int ex, double scale) {
    const int ry = ey / bs;
    const int py = ey % bs;
    const int rx = ex / bs;
    const int px = ex % bs;
    // cudaShuffleAstron swaps live INT4X2 (low=Re, high=Im) into (high=Re, low=Im) before
    // TCCorrelator, so TCCorrelator stores S_ij = conj(R_ij); negate imag to recover R_ij = sum v_i conj(v_j).
    if (ry >= rx) {
        const std::size_t blk = static_cast<std::size_t>(ry) * (ry + 1) / 2 + rx;
        const std::size_t idx = ((blk * bs + py) * bs + px) * 2;
        return cplx(static_cast<double>(base[idx]), -static_cast<double>(base[idx + 1])) * scale;
    }
    const std::size_t blk = static_cast<std::size_t>(rx) * (rx + 1) / 2 + ry;
    const std::size_t idx = ((blk * bs + px) * bs + py) * 2;
    return cplx(static_cast<double>(base[idx]), static_cast<double>(base[idx + 1])) * scale;
}

double median_of_copy(std::vector<double> vals) {
    if (vals.empty())
        return 0.0;
    const std::size_t n = vals.size();
    const std::size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    const double m1 = vals[mid];
    if (n & 1U)
        return m1;
    std::nth_element(vals.begin(), vals.begin() + (mid - 1), vals.end());
    return 0.5 * (m1 + vals[mid - 1]);
}

} // namespace

SpatialFilterMode parse_spatial_filter_mode(const std::string& name) {
    if (name == "klt_only" || name == "klt")
        return SpatialFilterMode::KLT_ONLY;
    if (name == "osp_only" || name == "osp")
        return SpatialFilterMode::OSP_ONLY;
    return SpatialFilterMode::KLT_PROTECTED;
}

const char* spatial_filter_mode_to_string(SpatialFilterMode mode) {
    switch (mode) {
        case SpatialFilterMode::KLT_ONLY:
            return "klt_only";
        case SpatialFilterMode::OSP_ONLY:
            return "osp_only";
        case SpatialFilterMode::KLT_PROTECTED:
        default:
            return "klt_protected";
    }
}

bool hermitian_eigendecompose(std::vector<cplx>& A, int n, std::vector<double>& evals,
                              std::vector<cplx>& evecs) {
    if (n <= 0 || A.size() < static_cast<std::size_t>(n) * n) {
        return false;
    }

    // Enforce exact Hermitian symmetry and check finiteness.
    for (int i = 0; i < n; ++i) {
        const cplx diag = A[static_cast<std::size_t>(i) * n + i];
        if (!std::isfinite(diag.real()))
            return false;
        A[static_cast<std::size_t>(i) * n + i] = cplx(diag.real(), 0.0);
        for (int j = i + 1; j < n; ++j) {
            const cplx aij = A[static_cast<std::size_t>(i) * n + j];
            const cplx aji = A[static_cast<std::size_t>(j) * n + i];
            if (!std::isfinite(aij.real()) || !std::isfinite(aij.imag()) || !std::isfinite(aji.real())
                || !std::isfinite(aji.imag())) {
                return false;
            }
            const cplx sym = 0.5 * (aij + std::conj(aji));
            A[static_cast<std::size_t>(i) * n + j] = sym;
            A[static_cast<std::size_t>(j) * n + i] = std::conj(sym);
        }
    }

    std::vector<cplx> U(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        U[static_cast<std::size_t>(i) * n + i] = cplx(1.0, 0.0);
    }

    std::vector<cplx> v(n), p(n), w(n);
    for (int k = 0; k < n - 2; ++k) {
        const int m = n - k - 1;
        double xnorm2 = 0.0;
        for (int j = 0; j < m; ++j) {
            xnorm2 += std::norm(A[static_cast<std::size_t>(k + 1 + j) * n + k]);
        }
        const double xnorm = std::sqrt(xnorm2);
        if (xnorm == 0.0)
            continue;

        const cplx x0 = A[static_cast<std::size_t>(k + 1) * n + k];
        const cplx phase = (std::abs(x0) > 0.0) ? (x0 / std::abs(x0)) : cplx(1.0, 0.0);
        const cplx alpha = -phase * xnorm;

        for (int j = 0; j < m; ++j) {
            v[j] = A[static_cast<std::size_t>(k + 1 + j) * n + k];
        }
        v[0] -= alpha;

        double vnorm2 = 0.0;
        for (int j = 0; j < m; ++j) {
            vnorm2 += std::norm(v[j]);
        }
        if (vnorm2 == 0.0)
            continue;
        const double inv_vnorm = 1.0 / std::sqrt(vnorm2);
        for (int j = 0; j < m; ++j) {
            v[j] *= inv_vnorm;
        }

        for (int i = 0; i < m; ++i) {
            cplx s = 0.0;
            const cplx* row = &A[static_cast<std::size_t>(k + 1 + i) * n + (k + 1)];
            for (int j = 0; j < m; ++j) {
                s += row[j] * v[j];
            }
            p[i] = s;
        }
        cplx K = 0.0;
        for (int i = 0; i < m; ++i) {
            K += std::conj(v[i]) * p[i];
        }
        const double Kr = K.real();
        for (int i = 0; i < m; ++i) {
            w[i] = p[i] - Kr * v[i];
        }
        for (int i = 0; i < m; ++i) {
            cplx* row = &A[static_cast<std::size_t>(k + 1 + i) * n + (k + 1)];
            const cplx vi = v[i];
            const cplx wi = w[i];
            for (int j = 0; j <= i; ++j) {
                row[j] -= 2.0 * (vi * std::conj(w[j]) + wi * std::conj(v[j]));
            }
        }
        for (int i = 0; i < m; ++i) {
            A[static_cast<std::size_t>(k + 1 + i) * n + (k + 1 + i)] =
                cplx(A[static_cast<std::size_t>(k + 1 + i) * n + (k + 1 + i)].real(), 0.0);
            for (int j = 0; j < i; ++j) {
                A[static_cast<std::size_t>(k + 1 + j) * n + (k + 1 + i)] =
                    std::conj(A[static_cast<std::size_t>(k + 1 + i) * n + (k + 1 + j)]);
            }
        }
        A[static_cast<std::size_t>(k + 1) * n + k] = alpha;
        A[static_cast<std::size_t>(k) * n + (k + 1)] = std::conj(alpha);
        for (int j = 1; j < m; ++j) {
            A[static_cast<std::size_t>(k + 1 + j) * n + k] = cplx(0.0, 0.0);
            A[static_cast<std::size_t>(k) * n + (k + 1 + j)] = cplx(0.0, 0.0);
        }

        // Accumulate U <- U * (I - 2 v v^H)
        for (int row = 0; row < n; ++row) {
            cplx u_dot = 0.0;
            cplx* u_row = &U[static_cast<std::size_t>(row) * n + (k + 1)];
            for (int j = 0; j < m; ++j) {
                u_dot += u_row[j] * v[j];
            }
            const cplx two_dot = 2.0 * u_dot;
            for (int j = 0; j < m; ++j) {
                u_row[j] -= two_dot * std::conj(v[j]);
            }
        }
    }

    // Diagonal phase transformation D_phi turning complex Hermitian tridiagonal into real symmetric
    // tridiagonal: (D_phi^H T D_phi)_{i+1, i} = |T_{i+1, i}|, while U <- U * D_phi.
    std::vector<cplx> phi(n, cplx(1.0, 0.0));
    for (int i = 0; i < n - 1; ++i) {
        const cplx sub = A[static_cast<std::size_t>(i + 1) * n + i];
        const double mag = std::abs(sub);
        phi[i + 1] = (mag > 0.0) ? (phi[i] * (sub / mag)) : phi[i];
    }
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            U[static_cast<std::size_t>(row) * n + col] *= phi[col];
        }
    }

    std::vector<double> d(n, 0.0);
    std::vector<double> e(n, 0.0);
    for (int i = 0; i < n; ++i) {
        d[i] = A[static_cast<std::size_t>(i) * n + i].real();
    }
    for (int i = 0; i < n - 1; ++i) {
        e[i] = std::abs(A[static_cast<std::size_t>(i + 1) * n + i]);
    }

    if (!tridiagonal_ql_with_vecs(d, e, U, n))
        return false;

    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return d[a] > d[b]; });

    evals.resize(n);
    evecs.assign(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
    for (int col = 0; col < n; ++col) {
        const int src = order[col];
        evals[col] = d[src];
        for (int row = 0; row < n; ++row) {
            evecs[static_cast<std::size_t>(row) * n + col] =
                U[static_cast<std::size_t>(row) * n + src];
        }
    }
    return true;
}

int complex_qr_full(const std::vector<cplx>& S, int n, int p, std::vector<cplx>& Q_prot,
                    std::vector<cplx>& B, double rank_tol) {
    if (n <= 0) {
        Q_prot.clear();
        B.clear();
        return 0;
    }

    std::vector<cplx> Q(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        Q[static_cast<std::size_t>(i) * n + i] = cplx(1.0, 0.0);
    }

    if (p <= 0 || S.size() < static_cast<std::size_t>(n) * p) {
        Q_prot.clear();
        B = std::move(Q);
        return 0;
    }

    std::vector<cplx> W = S;
    double frob2 = 0.0;
    for (int i = 0; i < n * p; ++i) {
        frob2 += std::norm(W[i]);
    }
    const double cutoff = rank_tol * std::max(1.0, std::sqrt(frob2));

    const int max_protected_rank = std::max(0, std::min(p, n / 2));
    int r = 0;

    std::vector<cplx> v(n);
    for (int col = 0; col < p && r < max_protected_rank; ++col) {
        const int m = n - r;
        double norm2 = 0.0;
        for (int j = 0; j < m; ++j) {
            norm2 += std::norm(W[static_cast<std::size_t>(r + j) * p + col]);
        }
        const double col_norm = std::sqrt(norm2);
        if (!std::isfinite(col_norm) || col_norm <= cutoff) {
            continue;
        }

        const cplx x0 = W[static_cast<std::size_t>(r) * p + col];
        const cplx phase = (std::abs(x0) > 0.0) ? (x0 / std::abs(x0)) : cplx(1.0, 0.0);
        const cplx alpha = -phase * col_norm;

        v[0] = x0 - alpha;
        for (int j = 1; j < m; ++j) {
            v[j] = W[static_cast<std::size_t>(r + j) * p + col];
        }
        double vnorm2 = 0.0;
        for (int j = 0; j < m; ++j) {
            vnorm2 += std::norm(v[j]);
        }
        if (vnorm2 <= 0.0) {
            continue;
        }
        const double inv_v = 1.0 / std::sqrt(vnorm2);
        for (int j = 0; j < m; ++j) {
            v[j] *= inv_v;
        }

        // Apply H = I - 2 v v^H from the left to remaining columns of W
        for (int c = col; c < p; ++c) {
            cplx dot = 0.0;
            for (int j = 0; j < m; ++j) {
                dot += std::conj(v[j]) * W[static_cast<std::size_t>(r + j) * p + c];
            }
            const cplx two_dot = 2.0 * dot;
            for (int j = 0; j < m; ++j) {
                W[static_cast<std::size_t>(r + j) * p + c] -= two_dot * v[j];
            }
        }

        // Apply H from the right to Q
        for (int row = 0; row < n; ++row) {
            cplx q_dot = 0.0;
            cplx* q_row = &Q[static_cast<std::size_t>(row) * n + r];
            for (int j = 0; j < m; ++j) {
                q_dot += q_row[j] * v[j];
            }
            const cplx two_dot = 2.0 * q_dot;
            for (int j = 0; j < m; ++j) {
                q_row[j] -= two_dot * std::conj(v[j]);
            }
        }

        ++r;
    }

    Q_prot.assign(static_cast<std::size_t>(n) * r, cplx(0.0, 0.0));
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < r; ++col) {
            Q_prot[static_cast<std::size_t>(row) * r + col] =
                Q[static_cast<std::size_t>(row) * n + col];
        }
    }

    const int n_comp = n - r;
    B.assign(static_cast<std::size_t>(n) * n_comp, cplx(0.0, 0.0));
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n_comp; ++col) {
            B[static_cast<std::size_t>(row) * n_comp + col] =
                Q[static_cast<std::size_t>(row) * n + (r + col)];
        }
    }
    return r;
}

void celestial_to_lmn(double ra_deg, double dec_deg, double utc_unix_s, double lat_deg,
                      double lon_deg, double& l, double& m, double& n) {
    const double lst_hours = kotekan::charts::constants::lst_hours_from_unix(utc_unix_s, lon_deg);
    const double ha_rad = lst_hours * kHoursToRad - ra_deg * kDegToRad;
    const double dec_rad = dec_deg * kDegToRad;
    const double lat_rad = lat_deg * kDegToRad;

    const double sin_dec = std::sin(dec_rad);
    const double cos_dec = std::cos(dec_rad);
    const double sin_lat = std::sin(lat_rad);
    const double cos_lat = std::cos(lat_rad);
    const double cos_ha = std::cos(ha_rad);
    const double sin_ha = std::sin(ha_rad);

    l = -cos_dec * sin_ha;
    m = cos_lat * sin_dec - sin_lat * cos_dec * cos_ha;
    const double n_alt = sin_lat * sin_dec + cos_lat * cos_dec * cos_ha;
    n = n_alt;
}

bool compute_sun_direction(double utc_unix_s, double lat_deg, double lon_deg, double& l, double& m,
                           double& n) {
    // Low-precision solar coordinates (Astronomical Almanac, < 0.01 deg accuracy)
    const double d = utc_unix_s / 86400.0 - kotekan::charts::constants::j2000_epoch_offset_days;
    const double mean_lon_deg = std::fmod(280.460 + 0.9856474 * d, 360.0);
    const double g_rad = std::fmod(357.528 + 0.9856003 * d, 360.0) * kDegToRad;
    const double ecl_lon_rad =
        (mean_lon_deg + 1.915 * std::sin(g_rad) + 0.020 * std::sin(2.0 * g_rad)) * kDegToRad;
    const double obliq_rad = (23.439 - 0.0000004 * d) * kDegToRad;

    const double sin_lam = std::sin(ecl_lon_rad);
    const double cos_lam = std::cos(ecl_lon_rad);
    const double ra_rad = std::atan2(std::cos(obliq_rad) * sin_lam, cos_lam);
    const double dec_rad = std::asin(std::sin(obliq_rad) * sin_lam);

    double ra_deg = ra_rad / kDegToRad;
    if (ra_deg < 0.0)
        ra_deg += 360.0;
    const double dec_deg = dec_rad / kDegToRad;

    celestial_to_lmn(ra_deg, dec_deg, utc_unix_s, lat_deg, lon_deg, l, m, n);
    return (n > 0.0) && ((l * l + m * m) <= 1.0);
}

KltSpatialFilterEngine::KltSpatialFilterEngine(const KltSpatialFilterParams& params) : p_(params) {
    update_params(params);
}

void KltSpatialFilterEngine::update_params(const KltSpatialFilterParams& new_params) {
    if (new_params.num_elements <= 0 || new_params.num_freq <= 0 || new_params.block_size <= 0
        || (new_params.num_elements % new_params.block_size) != 0) {
        throw std::invalid_argument("charts_klt: invalid num_elements/num_freq/block_size");
    }
    if (static_cast<int>(new_params.freqs_hz.size()) != new_params.num_freq) {
        throw std::invalid_argument("charts_klt: freqs_hz length must match num_freq");
    }
    if (static_cast<int>(new_params.pos_x_m.size()) != new_params.num_elements
        || static_cast<int>(new_params.pos_y_m.size()) != new_params.num_elements) {
        throw std::invalid_argument("charts_klt: positions length must match num_elements");
    }
    if (!new_params.gains.empty()
        && static_cast<int>(new_params.gains.size())
               != new_params.num_freq * new_params.num_elements) {
        throw std::invalid_argument("charts_klt: gains length must match num_freq * num_elements");
    }
    p_ = new_params;
    const int n_rec = p_.num_elements / p_.block_size;
    ints_per_freq_ = static_cast<std::size_t>(n_rec) * (n_rec + 1) / 2
                     * static_cast<std::size_t>(p_.block_size)
                     * static_cast<std::size_t>(p_.block_size) * 2;
}

bool KltSpatialFilterEngine::solve_from_accumulated(
    const std::vector<int64_t>& vis_sum, const std::vector<uint64_t>& valid_samples_per_freq,
    std::size_t num_frames_accumulated, const std::vector<std::uint8_t>& active_ant_mask,
    const std::vector<std::array<double, 3>>& dynamic_protected_lmn, double utc_unix_s,
    kotekan::charts_fast_slow::SpatialFilterSnapshot& out_snap, KltDiagnostics& out_diag) const {

    const int F = p_.num_freq;
    const int N = p_.num_elements;
    if (num_frames_accumulated == 0
        || vis_sum.size() < ints_per_freq_ * static_cast<std::size_t>(F)) {
        return false;
    }

    out_snap.num_freq = F;
    out_snap.num_elements = N;
    out_snap.max_wng_linear =
        static_cast<float>(std::pow(10.0, std::max(0.0, p_.max_wng_db) / 10.0));
    out_snap.operators_re_im.assign(static_cast<std::size_t>(F) * N * N * 2, 0.0f);
    out_snap.channel_active.assign(static_cast<std::size_t>(F), 0);
    out_snap.channel_nulled_modes.assign(static_cast<std::size_t>(F), 0);
    out_snap.channel_eig_ratio.assign(static_cast<std::size_t>(F), 1.0f);

    out_diag = KltDiagnostics{};

    // Assemble list of protected sky directions (l, m, n)
    std::vector<std::array<double, 3>> protected_lmn;
    if (p_.mode != SpatialFilterMode::KLT_ONLY) {
        if (p_.protect_sun) {
            double sl = 0.0, sm = 0.0, sn = 0.0;
            if (compute_sun_direction(utc_unix_s, p_.site_lat_deg, p_.site_lon_deg, sl, sm, sn)) {
                out_diag.sun_above_horizon = true;
                out_diag.sun_l = sl;
                out_diag.sun_m = sm;
                protected_lmn.push_back({sl, sm, sn});
            }
        }
        for (const auto& lm : p_.protected_dirs_lm) {
            const double tsq = lm.first * lm.first + lm.second * lm.second;
            if (tsq <= 1.0) {
                protected_lmn.push_back({lm.first, lm.second, std::sqrt(1.0 - tsq)});
            }
        }
        for (const auto& rd : p_.protected_celestial_ra_dec_deg) {
            double cl = 0.0, cm = 0.0, cn = 0.0;
            celestial_to_lmn(rd.first, rd.second, utc_unix_s, p_.site_lat_deg, p_.site_lon_deg,
                             cl, cm, cn);
            if (cn > 0.0 && (cl * cl + cm * cm) <= 1.0) {
                protected_lmn.push_back({cl, cm, cn});
            }
        }
        if (p_.protect_tracked_beams) {
            for (const auto& d : dynamic_protected_lmn) {
                if (d[2] > 0.0 && (d[0] * d[0] + d[1] * d[1]) <= 1.0001) {
                    protected_lmn.push_back(d);
                }
            }
        }
    }
    out_diag.num_protected_sources = static_cast<int>(protected_lmn.size());

    const double nominal_total_samples =
        static_cast<double>(num_frames_accumulated) * std::max(1.0, p_.samples_per_frame);
    const double min_valid_samples =
        std::max(static_cast<double>(N), p_.min_valid_sample_fraction * nominal_total_samples);

    std::vector<int> idx;
    std::vector<cplx> inv_g;
    idx.reserve(static_cast<std::size_t>(N));
    inv_g.reserve(static_cast<std::size_t>(N));
    std::vector<cplx> F_cal;
    std::vector<double> d_inv;
    std::vector<cplx> C_norm;
    std::vector<cplx> Q_prot;
    std::vector<cplx> B;
    std::vector<cplx> R_perp;
    std::vector<cplx> T_tmp;
    std::vector<double> evals;
    std::vector<cplx> V;
    std::vector<cplx> U_perp;
    std::vector<cplx> K_norm;

    for (int f = 0; f < F; ++f) {
        const double valid_samples =
            (f < static_cast<int>(valid_samples_per_freq.size()))
                ? static_cast<double>(valid_samples_per_freq[static_cast<std::size_t>(f)])
                : nominal_total_samples;

        if (valid_samples < min_valid_samples) {
            continue;
        }

        const double scale = 1.0 / valid_samples;
        const int64_t* f_vis = vis_sum.data() + static_cast<std::size_t>(f) * ints_per_freq_;

        // Select elements that are unmasked, calibrated (if gains supplied), and have live power
        // using direct diagonal lookups (O(N) instead of unpacking N^2).
        idx.clear();
        inv_g.clear();
        for (int e = 0; e < N; ++e) {
            if (!active_ant_mask.empty() && e < static_cast<int>(active_ant_mask.size())
                && active_ant_mask[static_cast<std::size_t>(e)] == 0) {
                continue;
            }
            const double auto_p = astron_entry_scaled(f_vis, p_.block_size, e, e, scale).real();
            if (!std::isfinite(auto_p) || auto_p <= 1.0e-12) {
                continue;
            }
            cplx ig(1.0, 0.0);
            if (!p_.gains.empty()) {
                const cplx g = p_.gains[static_cast<std::size_t>(f) * N + e];
                const double ag = std::abs(g);
                if (!std::isfinite(g.real()) || !std::isfinite(g.imag()) || !std::isnormal(ag)
                    || ag <= 1.0e-30) {
                    continue;
                }
                ig = 1.0 / g;
            }
            idx.push_back(e);
            inv_g.push_back(ig);
        }

        const int n = static_cast<int>(idx.size());
        if (n < 4) {
            continue;
        }

        // Form gain-calibrated covariance F_cal = G^-1 R G^-H directly on active pairs only.
        F_cal.assign(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
        for (int i = 0; i < n; ++i) {
            const int ei = idx[i];
            for (int j = i; j < n; ++j) {
                const int ej = idx[j];
                const cplx val = astron_entry_scaled(f_vis, p_.block_size, ei, ej, scale)
                                 * inv_g[i] * std::conj(inv_g[j]);
                if (i == j) {
                    F_cal[static_cast<std::size_t>(i) * n + i] =
                        cplx(std::max(0.0, val.real()), 0.0);
                } else {
                    const cplx val_ji = astron_entry_scaled(f_vis, p_.block_size, ej, ei, scale)
                                        * inv_g[j] * std::conj(inv_g[i]);
                    const cplx sym = 0.5 * (val + std::conj(val_ji));
                    F_cal[static_cast<std::size_t>(i) * n + j] = sym;
                    F_cal[static_cast<std::size_t>(j) * n + i] = std::conj(sym);
                }
            }
        }

        // Smallwood et al. (2026) §4.1/5.3 diagonal normalization: C_norm = D^-1 F_cal D^-1
        d_inv.resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            const double diag_ii = F_cal[static_cast<std::size_t>(i) * n + i].real();
            d_inv[i] = 1.0 / std::sqrt(std::max(diag_ii, 1.0e-12));
        }

        C_norm.resize(static_cast<std::size_t>(n) * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                C_norm[static_cast<std::size_t>(i) * n + j] =
                    F_cal[static_cast<std::size_t>(i) * n + j] * (d_inv[i] * d_inv[j]);
            }
        }

        // Protected subspace QR decomposition in normalized coordinates
        const int p_src = static_cast<int>(protected_lmn.size());
        Q_prot.clear();
        B.clear();
        int r = 0;

        if (p_src > 0 && p_.mode != SpatialFilterMode::KLT_ONLY) {
            const double k_wave = kotekan::charts::constants::two_pi * p_.freqs_hz[f]
                                  / kotekan::charts::constants::speed_of_light_m_per_s;
            std::vector<cplx> S_hat(static_cast<std::size_t>(n) * p_src);
            for (int s_idx = 0; s_idx < p_src; ++s_idx) {
                const double sl = protected_lmn[s_idx][0];
                const double sm = protected_lmn[s_idx][1];
                const double sn = protected_lmn[s_idx][2];
                for (int i = 0; i < n; ++i) {
                    const int e = idx[i];
                    const double pz =
                        (e < static_cast<int>(p_.pos_z_m.size())) ? p_.pos_z_m[e] : 0.0;
                    const double delay_m = p_.pos_x_m[e] * sl + p_.pos_y_m[e] * sm + pz * sn;
                    const cplx steer = std::polar(1.0, -k_wave * delay_m);
                    S_hat[static_cast<std::size_t>(i) * p_src + s_idx] = steer * d_inv[i];
                }
            }
            r = complex_qr_full(S_hat, n, p_src, Q_prot, B);
        }

        const int n_comp = n - r;
        if (n_comp < 2) {
            continue;
        }

        // Restricted covariance R_perp = B^H C_norm B (n_comp x n_comp)
        if (r == 0) {
            R_perp = C_norm;
        } else {
            T_tmp.assign(static_cast<std::size_t>(n) * n_comp, cplx(0.0, 0.0));
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < n; ++k) {
                    const cplx cik = C_norm[static_cast<std::size_t>(i) * n + k];
                    for (int j = 0; j < n_comp; ++j) {
                        T_tmp[static_cast<std::size_t>(i) * n_comp + j] +=
                            cik * B[static_cast<std::size_t>(k) * n_comp + j];
                    }
                }
            }
            R_perp.assign(static_cast<std::size_t>(n_comp) * n_comp, cplx(0.0, 0.0));
            for (int i = 0; i < n_comp; ++i) {
                for (int k = 0; k < n; ++k) {
                    const cplx bki_conj = std::conj(B[static_cast<std::size_t>(k) * n_comp + i]);
                    for (int j = 0; j < n_comp; ++j) {
                        R_perp[static_cast<std::size_t>(i) * n_comp + j] +=
                            bki_conj * T_tmp[static_cast<std::size_t>(k) * n_comp + j];
                    }
                }
            }
        }

        if (!hermitian_eigendecompose(R_perp, n_comp, evals, V)) {
            continue;
        }

        const double eig_tol = n_comp * std::numeric_limits<double>::epsilon();
        const double raw_med = median_of_copy(evals);
        if (!std::isfinite(evals[0]) || !(evals[0] > 0.0) || !(raw_med > eig_tol * evals[0])) {
            continue;
        }
        const double lambda_med = raw_med;
        const double eig_ratio = evals[0] / lambda_med;
        out_snap.channel_eig_ratio[static_cast<std::size_t>(f)] = static_cast<float>(eig_ratio);
        out_diag.max_eig_ratio = std::max(out_diag.max_eig_ratio, eig_ratio);

        // Selective channel gating: clean channels stay untouched (DAS)
        if (eig_ratio <= p_.rfi_eigenvalue_ratio_threshold) {
            continue;
        }

        const int max_k = std::max(1, std::min(p_.max_null_modes, n_comp - 1));
        int k_null = 1;
        for (int m = 1; m < max_k; ++m) {
            if (evals[m] > p_.mode_eigenvalue_ratio_threshold * lambda_med) {
                ++k_null;
            } else {
                break;
            }
        }

        const double eps = std::max(p_.diagonal_loading, 1.0e-6) * lambda_med;
        const double prot_weight = 1.0 / (lambda_med + eps);

        // Map orthogonal-complement eigenvectors back to normalized full space: U_perp = B * V
        if (r == 0) {
            U_perp = std::move(V);
        } else {
            U_perp.assign(static_cast<std::size_t>(n) * n_comp, cplx(0.0, 0.0));
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < n_comp; ++k) {
                    const cplx bik = B[static_cast<std::size_t>(i) * n_comp + k];
                    for (int m = 0; m < n_comp; ++m) {
                        U_perp[static_cast<std::size_t>(i) * n_comp + m] +=
                            bik * V[static_cast<std::size_t>(k) * n_comp + m];
                    }
                }
            }
        }

        // Build HPD background precision matrix K_norm = prot_weight * I_n + sub-threshold whitening.
        // Protected subspace Q_prot is initialized with prot_weight so bright protected sources
        // (Sun, tracked beams) never trigger self-nulling.
        K_norm.assign(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
        for (int i = 0; i < n; ++i) {
            K_norm[static_cast<std::size_t>(i) * n + i] = cplx(prot_weight, 0.0);
        }
        if (p_.mode != SpatialFilterMode::OSP_ONLY) {
            for (int m = k_null; m < n_comp; ++m) {
                const double w_m = 1.0 / (std::max(evals[m], 0.0) + eps) - prot_weight;
                if (std::abs(w_m) <= 1.0e-18) {
                    continue;
                }
                for (int i = 0; i < n; ++i) {
                    const cplx uim = U_perp[static_cast<std::size_t>(i) * n_comp + m];
                    K_norm[static_cast<std::size_t>(i) * n + i] +=
                        cplx(w_m * std::norm(uim), 0.0);
                    for (int j = i + 1; j < n; ++j) {
                        const cplx delta_ij =
                            w_m * uim * std::conj(U_perp[static_cast<std::size_t>(j) * n_comp + m]);
                        K_norm[static_cast<std::size_t>(i) * n + j] += delta_ij;
                        K_norm[static_cast<std::size_t>(j) * n + i] += std::conj(delta_ij);
                    }
                }
            }
        }

        // Reconstruct each full-space RFI mode r_m = sqrt(delta_m) * u_m + Q_prot * Q_prot^H C_norm u_m / sqrt(delta_m)
        // (C_prot * B = 0 guarantees protected sources contribute 0 to r_m) and apply exact
        // Sherman-Morrison rank-1 updates so protected beams can cancel off-axis RFI sidelobes.
        const double inv_gamma =
            (p_.mode == SpatialFilterMode::OSP_ONLY || p_.hard_null_rfi_modes) ? 1.0e-4 : 1.0;
        std::vector<cplx> u_m(n), cu(n), alpha_q(r), q_m(n), r_m(n), z_vec(n);
        for (int m = 0; m < k_null; ++m) {
            const double delta_m = std::max(evals[m] - lambda_med, 1.0e-12 * lambda_med);
            const double sqrt_delta = std::sqrt(delta_m);
            for (int i = 0; i < n; ++i) {
                u_m[i] = U_perp[static_cast<std::size_t>(i) * n_comp + m];
                r_m[i] = sqrt_delta * u_m[i];
            }
            if (r > 0) {
                for (int i = 0; i < n; ++i) {
                    cplx acc(0.0, 0.0);
                    const cplx* c_row = &C_norm[static_cast<std::size_t>(i) * n];
                    for (int j = 0; j < n; ++j) {
                        acc += c_row[j] * u_m[j];
                    }
                    cu[i] = acc;
                }
                for (int q = 0; q < r; ++q) {
                    cplx dot(0.0, 0.0);
                    for (int i = 0; i < n; ++i) {
                        dot += std::conj(Q_prot[static_cast<std::size_t>(i) * r + q]) * cu[i];
                    }
                    alpha_q[q] = dot / sqrt_delta;
                }
                double q_norm2 = 0.0;
                for (int i = 0; i < n; ++i) {
                    cplx acc(0.0, 0.0);
                    for (int q = 0; q < r; ++q) {
                        acc += Q_prot[static_cast<std::size_t>(i) * r + q] * alpha_q[q];
                    }
                    q_m[i] = acc;
                    q_norm2 += std::norm(acc);
                }
                const double max_q_norm = 10.0 * sqrt_delta;
                if (q_norm2 > max_q_norm * max_q_norm && q_norm2 > 0.0) {
                    const double q_scale = max_q_norm / std::sqrt(q_norm2);
                    for (int i = 0; i < n; ++i) {
                        q_m[i] *= q_scale;
                    }
                }
                for (int i = 0; i < n; ++i) {
                    r_m[i] += q_m[i];
                }
            }

            for (int i = 0; i < n; ++i) {
                cplx acc(0.0, 0.0);
                const cplx* k_row = &K_norm[static_cast<std::size_t>(i) * n];
                for (int j = 0; j < n; ++j) {
                    acc += k_row[j] * r_m[j];
                }
                z_vec[i] = acc;
            }
            cplx rz(0.0, 0.0);
            for (int i = 0; i < n; ++i) {
                rz += std::conj(r_m[i]) * z_vec[i];
            }
            const double denom = inv_gamma + rz.real();
            if (std::isfinite(denom) && denom > 1.0e-18) {
                const double inv_denom = 1.0 / denom;
                for (int i = 0; i < n; ++i) {
                    const cplx zi = z_vec[i];
                    K_norm[static_cast<std::size_t>(i) * n + i] = cplx(
                        std::max(0.0, K_norm[static_cast<std::size_t>(i) * n + i].real()
                                          - inv_denom * std::norm(zi)),
                        0.0);
                    for (int j = i + 1; j < n; ++j) {
                        const cplx upd = inv_denom * zi * std::conj(z_vec[j]);
                        K_norm[static_cast<std::size_t>(i) * n + j] -= upd;
                        K_norm[static_cast<std::size_t>(j) * n + i] -= std::conj(upd);
                    }
                }
            }
        }

        // Rescale K_cal = (lambda_med + eps) * D^-1 K_norm D^-1 so eigenvalues stay O(1) in FP32.
        const double norm_scale = lambda_med + eps;
        std::size_t op_base = static_cast<std::size_t>(f) * N * N * 2;

        for (int i = 0; i < n; ++i) {
            const int ei = idx[i];
            for (int j = i; j < n; ++j) {
                const int ej = idx[j];
                const cplx k_ij = K_norm[static_cast<std::size_t>(i) * n + j]
                                  * (norm_scale * d_inv[i] * d_inv[j]);
                const std::size_t off_ij = op_base + (static_cast<std::size_t>(ei) * N + ej) * 2;
                if (i == j) {
                    out_snap.operators_re_im[off_ij] = static_cast<float>(k_ij.real());
                    out_snap.operators_re_im[off_ij + 1] = 0.0f;
                } else {
                    out_snap.operators_re_im[off_ij] = static_cast<float>(k_ij.real());
                    out_snap.operators_re_im[off_ij + 1] = static_cast<float>(k_ij.imag());
                    const std::size_t off_ji =
                        op_base + (static_cast<std::size_t>(ej) * N + ei) * 2;
                    out_snap.operators_re_im[off_ji] = static_cast<float>(k_ij.real());
                    out_snap.operators_re_im[off_ji + 1] = static_cast<float>(-k_ij.imag());
                }
            }
        }

        out_snap.channel_active[static_cast<std::size_t>(f)] = 1;
        out_snap.channel_nulled_modes[static_cast<std::size_t>(f)] = static_cast<std::uint8_t>(k_null);
        out_diag.num_active_channels++;
        out_diag.max_nulled_modes = std::max(out_diag.max_nulled_modes, k_null);
    }

    return true;
}

} // namespace charts_klt
