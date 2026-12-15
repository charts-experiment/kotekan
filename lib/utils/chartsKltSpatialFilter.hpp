#ifndef CHARTS_KLT_SPATIAL_FILTER_HPP
#define CHARTS_KLT_SPATIAL_FILTER_HPP

#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"

#include <array>
#include <complex>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace charts_klt {

using cplx = std::complex<double>;

enum class SpatialFilterMode {
    KLT_PROTECTED = 0, // Smallwood et al. (2026) QR protected subspace + Andrew et al. (2026) KLT
    KLT_ONLY = 1,      // Unprotected Andrew et al. (2026) KLT
    OSP_ONLY = 2       // Pure orthogonal subspace projection (no background whitening)
};

SpatialFilterMode parse_spatial_filter_mode(const std::string& name);
const char* spatial_filter_mode_to_string(SpatialFilterMode mode);

struct KltSpatialFilterParams {
    int num_elements = 64;
    int num_freq = 336;
    int block_size = 2;
    double samples_per_frame = 15360.0;
    std::vector<double> freqs_hz;                  // [num_freq]
    std::vector<double> pos_x_m, pos_y_m, pos_z_m; // [num_elements] in raw element order
    std::vector<cplx> gains;                       // empty or [num_freq * num_elements] (v_obs = g v)

    SpatialFilterMode mode = SpatialFilterMode::KLT_PROTECTED;
    bool hard_null_rfi_modes = true;
    double rfi_eigenvalue_ratio_threshold = 10.0;
    double mode_eigenvalue_ratio_threshold = 6.0;
    int max_null_modes = 4;
    double diagonal_loading = 0.05;
    double max_wng_db = 6.0;
    double min_valid_sample_fraction = 0.10;

    bool protect_sun = true;
    bool protect_tracked_beams = true;
    std::vector<std::pair<double, double>> protected_dirs_lm;
    std::vector<std::pair<double, double>> protected_celestial_ra_dec_deg;

    double site_lat_deg = kotekan::charts::constants::charts_caren_lat_deg;
    double site_lon_deg = kotekan::charts::constants::charts_caren_lon_deg;
};

struct KltDiagnostics {
    int num_active_channels = 0;
    int max_nulled_modes = 0;
    double max_eig_ratio = 0.0;
    bool sun_above_horizon = false;
    double sun_l = 0.0;
    double sun_m = 0.0;
    int num_protected_sources = 0;
};

/**
 * @brief Full Hermitian eigendecomposition A = V * diag(evals) * V^H.
 *        Eigenvalues are returned in descending order (evals[0] >= evals[1] >= ...).
 *        A (n x n, row-major) is overwritten. evecs is row-major n x n with eigenvectors in columns.
 */
bool hermitian_eigendecompose(std::vector<cplx>& A, int n, std::vector<double>& evals,
                              std::vector<cplx>& evecs);

/**
 * @brief Full complex Householder QR decomposition of S (n x p, row-major) with column-rank guard.
 *        Produces orthonormal Q_prot (n x r) spanning the protected subspace and orthonormal
 *        complement B (n x (n - r)) such that B^H * Q_prot = 0.
 * @return Effective protected rank r (0 <= r <= min(p, n / 2)).
 */
int complex_qr_full(const std::vector<cplx>& S, int n, int p, std::vector<cplx>& Q_prot,
                    std::vector<cplx>& B, double rank_tol = 1.0e-10);

/**
 * @brief Compute Solar direction cosines (l, m, n) at Carén/site from UNIX UTC seconds.
 * @return true if Sun is above horizon (n > 0).
 */
bool compute_sun_direction(double utc_unix_s, double lat_deg, double lon_deg, double& l, double& m,
                           double& n);

/**
 * @brief Convert celestial (RA, Dec) in degrees at UNIX UTC seconds to direction cosines (l, m, n).
 */
void celestial_to_lmn(double ra_deg, double dec_deg, double utc_unix_s, double lat_deg,
                      double lon_deg, double& l, double& m, double& n);

class KltSpatialFilterEngine {
public:
    explicit KltSpatialFilterEngine(const KltSpatialFilterParams& params);

    const KltSpatialFilterParams& params() const {
        return p_;
    }
    void update_params(const KltSpatialFilterParams& new_params);

    std::size_t vis_elements_per_frame() const {
        return ints_per_freq_ * static_cast<std::size_t>(p_.num_freq);
    }

    /**
     * @brief Solve per-channel KLT + Protected Subspace spatial filter operators K(f) from
     *        exact int64 accumulated Astron correlation matrices and per-channel valid sample counts.
     */
    bool solve_from_accumulated(
        const std::vector<int64_t>& vis_sum, const std::vector<uint64_t>& valid_samples_per_freq,
        std::size_t num_frames_accumulated, const std::vector<std::uint8_t>& active_ant_mask,
        const std::vector<std::array<double, 3>>& dynamic_protected_lmn, double utc_unix_s,
        kotekan::charts_fast_slow::SpatialFilterSnapshot& out_snap, KltDiagnostics& out_diag) const;

private:
    KltSpatialFilterParams p_;
    std::size_t ints_per_freq_ = 0;
};

} // namespace charts_klt

#endif // CHARTS_KLT_SPATIAL_FILTER_HPP
