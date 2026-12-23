/**
 * @file
 * @brief Correlation-domain DFT and MVDR beams for CHARTS (no Kotekan dependencies).
 *
 * Shared by the chartsMVDRBeams stage. Reference implementation:
 * charts-mvdr, charts_mvdr/stage_reference.py (run_stage); the two are compared with a
 * floating-point tolerance, not an exact match.
 *
 * Conventions:
 *  - Input frames are cudaCorrelatorAstron output: int32 (re, im) pairs with shape
 *    (freq, num_blocks, block_size, block_size, 2), blocks over the lower block triangle in
 *    row-major order (block index ry * (ry + 1) / 2 + rx), entry [py][px] of block (ry, rx)
 *    for elements (ry * block_size + py, rx * block_size + px). The kernel stores
 *    S_ij = sum conj(v_i) v_j; this code uses R_ij = conj(S_ij) = sum v_i conj(v_j).
 *  - Steering vector d_n = exp(-j 2 pi f (l x_n + m y_n) / c).
 *  - Gains files follow charts-utils format >= 2 (cal_pipeline_gpu): voltage-domain gains
 *    v_obs = g_v v stored directly (conjugate_gains = false, the default). Legacy format-1
 *    files stored conj(g_v) from conjugated GPU visibilities and require conjugate_gains = true.
 *    Covariances are corrected as G_v^-1 R G_v^-H. Elements with a non-finite or zero gain
 *    in a channel are left out of that channel (zero weight).
 *  - MVDR: w = (F + delta I)^-1 d / (d^H (F + delta I)^-1 d), DFT: w = d / N.
 *  - WNG = N ||w||^2 (0 dB for DFT, higher is worse), N = usable elements in the channel.
 */
#ifndef CHARTS_MVDR_HPP
#define CHARTS_MVDR_HPP

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace charts_mvdr {

using cplx = std::complex<double>;

enum class LoadingRef { noise, min, trace, absolute };

LoadingRef parse_loading_ref(const std::string& name);

enum class GainWeightMode { inverse, phase_only, matched };

GainWeightMode parse_gain_weight_mode(const std::string& name);
std::string gain_weight_mode_to_string(GainWeightMode mode);

struct MvdrParams {
    int num_elements = 0;
    int num_freq = 0;
    int block_size = 2;
    double samples_per_frame = 1.0;
    std::vector<double> freqs_hz;         // num_freq
    std::vector<double> pos_x_m, pos_y_m; // num_elements
    std::vector<double> beam_l, beam_m;   // num_beams
    double loading = 10.0;
    LoadingRef loading_ref = LoadingRef::noise;
    std::vector<cplx> gains; // empty (unity) or num_freq * num_elements
};

/// Frame indices k with guard < |k - t| <= half_window inside [0, last_index].
std::vector<int64_t> window_indices(int64_t t, int64_t last_index, int half_window, int guard);

/// Read complex gains from a NumPy .npy file of shape (n_freq_file, num_elements), or
/// (n_freq_file, n_cols) with an antenna_subset of n_cols distinct logical antennas (column
/// j holds antenna antenna_subset[j]), dtype complex64 or complex128, little-endian, C order.
/// Any other shape throws. Returns channels [first_channel, first_channel + num_freq)
/// row-major for all num_elements antennas; antennas outside the subset get gain 0 (dropped).
/// When conjugate_gains is false (default), reads format-2 voltage-domain gains
/// (v_obs = g v) directly; set true only for legacy format-1 charts-utils files that
/// stored conj(g_v).
std::vector<cplx> load_gains_npy(const std::string& path, int first_channel, int num_freq,
                                 int num_elements,
                                 const std::vector<int>& antenna_subset = {},
                                 bool conjugate_gains = false);

/// Fill missing gains (non-finite or zero) of gains [freq][antenna] in place, per antenna, along
/// the channel index: amplitude and unwrapped phase linear between solved channels; outside
/// the solved range the amplitude of the nearest solved channel and the phase of a straight
/// line fitted to the n_edge solved channels closest to that edge (the edge delay). Antennas
/// with fewer than two solved channels are left unchanged. The phase across a gap of n channels
/// is recovered only if it changes by less than pi, i.e. a relative delay below 1 / (2 n df)
/// (22 ns for 75 channels of 0.3 MHz). Same rule as charts-mvdr
/// tracking.interpolate_gains(edge="linear"). Returns the number of channels changed.
int interpolate_missing_gains(std::vector<cplx>& gains, int num_freq, int num_ant, int n_edge = 20);

/// Logical antenna of each correlator element: e (ascending) or n - 1 - e (descending, the
/// order of CHARTS baseband frames and the cudaDirectBeamTracker default).
std::vector<int> element_to_antenna(int n, const std::string& antenna_order);

/// Gains [freq][antenna] (file order, logical antennas) reordered to [freq][element].
std::vector<cplx> gains_to_elements(const std::vector<cplx>& gains, int num_freq,
                                    const std::vector<int>& elem_to_ant);

/// Correctors c for a beamformer that multiplies its weights by c and forms
/// y = sum_e w_e v_e (voltage-domain gains from load_gains_npy, v_obs = g_v v), laid out
/// [freq][element]: element e takes the gain of antenna elem_to_ant[e].
/// gain_weight_mode selects: "inverse" (1 / g_v), "phase_only" (conj(g_v) / |g_v|),
/// or "matched" (conj(g_v)). Non-finite gains, |g_v| <= 1e-12, or |g_v| < min_gain_amp
/// give c = 0 and increment num_dropped.
std::vector<std::complex<float>> calibration_correctors(
    const std::vector<cplx>& gains, int num_freq, int num_ant,
    const std::vector<int>& elem_to_ant, int* num_dropped = nullptr,
    GainWeightMode gain_weight_mode = GainWeightMode::inverse, float min_gain_amp = 0.0f);

std::vector<std::complex<float>> calibration_correctors(const std::vector<cplx>& gains,
                                                        int num_freq, int num_ant,
                                                        const std::vector<int>& elem_to_ant,
                                                        int* num_dropped,
                                                        const std::string& gain_weight_mode,
                                                        float min_gain_amp = 0.0f);

/// Read per-antenna or per-(freq, antenna) SEFD weights (Jy) from a NumPy .npy file of shape
/// (n_ant,), (n_freq, n_ant), or subset columns with antenna_subset, dtype float32 or float64,
/// little-endian C order. Returns [num_freq][num_elements] in antenna order; invalid, <=0, or
/// non-finite entries are returned as 0.0.
std::vector<double> load_sefd_weights_npy(const std::string& path, int first_channel, int num_freq,
                                          int num_elements,
                                          const std::vector<int>& antenna_subset = {});

/// Scale calibration correctors [freq][element] by 1 / SEFD[freq, elem_to_ant[e]] (zeroing
/// invalid/non-positive SEFD elements) while preserving total per-channel (and per-pol when
/// num_pols == 2, interleaved or planar) Frobenius norm across valid elements.
void apply_inverse_sefd_weights(std::vector<std::complex<float>>& correctors,
                                const std::vector<double>& sefd, int num_freq, int num_ant,
                                const std::vector<int>& elem_to_ant, int num_pols = 1,
                                bool planar_pol = false);

struct ConstantRmsStats {
    std::size_t channels_scaled = 0;
    std::size_t channels_clamped_low = 0;
    std::size_t channels_clamped_high = 0;
    double min_scale = 0.0;
    double median_scale = 0.0;
    double max_scale = 0.0;
};

/// Rescale per-(channel, pol) correctors in-place so channels with missing gains/SEFD preserve
/// the active-element norm (matching kotekan_charts_next). For matched mode, divides by the
/// surviving weight norm (ta * |c|) so the beam level stays flat across gain amplitudes.
/// When SEFD is active, zero masked elements in the pre-SEFD correctors and call
/// apply_inverse_sefd_weights() before calling this function.
void renormalize_correctors_for_mask(std::vector<std::complex<float>>& correctors,
                                     const std::vector<float>& norm_taper,
                                     const std::vector<std::uint8_t>& active_mask, int num_freq,
                                     int num_pols, bool planar_pol, GainWeightMode gain_weight_mode,
                                     bool coherent_gain_norm);

/// Scale per-(channel, pol) correctors so expected cold-sky output variance
/// sum_e (ta_e * |c_{f,e}|)^2 * sigma2_{f,e} equals 2 * target_rms^2 (i.e. sigma_Re = sigma_Im =
/// target_rms), clamping each scale factor to [min_scale, max_scale].
ConstantRmsStats normalize_correctors_constant_rms(
    std::vector<std::complex<float>>& correctors, const std::vector<double>& sigma2_elem,
    const std::vector<float>& norm_taper, const std::vector<std::uint8_t>& active_mask,
    int num_freq, int num_pols, bool planar_pol, double target_rms, double min_scale = 0.25,
    double max_scale = 4.0);

/// Weight update rule: the first frame whose window holds at least min_frames frames, then
/// frames with t % update_every == 0 (and at least min_frames frames in the window).
inline bool should_update(int64_t t, bool has_weights, int update_every, std::size_t n_window,
                          int min_frames) {
    if (n_window < static_cast<std::size_t>(min_frames))
        return false;
    return !has_weights || (t % update_every == 0);
}

/// Eigenvalues (ascending) of a Hermitian matrix A (n x n, row-major); A is overwritten.
std::vector<double> hermitian_eigenvalues(std::vector<cplx>& A, int n);

/// Solve (A) X = B for Hermitian positive definite A (n x n) and B (n x nrhs), row-major.
/// Returns false if A is not positive definite. A and B are overwritten (B holds X).
bool cholesky_solve(std::vector<cplx>& A, std::vector<cplx>& B, int n, int nrhs);

class MvdrEngine {
public:
    explicit MvdrEngine(const MvdrParams& params);

    int num_beams() const {
        return n_beam_;
    }
    bool has_weights() const {
        return has_weights_;
    }

    /// Recompute the MVDR weights from the sum of the given frames (F = sum / (n K_s)).
    /// A channel whose loaded covariance is not positive definite keeps its previous weights
    /// (none before its first success: MVDR power NaN there). Returns false, weights
    /// unchanged, if every such factorization failed.
    bool update(const std::vector<const int32_t*>& frames);

    /// Channels whose factorization failed in the last update.
    int failed_channels() const {
        return failed_channels_;
    }

    /// Beam power of one frame: out[2][num_freq][num_beams], plane 0 DFT, plane 1 MVDR
    /// (NaN in a channel without weights), power per sample.
    void beam_power(const int32_t* frame, float* out) const;

    /// WNG = N ||w||^2 of the current MVDR weights, [num_freq][num_beams] (0 without weights).
    std::vector<float> wng() const;

    /// Weights frame: int64 frame index, int64 n_window, complex64
    /// [num_freq][num_beams][num_elements], float32 WNG [num_freq][num_beams].
    std::size_t weights_frame_size() const;
    void write_weights(uint8_t* out, int64_t frame_index, int64_t n_window) const;

    /// Covariance of one channel from a frame, gain-corrected, restricted to usable elements.
    void covariance(const int32_t* frame, int freq, std::vector<cplx>& R) const;

private:
    void unpack_channel(const int32_t* frame, int freq, std::vector<cplx>& full) const;

    struct PairLookup {
        std::size_t off;
        bool conj;
    };

    MvdrParams p_;
    int n_beam_;
    std::size_t floats_per_freq_;             // num_blocks * bs * bs * 2
    std::vector<std::vector<int>> good_;      // usable element indices per channel
    std::vector<std::vector<cplx>> inv_gain_; // per channel, per usable element
    std::vector<std::vector<cplx>> steer_;    // per channel [beam][good element]
    std::vector<std::vector<cplx>> w_mvdr_;   // per channel [beam][good element]
    std::vector<std::vector<PairLookup>> pair_lookup_; // per channel [i * n + j]
    bool has_weights_ = false;
    int failed_channels_ = 0;
};

} // namespace charts_mvdr

#endif // CHARTS_MVDR_HPP
