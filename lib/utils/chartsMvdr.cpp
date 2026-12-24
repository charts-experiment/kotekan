#include "chartsMvdr.hpp"
#include "chartsConstants.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace charts_mvdr {

namespace {

using kotekan::charts::constants::speed_of_light_m_per_s;
using kotekan::charts::constants::two_pi;
constexpr double pi = 0.5 * two_pi; // exact: equals M_PI and numpy.pi

/// Eigenvalues of a real symmetric tridiagonal matrix (implicit QL, Numerical Recipes tqli
/// without eigenvectors). d: diagonal, e[i]: element (i, i+1), e[n-1] unused.
void tridiagonal_ql(std::vector<double>& d, std::vector<double>& e) {
    const int n = static_cast<int>(d.size());
    if (n == 0)
        return;
    e[n - 1] = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= eps * dd)
                    break;
            }
            if (m != l) {
                if (iter++ == 200)
                    throw std::runtime_error("charts_mvdr: tridiagonal QL did not converge");
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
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
                }
                if (r == 0.0 && i >= l)
                    continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
}

/// Unpack one channel of the Astron layout into a full Hermitian matrix R = conj(S) * scale.
template<typename T>
void unpack_astron(const T* base, int N, int bs, double scale, std::vector<cplx>& full) {
    const int n_rec = N / bs;
    full.assign(static_cast<std::size_t>(N) * N, cplx(0.0, 0.0));
    std::vector<char> stored(static_cast<std::size_t>(N) * N, 0);
    for (int ry = 0; ry < n_rec; ++ry)
        for (int rx = 0; rx <= ry; ++rx) {
            const std::size_t blk = static_cast<std::size_t>(ry) * (ry + 1) / 2 + rx;
            for (int py = 0; py < bs; ++py)
                for (int px = 0; px < bs; ++px) {
                    const std::size_t idx = ((blk * bs + py) * bs + px) * 2;
                    const int ey = ry * bs + py, ex = rx * bs + px;
                    full[ey * N + ex] =
                        cplx(static_cast<double>(base[idx]), -static_cast<double>(base[idx + 1]))
                        * scale;
                    stored[ey * N + ex] = 1;
                }
        }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (!stored[i * N + j])
                full[i * N + j] = std::conj(full[j * N + i]);
}

double median_sorted(const std::vector<double>& v) {
    const std::size_t n = v.size();
    if (n == 0)
        return 0.0;
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

} // namespace

LoadingRef parse_loading_ref(const std::string& name) {
    if (name == "noise")
        return LoadingRef::noise;
    if (name == "min")
        return LoadingRef::min;
    if (name == "trace")
        return LoadingRef::trace;
    if (name == "absolute")
        return LoadingRef::absolute;
    throw std::invalid_argument("loading_ref must be one of noise, min, trace, absolute; got "
                                + name);
}

GainWeightMode parse_gain_weight_mode(const std::string& name) {
    if (name == "inverse")
        return GainWeightMode::inverse;
    if (name == "phase_only")
        return GainWeightMode::phase_only;
    if (name == "matched")
        return GainWeightMode::matched;
    throw std::invalid_argument("gain_weight_mode must be one of inverse, phase_only, matched; got "
                                + name);
}

std::string gain_weight_mode_to_string(GainWeightMode mode) {
    switch (mode) {
    case GainWeightMode::inverse:
        return "inverse";
    case GainWeightMode::phase_only:
        return "phase_only";
    case GainWeightMode::matched:
        return "matched";
    }
    return "inverse";
}

std::vector<cplx> load_gains_npy(const std::string& path, int first_channel, int num_freq,
                                 int num_elements,
                                 const std::vector<int>& antenna_subset,
                                 bool conjugate_gains) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("charts_mvdr: cannot open gains file " + path);
    char magic[6];
    in.read(magic, 6);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("charts_mvdr: not a .npy file: " + path);
    unsigned char ver[2];
    in.read(reinterpret_cast<char*>(ver), 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) {
        unsigned char b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        hlen = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
    }
    std::string header(hlen, '\0');
    in.read(&header[0], hlen);
    if (!in)
        throw std::runtime_error("charts_mvdr: truncated .npy header: " + path);
    auto value_of = [&](const std::string& key) {
        const auto k = header.find("'" + key + "'");
        if (k == std::string::npos)
            throw std::runtime_error("charts_mvdr: .npy header without " + key + ": " + path);
        return header.substr(header.find(':', k) + 1);
    };
    const std::string descr = value_of("descr");
    int bytes;
    if (descr.find("'<c8'") == 0 || descr.find(" '<c8'") == 0)
        bytes = 8;
    else if (descr.find("'<c16'") == 0 || descr.find(" '<c16'") == 0)
        bytes = 16;
    else
        throw std::runtime_error("charts_mvdr: gains must be little-endian complex64 or "
                                 "complex128: "
                                 + path);
    if (value_of("fortran_order").find("False") == std::string::npos)
        throw std::runtime_error("charts_mvdr: gains must be in C order: " + path);
    const std::string shape = value_of("shape");
    long rows = -1, cols = -1;
    int used = 0;
    if (std::sscanf(shape.c_str(), " (%ld, %ld%n", &rows, &cols, &used) != 2
        || shape.compare(used, 1, ")") != 0)
        throw std::runtime_error("charts_mvdr: gains must be a 2D array (n_freq, n_ant): " + path);

    std::vector<int> col_map;
    if (!antenna_subset.empty() && static_cast<long>(antenna_subset.size()) == cols) {
        col_map = antenna_subset;
    } else if (antenna_subset.empty() && cols == num_elements) {
        col_map.resize(cols);
        for (long c = 0; c < cols; ++c)
            col_map[c] = static_cast<int>(c);
    } else {
        throw std::runtime_error("charts_mvdr: gains file " + path + " has " + std::to_string(cols)
                                 + " columns: expected " + std::to_string(num_elements)
                                 + " (one per input) without an antenna subset, or an antenna "
                                   "subset with one entry per column (got "
                                 + std::to_string(antenna_subset.size()) + ")");
    }
    std::vector<char> seen(static_cast<std::size_t>(num_elements), 0);

    for (int ant : col_map) {
        if (ant < 0 || ant >= num_elements)
            throw std::runtime_error("charts_mvdr: antenna index " + std::to_string(ant)
                                     + " in col_map out of range [0, "
                                     + std::to_string(num_elements) + ") for gains file " + path);
        if (seen[ant]++)
            throw std::runtime_error("charts_mvdr: antenna " + std::to_string(ant)
                                     + " repeated in the antenna subset for gains file " + path);
    }

    if (first_channel < 0 || first_channel + num_freq > rows)
        throw std::runtime_error("charts_mvdr: gains file does not cover the channels: " + path);

    std::vector<cplx> out(static_cast<std::size_t>(num_freq) * num_elements, cplx(0.0, 0.0));
    in.seekg(static_cast<std::streamoff>(first_channel) * cols * bytes, std::ios::cur);
    for (int f = 0; f < num_freq; ++f) {
        for (long c = 0; c < cols; ++c) {
            cplx val;
            if (bytes == 8) {
                float re_im[2];
                in.read(reinterpret_cast<char*>(re_im), 8);
                val = cplx(re_im[0], re_im[1]);
            } else {
                double re_im[2];
                in.read(reinterpret_cast<char*>(re_im), 16);
                val = cplx(re_im[0], re_im[1]);
            }
            // Default (conjugate_gains = false): format-2 voltage-domain gains (v_obs = g v).
            // Set conjugate_gains = true only for legacy format-1 files storing conj(g_v).
            const int ant = col_map[c];
            out[static_cast<std::size_t>(f) * num_elements + ant] =
                conjugate_gains ? std::conj(val) : val;
        }
    }
    if (!in)
        throw std::runtime_error("charts_mvdr: truncated gains file: " + path);
    return out;
}

int interpolate_missing_gains(std::vector<cplx>& gains, int num_freq, int num_ant, int n_edge) {
    if (static_cast<long>(gains.size()) != static_cast<long>(num_freq) * num_ant)
        throw std::invalid_argument("charts_mvdr: gains must have num_freq * num_ant values");
    auto solved = [](const cplx& g) {
        return std::isfinite(g.real()) && std::isfinite(g.imag()) && std::abs(g) > 0.0;
    };
    std::vector<char> changed(static_cast<std::size_t>(num_freq), 0);
    for (int a = 0; a < num_ant; ++a) {
        std::vector<double> x, amp, ph;
        for (int f = 0; f < num_freq; ++f) {
            const cplx g = gains[static_cast<std::size_t>(f) * num_ant + a];
            if (solved(g)) {
                x.push_back(f);
                amp.push_back(std::abs(g));
                ph.push_back(std::arg(g));
            }
        }
        const int n = static_cast<int>(x.size());
        if (n < 2 || n == num_freq)
            continue;
        // Unwrap as numpy.unwrap: the differences come from the raw phases. Taking them from
        // the already corrected phases (minus the correction) adds rounding that grows with
        // the correction and can turn an exact +-pi step (quarter-turn gains) into a 2 pi
        // jump that numpy does not make.
        const std::vector<double> raw = ph;
        double correction = 0.0;
        for (int i = 1; i < n; ++i) {
            const double d = raw[i] - raw[i - 1];
            double dmod = d + pi - two_pi * std::floor((d + pi) / two_pi) - pi;
            if (dmod == -pi && d > 0.0)
                dmod = pi;
            if (std::fabs(d) >= pi)
                correction += dmod - d;
            ph[i] = raw[i] + correction;
        }
        // Straight line through the k solved channels closest to each edge.
        const int k = std::min(std::max(n_edge, 2), n);
        auto fit = [&](int i0, double& slope, double& icpt) {
            double mx = 0.0, my = 0.0;
            for (int i = i0; i < i0 + k; ++i) {
                mx += x[i];
                my += ph[i];
            }
            mx /= k;
            my /= k;
            double sxy = 0.0, sxx = 0.0;
            for (int i = i0; i < i0 + k; ++i) {
                sxy += (x[i] - mx) * (ph[i] - my);
                sxx += (x[i] - mx) * (x[i] - mx);
            }
            slope = sxy / sxx;
            icpt = my - slope * mx;
        };
        double s_lo, c_lo, s_hi, c_hi;
        fit(0, s_lo, c_lo);
        fit(n - k, s_hi, c_hi);
        int j = 0; // x[j] <= f < x[j + 1] inside the solved range
        for (int f = 0; f < num_freq; ++f) {
            cplx& g = gains[static_cast<std::size_t>(f) * num_ant + a];
            if (solved(g))
                continue;
            double fa, fp;
            if (f < x[0]) {
                fa = amp[0];
                fp = c_lo + s_lo * f;
            } else if (f > x[n - 1]) {
                fa = amp[n - 1];
                fp = c_hi + s_hi * f;
            } else {
                while (x[j + 1] < f)
                    ++j;
                const double t = (f - x[j]) / (x[j + 1] - x[j]);
                fa = amp[j] + t * (amp[j + 1] - amp[j]);
                fp = ph[j] + t * (ph[j + 1] - ph[j]);
            }
            g = std::polar(fa, fp);
            changed[f] = 1;
        }
    }
    return static_cast<int>(std::count(changed.begin(), changed.end(), 1));
}

std::vector<int> element_to_antenna(int n, const std::string& antenna_order) {
    if (antenna_order != "descending" && antenna_order != "ascending")
        throw std::invalid_argument("antenna_order must be descending or ascending; got "
                                    + antenna_order);
    std::vector<int> out(static_cast<std::size_t>(n));
    for (int e = 0; e < n; ++e)
        out[e] = (antenna_order == "descending") ? n - 1 - e : e;
    return out;
}

std::vector<cplx> gains_to_elements(const std::vector<cplx>& gains, int num_freq,
                                    const std::vector<int>& elem_to_ant) {
    const int n = static_cast<int>(elem_to_ant.size());
    if (static_cast<long>(gains.size()) != static_cast<long>(num_freq) * n)
        throw std::invalid_argument("charts_mvdr: gains must have num_freq * num_elements values");
    std::vector<cplx> out(gains.size());
    for (int f = 0; f < num_freq; ++f)
        for (int e = 0; e < n; ++e) {
            const int a = elem_to_ant[e];
            if (a < 0 || a >= n)
                throw std::invalid_argument("charts_mvdr: element maps outside the gains file");
            out[static_cast<std::size_t>(f) * n + e] = gains[static_cast<std::size_t>(f) * n + a];
        }
    return out;
}

std::vector<std::complex<float>> calibration_correctors(const std::vector<cplx>& gains,
                                                        int num_freq, int num_ant,
                                                        const std::vector<int>& elem_to_ant,
                                                        int* num_dropped,
                                                        GainWeightMode gain_weight_mode,
                                                        float min_gain_amp) {
    if (static_cast<long>(gains.size()) != static_cast<long>(num_freq) * num_ant)
        throw std::invalid_argument("charts_mvdr: gains must have num_freq * num_ant values");
    if (!std::isfinite(min_gain_amp) || min_gain_amp < 0.0f)
        throw std::invalid_argument("charts_mvdr: min_gain_amp must be finite and >= 0");
    const int n_elem = static_cast<int>(elem_to_ant.size());
    std::vector<std::complex<float>> out(static_cast<std::size_t>(num_freq) * n_elem);
    const double amp_floor = std::max(1e-12, static_cast<double>(min_gain_amp));
    int dropped = 0;
    for (int f = 0; f < num_freq; ++f)
        for (int e = 0; e < n_elem; ++e) {
            const int a = elem_to_ant[e];
            if (a < 0 || a >= num_ant)
                throw std::invalid_argument("charts_mvdr: element maps outside the gains file");
            const cplx g = gains[static_cast<std::size_t>(f) * num_ant + a];
            const double ag = std::abs(g);
            // Zero any non-finite, sub-floor, or near-singular gain so weak/uncalibrated slots drop cleanly.
            const bool ok = std::isfinite(g.real()) && std::isfinite(g.imag()) && std::isnormal(ag)
                            && (ag > 1e-12) && (ag >= amp_floor);
            cplx v(0.0, 0.0);
            if (ok) {
                switch (gain_weight_mode) {
                case GainWeightMode::inverse:
                    v = 1.0 / g;
                    break;
                case GainWeightMode::phase_only:
                    v = std::conj(g) / ag;
                    break;
                case GainWeightMode::matched:
                    v = std::conj(g);
                    break;
                }
            }
            const bool v_ok = ok && std::isfinite(static_cast<float>(v.real()))
                              && std::isfinite(static_cast<float>(v.imag()));
            if (!v_ok)
                ++dropped;
            out[static_cast<std::size_t>(f) * n_elem + e] =
                v_ok ? std::complex<float>(static_cast<float>(v.real()), static_cast<float>(v.imag()))
                     : std::complex<float>(0.0f, 0.0f);
        }
    if (num_dropped)
        *num_dropped = dropped;
    return out;
}

std::vector<std::complex<float>> calibration_correctors(const std::vector<cplx>& gains,
                                                        int num_freq, int num_ant,
                                                        const std::vector<int>& elem_to_ant,
                                                        int* num_dropped,
                                                        const std::string& gain_weight_mode,
                                                        float min_gain_amp) {
    return calibration_correctors(gains, num_freq, num_ant, elem_to_ant, num_dropped,
                                  parse_gain_weight_mode(gain_weight_mode), min_gain_amp);
}

std::vector<double> load_sefd_weights_npy(const std::string& path, int first_channel, int num_freq,
                                          int num_elements,
                                          const std::vector<int>& antenna_subset) {
    if (first_channel < 0 || num_freq <= 0 || num_elements <= 0)
        throw std::invalid_argument("charts_mvdr: invalid dimensions for load_sefd_weights_npy");
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("charts_mvdr: cannot open SEFD weights file " + path);
    char magic[6];
    in.read(magic, 6);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("charts_mvdr: SEFD file is not a .npy file: " + path);
    unsigned char ver[2];
    in.read(reinterpret_cast<char*>(ver), 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) {
        unsigned char b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        hlen = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
    }
    std::string header(hlen, '\0');
    in.read(&header[0], hlen);
    if (!in)
        throw std::runtime_error("charts_mvdr: truncated SEFD .npy header: " + path);

    auto value_of = [&](const std::string& key) {
        const auto k = header.find("'" + key + "'");
        if (k == std::string::npos)
            throw std::runtime_error("charts_mvdr: SEFD .npy header without " + key + ": " + path);
        return header.substr(header.find(':', k) + 1);
    };
    const std::string descr = value_of("descr");
    int bytes = 0;
    if (descr.find("'<f4'") == 0 || descr.find(" '<f4'") == 0)
        bytes = 4;
    else if (descr.find("'<f8'") == 0 || descr.find(" '<f8'") == 0)
        bytes = 8;
    else
        throw std::runtime_error(
            "charts_mvdr: SEFD weights must be little-endian float32 or float64: " + path);
    if (value_of("fortran_order").find("False") == std::string::npos)
        throw std::runtime_error("charts_mvdr: SEFD weights must be in C order: " + path);

    const std::string shape = value_of("shape");
    long rows = -1, cols = -1;
    int used = 0;
    bool is_1d = false;
    if (std::sscanf(shape.c_str(), " (%ld, %ld%n", &rows, &cols, &used) == 2
        && (shape.compare(used, 1, ")") == 0 || shape.compare(used, 2, ",)") == 0)) {
        is_1d = false;
    } else if (std::sscanf(shape.c_str(), " (%ld,%n", &cols, &used) == 1
               && (shape.find(')', used) != std::string::npos)) {
        rows = 1;
        is_1d = true;
    } else {
        throw std::runtime_error("charts_mvdr: SEFD weights must be 1D (n_ant,) or 2D "
                                 "(n_freq, n_ant): "
                                 + path);
    }

    std::vector<int> col_map;
    if (cols == num_elements) {
        if (!antenna_subset.empty() && static_cast<long>(antenna_subset.size()) == cols) {
            col_map = antenna_subset;
        } else {
            col_map.resize(cols);
            for (long c = 0; c < cols; ++c)
                col_map[c] = static_cast<int>(c);
        }
    } else if (!antenna_subset.empty() && static_cast<long>(antenna_subset.size()) == cols) {
        col_map = antenna_subset;
    } else {
        throw std::runtime_error("charts_mvdr: SEFD file " + path + " has " + std::to_string(cols)
                                 + " columns: expected " + std::to_string(num_elements)
                                 + " (one per input), or an antenna subset with one entry per "
                                   "column (got "
                                 + std::to_string(antenna_subset.size()) + ")");
    }

    std::vector<char> seen(static_cast<std::size_t>(num_elements), 0);
    for (int ant : col_map) {
        if (ant < 0 || ant >= num_elements)
            throw std::runtime_error("charts_mvdr: antenna index out of range in SEFD file " + path);
        if (seen[ant]++)
            throw std::runtime_error("charts_mvdr: antenna " + std::to_string(ant)
                                     + " repeated in the antenna subset for SEFD file " + path);
    }

    if (!is_1d && first_channel + num_freq > rows)
        throw std::runtime_error("charts_mvdr: SEFD file does not cover requested channels: "
                                 + path);

    std::vector<double> out(static_cast<std::size_t>(num_freq) * num_elements, 0.0);
    if (!is_1d)
        in.seekg(static_cast<std::streamoff>(first_channel) * cols * bytes, std::ios::cur);

    const int read_rows = is_1d ? 1 : num_freq;
    for (int f = 0; f < read_rows; ++f) {
        for (long c = 0; c < cols; ++c) {
            double val = 0.0;
            if (bytes == 4) {
                float tmp = 0.0f;
                in.read(reinterpret_cast<char*>(&tmp), 4);
                val = static_cast<double>(tmp);
            } else {
                in.read(reinterpret_cast<char*>(&val), 8);
            }
            const int ant = col_map[c];
            out[static_cast<std::size_t>(f) * num_elements + ant] =
                (std::isfinite(val) && val > 0.0) ? val : 0.0;
        }
    }
    if (!in)
        throw std::runtime_error("charts_mvdr: truncated SEFD file: " + path);

    if (is_1d) {
        for (int f = 1; f < num_freq; ++f) {
            std::copy(out.begin(), out.begin() + num_elements,
                      out.begin() + static_cast<std::size_t>(f) * num_elements);
        }
    }
    return out;
}

void apply_inverse_sefd_weights(std::vector<std::complex<float>>& correctors,
                                const std::vector<double>& sefd, int num_freq, int num_ant,
                                const std::vector<int>& elem_to_ant, int num_pols,
                                bool planar_pol) {
    const int n_elem = static_cast<int>(elem_to_ant.size());
    if (static_cast<long>(correctors.size()) != static_cast<long>(num_freq) * n_elem)
        throw std::invalid_argument(
            "charts_mvdr: correctors size mismatch in apply_inverse_sefd_weights");
    if (static_cast<long>(sefd.size()) != static_cast<long>(num_freq) * num_ant)
        throw std::invalid_argument("charts_mvdr: sefd size mismatch in apply_inverse_sefd_weights");
    const int np = std::max(1, num_pols);

    for (int f = 0; f < num_freq; ++f) {
        for (int pol = 0; pol < np; ++pol) {
            // First pass: find max inverse-SEFD in (double) over elements with non-zero
            // correctors so the per-antenna normalisation stays in (0, 1] and an inactive slot
            // with a tiny placeholder SEFD cannot underflow live weights.
            double max_inv_s = 0.0;
            for (int e = 0; e < n_elem; ++e) {
                const int e_pol =
                    (np == 1) ? 0 : (planar_pol ? (e / std::max(1, n_elem / np)) : (e % np));
                if (e_pol != pol)
                    continue;
                const int ant = elem_to_ant[e];
                if (ant < 0 || ant >= num_ant)
                    continue;
                const std::complex<float> c =
                    correctors[static_cast<std::size_t>(f) * n_elem + e];
                const double c_norm = static_cast<double>(c.real()) * c.real()
                                      + static_cast<double>(c.imag()) * c.imag();
                if (!std::isfinite(c_norm) || c_norm <= 0.0)
                    continue;
                const double s = sefd[static_cast<std::size_t>(f) * num_ant + ant];
                if (!std::isfinite(s) || s <= 0.0)
                    continue;
                const double inv_s = 1.0 / s;
                if (!std::isfinite(inv_s) || inv_s <= 0.0)
                    continue;
                if (inv_s > max_inv_s)
                    max_inv_s = inv_s;
            }
            if (max_inv_s <= 0.0) {
                // No valid SEFD in this (f, pol): zero every corrector of this pol.
                for (int e = 0; e < n_elem; ++e) {
                    const int e_pol =
                        (np == 1) ? 0 : (planar_pol ? (e / std::max(1, n_elem / np)) : (e % np));
                    if (e_pol != pol)
                        continue;
                    correctors[static_cast<std::size_t>(f) * n_elem + e] =
                        std::complex<float>(0.0f, 0.0f);
                }
                continue;
            }

            double sum_old2 = 0.0;
            double sum_new2 = 0.0;
            for (int e = 0; e < n_elem; ++e) {
                const int e_pol =
                    (np == 1) ? 0 : (planar_pol ? (e / std::max(1, n_elem / np)) : (e % np));
                if (e_pol != pol)
                    continue;
                const int ant = elem_to_ant[e];
                if (ant < 0 || ant >= num_ant)
                    continue;  // out-of-range element mapping: skip safely
                const std::size_t c_idx = static_cast<std::size_t>(f) * n_elem + e;
                const std::complex<float> c = correctors[c_idx];
                const double c_norm =
                    static_cast<double>(c.real()) * c.real() + static_cast<double>(c.imag()) * c.imag();
                if (!std::isfinite(c_norm)) {
                    correctors[c_idx] = std::complex<float>(0.0f, 0.0f);
                    continue;
                }
                if (c_norm <= 0.0)
                    continue;
                const double s = sefd[static_cast<std::size_t>(f) * num_ant + ant];
                const double inv_s = (std::isfinite(s) && s > 0.0) ? (1.0 / s) : 0.0;
                if (!std::isfinite(inv_s) || inv_s <= 0.0) {
                    correctors[c_idx] = std::complex<float>(0.0f, 0.0f);
                    continue;
                }
                // inv_s_norm in (0, 1] in double: immune to float32 overflow/underflow.
                // max_inv_s cancels out identically when multiplied by scale below.
                const double inv_s_norm = inv_s / max_inv_s;
                sum_old2 += c_norm;
                sum_new2 += c_norm * inv_s_norm * inv_s_norm;
            }
            double scale = 1.0;
            if (sum_old2 > 0.0 && sum_new2 > 0.0)
                scale = std::sqrt(sum_old2 / sum_new2);
            for (int e = 0; e < n_elem; ++e) {
                const int e_pol =
                    (np == 1) ? 0 : (planar_pol ? (e / std::max(1, n_elem / np)) : (e % np));
                if (e_pol != pol)
                    continue;
                const int ant = elem_to_ant[e];
                if (ant < 0 || ant >= num_ant)
                    continue;  // out-of-range element mapping: skip safely
                const std::size_t c_idx = static_cast<std::size_t>(f) * n_elem + e;
                const std::complex<float> c = correctors[c_idx];
                const double c_norm =
                    static_cast<double>(c.real()) * c.real() + static_cast<double>(c.imag()) * c.imag();
                if (!std::isfinite(c_norm) || c_norm <= 0.0)
                    continue;
                const double s = sefd[static_cast<std::size_t>(f) * num_ant + ant];
                const double inv_s = (std::isfinite(s) && s > 0.0) ? (1.0 / s) : 0.0;
                if (!std::isfinite(inv_s) || inv_s <= 0.0)
                    continue;  // already zeroed above
                const double inv_s_norm = inv_s / max_inv_s;
                correctors[c_idx] *= static_cast<float>(inv_s_norm * scale);
            }
        }
    }
}

void renormalize_correctors_for_mask(std::vector<std::complex<float>>& correctors,
                                     const std::vector<float>& norm_taper,
                                     const std::vector<std::uint8_t>& active_mask, int num_freq,
                                     int num_pols, bool planar_pol, GainWeightMode gain_weight_mode,
                                     bool coherent_gain_norm) {
    const std::size_t n_elem = norm_taper.size();
    const std::size_t n_freq = static_cast<std::size_t>(std::max(0, num_freq));
    const std::size_t np = static_cast<std::size_t>(std::max(1, num_pols));
    if (n_elem == 0 || n_freq == 0 || active_mask.size() < n_elem
        || correctors.size() < n_freq * n_elem) {
        return;
    }

    auto elem_pol = [&](std::size_t r) -> std::size_t {
        if (np == 1)
            return 0;
        return planar_pol ? (r / std::max<std::size_t>(1, n_elem / np)) : (r % np);
    };

    double sum_t_all[2] = {0.0, 0.0};
    for (std::size_t r = 0; r < n_elem; ++r) {
        if (active_mask[r] == 0)
            continue;
        const float ta = norm_taper[r];
        if (ta <= 0.0f)
            continue;
        const std::size_t pol = elem_pol(r) & 1U;
        sum_t_all[pol] += coherent_gain_norm
                              ? static_cast<double>(ta)
                              : static_cast<double>(ta) * static_cast<double>(ta);
    }

    const bool scale_by_weight_norm = (gain_weight_mode == GainWeightMode::matched);

    for (std::size_t f = 0; f < n_freq; ++f) {
        double sum_surv[2] = {0.0, 0.0};
        for (std::size_t r = 0; r < n_elem; ++r) {
            if (active_mask[r] == 0)
                continue;
            const float ta = norm_taper[r];
            if (ta <= 0.0f)
                continue;
            const std::complex<float> c = correctors[f * n_elem + r];
            const double c_mag2 =
                static_cast<double>(c.real()) * c.real() + static_cast<double>(c.imag()) * c.imag();
            if (!std::isfinite(c_mag2) || c_mag2 <= 0.0)
                continue;
            const std::size_t pol = elem_pol(r) & 1U;
            if (scale_by_weight_norm) {
                const double w = static_cast<double>(ta) * std::sqrt(c_mag2);
                sum_surv[pol] += coherent_gain_norm ? w : (w * w);
            } else {
                sum_surv[pol] += coherent_gain_norm
                                     ? static_cast<double>(ta)
                                     : static_cast<double>(ta) * static_cast<double>(ta);
            }
        }

        float ch_scale[2] = {1.0f, 1.0f};
        for (std::size_t pol = 0; pol < np && pol < 2U; ++pol) {
            if (sum_t_all[pol] <= 0.0 || sum_surv[pol] <= 0.0) {
                ch_scale[pol] = 0.0f;
            } else if (coherent_gain_norm) {
                ch_scale[pol] = static_cast<float>(sum_t_all[pol] / sum_surv[pol]);
            } else {
                ch_scale[pol] = static_cast<float>(std::sqrt(sum_t_all[pol] / sum_surv[pol]));
            }
        }

        for (std::size_t r = 0; r < n_elem; ++r) {
            const std::size_t pol = elem_pol(r) & 1U;
            const float sc = (pol < 2U) ? ch_scale[pol] : 1.0f;
            if (sc != 1.0f)
                correctors[f * n_elem + r] *= sc;
        }
    }
}

ConstantRmsStats normalize_correctors_constant_rms(
    std::vector<std::complex<float>>& correctors, const std::vector<double>& sigma2_elem,
    const std::vector<float>& norm_taper, const std::vector<std::uint8_t>& active_mask,
    int num_freq, int num_pols, bool planar_pol, double target_rms, double min_scale,
    double max_scale) {
    ConstantRmsStats stats;
    const std::size_t n_elem = norm_taper.size();
    const std::size_t n_freq = static_cast<std::size_t>(std::max(0, num_freq));
    const std::size_t np = static_cast<std::size_t>(std::max(1, num_pols));
    if (n_elem == 0 || n_freq == 0 || !std::isfinite(target_rms) || target_rms <= 0.0
        || active_mask.size() < n_elem || correctors.size() < n_freq * n_elem
        || sigma2_elem.size() < n_freq * n_elem) {
        return stats;
    }
    const double lo = std::max(0.0, min_scale);
    const double hi = std::max(lo, max_scale);
    const double p_target = 2.0 * target_rms * target_rms;

    auto elem_pol = [&](std::size_t r) -> std::size_t {
        if (np == 1)
            return 0;
        return planar_pol ? (r / std::max<std::size_t>(1, n_elem / np)) : (r % np);
    };

    std::vector<double> scales;
    scales.reserve(n_freq * np);

    for (std::size_t f = 0; f < n_freq; ++f) {
        double p_exp[2] = {0.0, 0.0};
        for (std::size_t r = 0; r < n_elem; ++r) {
            if (active_mask[r] == 0)
                continue;
            const float ta = norm_taper[r];
            if (ta <= 0.0f)
                continue;
            const double sig2 = sigma2_elem[f * n_elem + r];
            if (!std::isfinite(sig2) || sig2 <= 0.0)
                continue;
            const std::complex<float> c = correctors[f * n_elem + r];
            const double c_mag2 =
                static_cast<double>(c.real()) * c.real() + static_cast<double>(c.imag()) * c.imag();
            if (!std::isfinite(c_mag2) || c_mag2 <= 0.0)
                continue;
            const std::size_t pol = elem_pol(r) & 1U;
            p_exp[pol] += static_cast<double>(ta) * static_cast<double>(ta) * c_mag2 * sig2;
        }

        double ch_scale[2] = {1.0, 1.0};
        bool pol_scaled[2] = {false, false};
        for (std::size_t pol = 0; pol < np && pol < 2U; ++pol) {
            if (p_exp[pol] > 0.0 && std::isfinite(p_exp[pol])) {
                double sc = std::sqrt(p_target / p_exp[pol]);
                if (sc < lo) {
                    sc = lo;
                    stats.channels_clamped_low++;
                } else if (sc > hi) {
                    sc = hi;
                    stats.channels_clamped_high++;
                }
                ch_scale[pol] = sc;
                pol_scaled[pol] = true;
                scales.push_back(sc);
            }
        }
        if (!pol_scaled[0] && !pol_scaled[1])
            continue;
        for (std::size_t r = 0; r < n_elem; ++r) {
            const std::size_t pol = elem_pol(r) & 1U;
            if (pol < 2U && pol_scaled[pol]) {
                correctors[f * n_elem + r] *= static_cast<float>(ch_scale[pol]);
            }
        }
    }

    if (!scales.empty()) {
        std::sort(scales.begin(), scales.end());
        stats.channels_scaled = scales.size();
        stats.min_scale = scales.front();
        stats.max_scale = scales.back();
        const std::size_t mid = scales.size() / 2;
        stats.median_scale =
            (scales.size() % 2 == 1) ? scales[mid] : 0.5 * (scales[mid - 1] + scales[mid]);
    }
    return stats;
}

std::vector<int64_t> window_indices(int64_t t, int64_t last_index, int half_window, int guard) {
    if (half_window < 1 || guard < 0 || guard >= half_window)
        throw std::invalid_argument("need half_window >= 1 and 0 <= guard < half_window");
    std::vector<int64_t> k;
    const int64_t lo = std::max<int64_t>(0, t - half_window);
    const int64_t hi = std::min<int64_t>(last_index, t + half_window);
    for (int64_t i = lo; i <= hi; ++i)
        if (std::llabs(i - t) > guard)
            k.push_back(i);
    return k;
}

std::vector<double> hermitian_eigenvalues(std::vector<cplx>& A, int n) {
    // Householder reduction to Hermitian tridiagonal form; the eigenvalues equal those of the
    // real symmetric tridiagonal matrix with the same diagonal and |off-diagonal|.
    std::vector<cplx> v(n), p(n), w(n);
    for (int k = 0; k < n - 2; ++k) {
        const int m = n - k - 1; // length of the column below the diagonal
        double xnorm2 = 0.0;
        for (int j = 0; j < m; ++j)
            xnorm2 += std::norm(A[(k + 1 + j) * n + k]);
        const double xnorm = std::sqrt(xnorm2);
        if (xnorm == 0.0)
            continue;
        const cplx x0 = A[(k + 1) * n + k];
        const cplx phase = (std::abs(x0) > 0.0) ? x0 / std::abs(x0) : cplx(1.0, 0.0);
        const cplx alpha = -phase * xnorm;
        for (int j = 0; j < m; ++j)
            v[j] = A[(k + 1 + j) * n + k];
        v[0] -= alpha;
        double vnorm2 = 0.0;
        for (int j = 0; j < m; ++j)
            vnorm2 += std::norm(v[j]);
        if (vnorm2 == 0.0)
            continue;
        const double vnorm = std::sqrt(vnorm2);
        for (int j = 0; j < m; ++j)
            v[j] /= vnorm;
        // trailing block B = A[k+1:, k+1:]: B <- B - 2 (v w^H + w v^H), w = Bv - (v^H B v) v
        for (int i = 0; i < m; ++i) {
            cplx s = 0.0;
            const cplx* row = &A[(k + 1 + i) * n + (k + 1)];
            for (int j = 0; j < m; ++j)
                s += row[j] * v[j];
            p[i] = s;
        }
        cplx K = 0.0;
        for (int i = 0; i < m; ++i)
            K += std::conj(v[i]) * p[i];
        const double Kr = K.real();
        for (int i = 0; i < m; ++i)
            w[i] = p[i] - Kr * v[i];
        for (int i = 0; i < m; ++i) {
            cplx* row = &A[(k + 1 + i) * n + (k + 1)];
            const cplx vi = v[i];
            const cplx wi = w[i];
            for (int j = 0; j <= i; ++j) {
                const cplx upd = 2.0 * (vi * std::conj(w[j]) + wi * std::conj(v[j]));
                row[j] -= upd;
            }
        }
        for (int i = 0; i < m; ++i) {
            A[(k + 1 + i) * n + (k + 1 + i)] =
                cplx(A[(k + 1 + i) * n + (k + 1 + i)].real(), 0.0);
            for (int j = 0; j < i; ++j) {
                A[(k + 1 + j) * n + (k + 1 + i)] = std::conj(A[(k + 1 + i) * n + (k + 1 + j)]);
            }
        }
        A[(k + 1) * n + k] = alpha;
        A[k * n + (k + 1)] = std::conj(alpha);
        for (int j = 1; j < m; ++j) {
            A[(k + 1 + j) * n + k] = 0.0;
            A[k * n + (k + 1 + j)] = 0.0;
        }
    }
    std::vector<double> d(n), e(n, 0.0);
    for (int i = 0; i < n; ++i)
        d[i] = A[i * n + i].real();
    for (int i = 0; i < n - 1; ++i)
        e[i] = std::abs(A[(i + 1) * n + i]);
    tridiagonal_ql(d, e);
    std::sort(d.begin(), d.end());
    return d;
}

bool cholesky_solve(std::vector<cplx>& A, std::vector<cplx>& B, int n, int nrhs) {
    double max_diag = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = A[static_cast<std::size_t>(i) * n + i].real();
        if (!std::isfinite(d))
            return false;
        if (d > max_diag)
            max_diag = d;
    }
    if (!(max_diag > 0.0))
        return false;
    const double tol = n * std::numeric_limits<double>::epsilon() * max_diag;
    // A = L L^H, L stored in the lower triangle of A.
    for (int j = 0; j < n; ++j) {
        double djj = A[j * n + j].real();
        for (int k = 0; k < j; ++k)
            djj -= std::norm(A[j * n + k]);
        if (!std::isfinite(djj) || !(djj > tol))
            return false;
        const double ljj = std::sqrt(djj);
        A[j * n + j] = ljj;
        for (int i = j + 1; i < n; ++i) {
            cplx s = A[i * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[i * n + k] * std::conj(A[j * n + k]);
            A[i * n + j] = s / ljj;
        }
    }
    for (int r = 0; r < nrhs; ++r) {
        for (int i = 0; i < n; ++i) { // L y = b
            cplx s = B[i * nrhs + r];
            for (int k = 0; k < i; ++k)
                s -= A[i * n + k] * B[k * nrhs + r];
            B[i * nrhs + r] = s / A[i * n + i].real();
        }
        for (int i = n - 1; i >= 0; --i) { // L^H x = y
            cplx s = B[i * nrhs + r];
            for (int k = i + 1; k < n; ++k)
                s -= std::conj(A[k * n + i]) * B[k * nrhs + r];
            B[i * nrhs + r] = s / A[i * n + i].real();
        }
    }
    return true;
}

MvdrEngine::MvdrEngine(const MvdrParams& params) : p_(params) {
    const int N = p_.num_elements, F = p_.num_freq, bs = p_.block_size;
    if (N <= 0 || F <= 0 || bs <= 0 || N % bs != 0)
        throw std::invalid_argument("charts_mvdr: invalid num_elements/num_freq/block_size");
    if (p_.samples_per_frame <= 0.0)
        throw std::invalid_argument("charts_mvdr: samples_per_frame must be positive");
    if ((int)p_.freqs_hz.size() != F)
        throw std::invalid_argument("charts_mvdr: freqs_hz must have num_freq values");
    if ((int)p_.pos_x_m.size() != N || (int)p_.pos_y_m.size() != N)
        throw std::invalid_argument("charts_mvdr: positions must have num_elements values");
    if (p_.beam_l.empty() || p_.beam_l.size() != p_.beam_m.size())
        throw std::invalid_argument("charts_mvdr: need at least one beam (l, m)");
    if (!p_.gains.empty() && (int)p_.gains.size() != F * N)
        throw std::invalid_argument("charts_mvdr: gains must have num_freq * num_elements values");
    n_beam_ = static_cast<int>(p_.beam_l.size());
    const int n_rec = N / bs;
    floats_per_freq_ = static_cast<std::size_t>(n_rec) * (n_rec + 1) / 2 * bs * bs * 2;

    good_.resize(F);
    inv_gain_.resize(F);
    steer_.resize(F);
    w_mvdr_.resize(F);
    pair_lookup_.resize(F);
    for (int f = 0; f < F; ++f) {
        for (int a = 0; a < N; ++a) {
            const cplx g = p_.gains.empty() ? cplx(1.0, 0.0) : p_.gains[f * N + a];
            if (std::isfinite(g.real()) && std::isfinite(g.imag()) && std::abs(g) > 0.0) {
                good_[f].push_back(a);
                inv_gain_[f].push_back(1.0 / g);
            }
        }
        const int n = static_cast<int>(good_[f].size());
        steer_[f].resize(static_cast<std::size_t>(n_beam_) * n);
        for (int b = 0; b < n_beam_; ++b)
            for (int i = 0; i < n; ++i) {
                const int a = good_[f][i];
                const double delay = (p_.beam_l[b] * p_.pos_x_m[a] + p_.beam_m[b] * p_.pos_y_m[a])
                                     / speed_of_light_m_per_s;
                steer_[f][b * n + i] = std::polar(1.0, -two_pi * p_.freqs_hz[f] * delay);
            }

        pair_lookup_[f].resize(static_cast<std::size_t>(n) * n);
        for (int i = 0; i < n; ++i) {
            const int ey = good_[f][i];
            const int ry = ey / bs;
            const int py = ey % bs;
            for (int j = 0; j < n; ++j) {
                const int ex = good_[f][j];
                const int rx = ex / bs;
                const int px = ex % bs;
                if (ry >= rx) {
                    const std::size_t blk = static_cast<std::size_t>(ry) * (ry + 1) / 2 + rx;
                    const std::size_t off = ((blk * bs + py) * bs + px) * 2;
                    pair_lookup_[f][static_cast<std::size_t>(i) * n + j] = {off, false};
                } else {
                    const std::size_t blk = static_cast<std::size_t>(rx) * (rx + 1) / 2 + ry;
                    const std::size_t off = ((blk * bs + px) * bs + py) * 2;
                    pair_lookup_[f][static_cast<std::size_t>(i) * n + j] = {off, true};
                }
            }
        }
    }
}

void MvdrEngine::unpack_channel(const int32_t* frame, int freq, std::vector<cplx>& full) const {
    unpack_astron(frame + static_cast<std::size_t>(freq) * floats_per_freq_, p_.num_elements,
                  p_.block_size, 1.0, full);
}

void MvdrEngine::covariance(const int32_t* frame, int freq, std::vector<cplx>& R) const {
    const int32_t* base = frame + static_cast<std::size_t>(freq) * floats_per_freq_;
    const auto& ig = inv_gain_[freq];
    const auto& lut = pair_lookup_[freq];
    const int n = static_cast<int>(good_[freq].size());
    R.resize(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        const cplx igi = ig[i];
        for (int j = 0; j < n; ++j) {
            const PairLookup& pl = lut[static_cast<std::size_t>(i) * n + j];
            const double re = static_cast<double>(base[pl.off]);
            const double im = static_cast<double>(base[pl.off + 1]);
            const cplx raw = pl.conj ? cplx(re, im) : cplx(re, -im);
            R[static_cast<std::size_t>(i) * n + j] = raw * igi * std::conj(ig[j]);
        }
    }
}

bool MvdrEngine::update(const std::vector<const int32_t*>& frames) {
    if (frames.empty())
        return false;
    const int F = p_.num_freq;
    const double scale = 1.0 / (static_cast<double>(frames.size()) * p_.samples_per_frame);

    std::vector<std::vector<cplx>> w_new(F);
    std::vector<cplx> Fm;
    std::vector<cplx> tmp;
    std::vector<cplx> X;
    int failed = 0, updated = 0;
    for (int f = 0; f < F; ++f) {
        const auto& ig = inv_gain_[f];
        const auto& lut = pair_lookup_[f];
        const int n = static_cast<int>(good_[f].size());
        if (n == 0)
            continue;
        const std::size_t f_base = static_cast<std::size_t>(f) * floats_per_freq_;

        // Directly accumulate only the active (i, j) pairs across frames without unpacking
        // unused elements or allocating a full-array sum buffer.
        Fm.resize(static_cast<std::size_t>(n) * n);
        for (int i = 0; i < n; ++i) {
            const cplx igi = ig[i];
            for (int j = 0; j <= i; ++j) {
                const PairLookup& pl = lut[static_cast<std::size_t>(i) * n + j];
                int64_t sum_re = 0;
                int64_t sum_im = 0;
                const std::size_t idx = f_base + pl.off;
                for (const int32_t* fr : frames) {
                    sum_re += fr[idx];
                    sum_im += fr[idx + 1];
                }
                const cplx raw =
                    (pl.conj ? cplx(static_cast<double>(sum_re), static_cast<double>(sum_im))
                             : cplx(static_cast<double>(sum_re), -static_cast<double>(sum_im)))
                    * scale;
                const cplx val = raw * igi * std::conj(ig[j]);
                Fm[static_cast<std::size_t>(i) * n + j] = val;
                if (i != j) {
                    const PairLookup& pl_ji = lut[static_cast<std::size_t>(j) * n + i];
                    if (pl_ji.off == pl.off && pl_ji.conj != pl.conj) {
                        Fm[static_cast<std::size_t>(j) * n + i] = std::conj(val);
                    } else {
                        int64_t sr2 = 0;
                        int64_t si2 = 0;
                        const std::size_t idx2 = f_base + pl_ji.off;
                        for (const int32_t* fr : frames) {
                            sr2 += fr[idx2];
                            si2 += fr[idx2 + 1];
                        }
                        const cplx raw2 =
                            (pl_ji.conj
                                 ? cplx(static_cast<double>(sr2), static_cast<double>(si2))
                                 : cplx(static_cast<double>(sr2), -static_cast<double>(si2)))
                            * scale;
                        Fm[static_cast<std::size_t>(j) * n + i] = raw2 * ig[j] * std::conj(igi);
                    }
                }
            }
        }

        double delta = 0.0;
        bool singular = false;
        if (p_.loading_ref == LoadingRef::absolute) {
            delta = p_.loading;
        } else if (p_.loading_ref == LoadingRef::trace) {
            double tr = 0.0;
            for (int i = 0; i < n; ++i)
                tr += Fm[static_cast<std::size_t>(i) * n + i].real();
            delta = p_.loading * tr / n;
        } else if (p_.loading != 0.0) {
            tmp = Fm;
            const auto ev = hermitian_eigenvalues(tmp, n);
            // Treat eigenvalues at the rounding level as 0 so a singular F (e.g. a dead input
            // that keeps its gain) fails instead of collapsing weight onto the zero mode.
            const double tol = n * std::numeric_limits<double>::epsilon();
            const double ref_ev =
                (p_.loading_ref == LoadingRef::min) ? ev.front() : median_sorted(ev);
            delta = (ev.back() > 0.0 && ref_ev > tol * ev.back()) ? p_.loading * ref_ev : 0.0;
            singular = !(ev.front() + delta > tol * (ev.back() + delta));
        }
        for (int i = 0; i < n; ++i)
            Fm[static_cast<std::size_t>(i) * n + i] += delta;

        X.resize(static_cast<std::size_t>(n) * n_beam_);
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < n_beam_; ++b)
                X[static_cast<std::size_t>(i) * n_beam_ + b] = steer_[f][b * n + i];
        if (singular || !cholesky_solve(Fm, X, n, n_beam_)) {
            // Keep this channel's previous weights (none before the first success).
            w_new[f] = w_mvdr_[f];
            ++failed;
            continue;
        }
        w_new[f].resize(static_cast<std::size_t>(n_beam_) * n);
        bool beam_bad = false;
        for (int b = 0; b < n_beam_; ++b) {
            double den_re = 0.0;
            for (int i = 0; i < n; ++i) {
                const cplx prod =
                    std::conj(steer_[f][b * n + i]) * X[static_cast<std::size_t>(i) * n_beam_ + b];
                den_re += prod.real();
            }
            if (!(den_re > 0.0) || !std::isfinite(den_re)) {
                beam_bad = true;
                break;
            }
            const double inv_den = 1.0 / den_re;
            for (int i = 0; i < n; ++i)
                w_new[f][b * n + i] = X[static_cast<std::size_t>(i) * n_beam_ + b] * inv_den;
        }
        if (beam_bad) {
            w_new[f] = w_mvdr_[f];
            ++failed;
            continue;
        }
        ++updated;
    }
    failed_channels_ = failed;
    if (updated == 0 && failed > 0)
        return false;
    w_mvdr_.swap(w_new);
    has_weights_ = true;
    return true;
}

void MvdrEngine::beam_power(const int32_t* frame, float* out) const {
    const int F = p_.num_freq;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const double inv_ks = 1.0 / p_.samples_per_frame;
    std::vector<cplx> R;
    for (int f = 0; f < F; ++f) {
        const int n = static_cast<int>(good_[f].size());
        float* dft = out + static_cast<std::size_t>(f) * n_beam_;
        float* mv = out + (static_cast<std::size_t>(F) + f) * n_beam_;
        if (n == 0) {
            for (int b = 0; b < n_beam_; ++b)
                dft[b] = mv[b] = nan;
            continue;
        }
        covariance(frame, f, R);
        // Exploit Hermitian symmetry of R for 2x fewer FLOPs:
        // Re(w^H R w) = sum_i |w_i|^2 Re(R_ii) + 2 sum_{i>j} Re(conj(w_i) R_ij w_j)
        auto quad = [&](const cplx* w, double wscale) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i) {
                const cplx wi = w[i];
                const cplx* row = &R[static_cast<std::size_t>(i) * n];
                acc += std::norm(wi) * row[i].real();
                cplx off(0.0, 0.0);
                for (int j = 0; j < i; ++j) {
                    off += row[j] * w[j];
                }
                acc += 2.0 * (std::conj(wi) * off).real();
            }
            return acc * wscale * wscale * inv_ks;
        };
        for (int b = 0; b < n_beam_; ++b) {
            dft[b] = static_cast<float>(quad(&steer_[f][b * n], 1.0 / n));
            mv[b] = w_mvdr_[f].empty() ? nan : static_cast<float>(quad(&w_mvdr_[f][b * n], 1.0));
        }
    }
}

std::vector<float> MvdrEngine::wng() const {
    std::vector<float> out(static_cast<std::size_t>(p_.num_freq) * n_beam_, 0.0f);
    if (!has_weights_)
        return out;
    for (int f = 0; f < p_.num_freq; ++f) {
        const int n = static_cast<int>(good_[f].size());
        if (w_mvdr_[f].empty())
            continue;
        for (int b = 0; b < n_beam_; ++b) {
            double norm2 = 0.0;
            for (int i = 0; i < n; ++i)
                norm2 += std::norm(w_mvdr_[f][b * n + i]);
            out[f * n_beam_ + b] = static_cast<float>(n * norm2);
        }
    }
    return out;
}

std::size_t MvdrEngine::weights_frame_size() const {
    const std::size_t nfb = static_cast<std::size_t>(p_.num_freq) * n_beam_;
    return 2 * sizeof(int64_t) + nfb * p_.num_elements * 2 * sizeof(float) + nfb * sizeof(float);
}

void MvdrEngine::write_weights(uint8_t* out, int64_t frame_index, int64_t n_window) const {
    std::memset(out, 0, weights_frame_size());
    std::memcpy(out, &frame_index, sizeof(int64_t));
    std::memcpy(out + sizeof(int64_t), &n_window, sizeof(int64_t));
    const int F = p_.num_freq, N = p_.num_elements;
    float* w = reinterpret_cast<float*>(out + 2 * sizeof(int64_t));
    float* wng_out = w + static_cast<std::size_t>(F) * n_beam_ * N * 2;
    if (has_weights_) {
        for (int f = 0; f < F; ++f) {
            const int n = static_cast<int>(good_[f].size());
            if (w_mvdr_[f].empty())
                continue;
            for (int b = 0; b < n_beam_; ++b)
                for (int i = 0; i < n; ++i) {
                    const cplx v = w_mvdr_[f][b * n + i];
                    const std::size_t o =
                        ((static_cast<std::size_t>(f) * n_beam_ + b) * N + good_[f][i]) * 2;
                    w[o] = static_cast<float>(v.real());
                    w[o + 1] = static_cast<float>(v.imag());
                }
        }
    }
    const auto g = wng();
    std::memcpy(wng_out, g.data(), g.size() * sizeof(float));
}

} // namespace charts_mvdr
