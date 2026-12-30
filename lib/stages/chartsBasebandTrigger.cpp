#include "chartsBasebandTrigger.hpp"

#include "StageFactory.hpp"
#include "chartsGpuFdmtBridge.hpp"
#include "chartsMetadata.hpp"
#include "kotekanLogging.hpp"
#include "restServer.hpp"
#include "visUtil.hpp"

#include "fmt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

using kotekan::BasebandHostRingBuffer;
using kotekan::bufferContainer;
using kotekan::chartsBasebandTrigger;
using kotekan::Config;
using kotekan::Stage;
using nlohmann::json;

REGISTER_KOTEKAN_STAGE(chartsBasebandTrigger);

namespace kotekan {

namespace {

bool write_all_fd(int fd, const void* data, std::size_t size) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    std::size_t rem = size;
    while (rem > 0) {
        const ssize_t w = ::write(fd, ptr, rem);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        ptr += w;
        rem -= static_cast<std::size_t>(w);
    }
    return true;
}

bool write_json_atomic(const std::filesystem::path& path, const json& doc) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const std::filesystem::path tmp = path.string() + ".tmp";
    const std::string text = doc.dump(2) + "\n";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (fd < 0) {
        return false;
    }
    const bool ok = write_all_fd(fd, text.data(), text.size()) && (::fsync(fd) == 0);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

std::string unix_ns_to_iso_utc(uint64_t unix_ns) {
    const std::time_t secs = static_cast<std::time_t>(unix_ns / 1000000000ULL);
    const uint64_t us = (unix_ns % 1000000000ULL) / 1000ULL;
    std::tm tm_utc{};
    gmtime_r(&secs, &tm_utc);
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%S") << "." << std::setw(6) << std::setfill('0')
        << us << "Z";
    return oss.str();
}

std::string unix_s_to_compact_stamp(uint64_t unix_ns) {
    const std::time_t secs = static_cast<std::time_t>(unix_ns / 1000000000ULL);
    const uint64_t ms = (unix_ns % 1000000000ULL) / 1000000ULL;
    std::tm tm_utc{};
    gmtime_r(&secs, &tm_utc);
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y%m%dT%H%M%S") << "_" << std::setw(3) << std::setfill('0')
        << ms;
    return oss.str();
}

std::string sanitize_tag(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-'
            || c == '+' || c == '_' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? "unknown" : out;
}

/// Build the 28-byte compact metadata record prefix compatible with chartsTriggeredRawWrite
/// and charts_utils.core.beam_tracker.TrackerFrameHeader.
std::array<uint8_t, 28> pack_compact_header(const BasebandHostRingBuffer::FrameMeta& meta) {
    std::array<uint8_t, 28> hdr{};
    const uint32_t compact_size = 24U;
    std::memcpy(hdr.data() + 0, &compact_size, sizeof(uint32_t));
    std::memcpy(hdr.data() + 4, &meta.frame_counter, sizeof(int32_t));
    // bytes [8..11] = 0 padding (matching chartsMetadata struct alignment)
    std::memcpy(hdr.data() + 12, &meta.fpga_seq_num, sizeof(int64_t));
    std::memcpy(hdr.data() + 20, &meta.time0_fpga_us, sizeof(uint64_t));
    return hdr;
}

uint64_t now_unix_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t directory_bytes_used(const std::string& dir) {
    uint64_t total = 0;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec) {
        return 0;
    }
    for (std::filesystem::recursive_directory_iterator it(
             dir, std::filesystem::directory_options::skip_permission_denied, ec),
         end;
         !ec && it != end; it.increment(ec)) {
        std::error_code st_ec;
        if (it->is_regular_file(st_ec) && !st_ec) {
            const uint64_t sz = it->file_size(st_ec);
            if (!st_ec) {
                total += sz;
            }
        }
    }
    return total;
}

} // namespace

// =============================================================================
// BasebandHostRingBuffer
// =============================================================================

void BasebandHostRingBuffer::configure(std::size_t num_subbands, std::size_t frame_bytes,
                                       uint32_t max_beams, uint32_t sample_bytes,
                                       double ring_duration_s, double frame_period_s,
                                       double max_ring_gib, int64_t samples_per_data_set,
                                       double sample_period_s) {
    _frame_bytes = frame_bytes;
    _max_beams = std::max<uint32_t>(1, max_beams);
    _sample_bytes = std::max<uint32_t>(1, sample_bytes);
    _frame_period_s = std::max(1.0e-4, frame_period_s);
    _samples_per_data_set = std::max<int64_t>(1, samples_per_data_set);
    _sample_period_s = std::max(1.0e-9, sample_period_s);

    const std::size_t n_sb = std::max<std::size_t>(1, num_subbands);
    _desired_frames = std::max<std::size_t>(
        4, static_cast<std::size_t>(std::ceil(ring_duration_s / _frame_period_s)));
    const uint64_t max_bytes =
        static_cast<uint64_t>(std::max(0.25, max_ring_gib) * 1024.0 * 1024.0 * 1024.0);
    const uint64_t bytes_per_step = static_cast<uint64_t>(n_sb) * static_cast<uint64_t>(_frame_bytes);
    const std::size_t max_frames =
        (bytes_per_step > 0) ? static_cast<std::size_t>(max_bytes / bytes_per_step) : _desired_frames;
    _ring_frames =
        std::max<std::size_t>(4, std::min(_desired_frames, std::max<std::size_t>(4, max_frames)));
    _clamped_by_max_gib = (_ring_frames < _desired_frames);

    _subbands.clear();
    _subbands.reserve(n_sb);
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        auto sr = std::make_unique<SubbandRing>();
        sr->storage.resize(_ring_frames * _frame_bytes, 0);
        sr->slots = std::make_unique<Slot[]>(_ring_frames);
        sr->write_count.store(0, std::memory_order_relaxed);
        _subbands.push_back(std::move(sr));
    }
}

bool BasebandHostRingBuffer::read_slot_meta(const Slot& slot, FrameMeta& out, int max_attempts) {
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const uint64_t g1 = slot.gen.load(std::memory_order_acquire);
        if ((g1 & 1ULL) != 0ULL || g1 == 0ULL) {
            continue;
        }
        const FrameMeta m = slot.meta;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t g2 = slot.gen.load(std::memory_order_acquire);
        if (g1 == g2) {
            out = m;
            return true;
        }
    }
    return false;
}

void BasebandHostRingBuffer::push_frame(std::size_t sb, const uint8_t* data, std::size_t bytes,
                                        const FrameMeta& meta) {
    if (sb >= _subbands.size() || !data || _ring_frames == 0 || bytes != _frame_bytes) {
        return;
    }
    auto& sr = *_subbands[sb];
    const uint64_t wc = sr.write_count.load(std::memory_order_relaxed);
    const std::size_t slot_idx = static_cast<std::size_t>(wc % _ring_frames);
    Slot& slot = sr.slots[slot_idx];

    const uint64_t g0 = slot.gen.load(std::memory_order_relaxed);
    // Mark slot odd (writer active) with release semantics
    slot.gen.store(g0 + 1ULL, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    uint8_t* dst = sr.storage.data() + slot_idx * _frame_bytes;
    std::memcpy(dst, data, _frame_bytes);
    slot.meta = meta;

    // Mark slot even (stable) with release semantics
    slot.gen.store(g0 + 2ULL, std::memory_order_release);
    sr.write_count.store(wc + 1ULL, std::memory_order_release);
}

bool BasebandHostRingBuffer::newest_seq(std::size_t sb, int64_t& seq_out,
                                        uint64_t& time_us_out) const {
    if (sb >= _subbands.size() || _ring_frames == 0) {
        return false;
    }
    const auto& sr = *_subbands[sb];
    const uint64_t wc = sr.write_count.load(std::memory_order_acquire);
    if (wc == 0) {
        return false;
    }
    const std::size_t idx = static_cast<std::size_t>((wc - 1ULL) % _ring_frames);
    FrameMeta m{};
    if (!read_slot_meta(sr.slots[idx], m, 4)) {
        return false;
    }
    seq_out = m.fpga_seq_num;
    time_us_out = m.time0_fpga_us;
    return true;
}

bool BasebandHostRingBuffer::available_seq_range(int64_t& seq_oldest, int64_t& seq_newest,
                                                 uint64_t& time_oldest_us,
                                                 uint64_t& time_newest_us) const {
    if (_subbands.empty() || _ring_frames == 0) {
        return false;
    }
    bool have_any = false;
    for (std::size_t sb = 0; sb < _subbands.size(); ++sb) {
        const auto& sr = *_subbands[sb];
        const uint64_t wc = sr.write_count.load(std::memory_order_acquire);
        if (wc == 0) {
            return false;
        }
        // Leave 2 slots safety margin from overwrite frontier
        const uint64_t oldest_idx_abs = (wc > _ring_frames - 2U) ? (wc - (_ring_frames - 2U)) : 0ULL;
        const uint64_t newest_idx_abs = wc - 1ULL;
        const Slot& s_old = sr.slots[oldest_idx_abs % _ring_frames];
        const Slot& s_new = sr.slots[newest_idx_abs % _ring_frames];

        FrameMeta mo{}, mn{};
        if (!read_slot_meta(s_old, mo, 4) || !read_slot_meta(s_new, mn, 4)) {
            continue;
        }
        if (!have_any) {
            seq_oldest = mo.fpga_seq_num;
            seq_newest = mn.fpga_seq_num;
            time_oldest_us = mo.time0_fpga_us;
            time_newest_us = mn.time0_fpga_us;
            have_any = true;
        } else {
            if (mo.fpga_seq_num > seq_oldest) {
                seq_oldest = mo.fpga_seq_num;
                time_oldest_us = mo.time0_fpga_us;
            }
            if (mn.fpga_seq_num < seq_newest) {
                seq_newest = mn.fpga_seq_num;
                time_newest_us = mn.time0_fpga_us;
            }
        }
    }
    return have_any && (seq_newest >= seq_oldest);
}

void BasebandHostRingBuffer::extract_beam_columns(const uint8_t* src, std::size_t frame_bytes,
                                                  uint32_t max_beams, uint32_t sample_bytes,
                                                  const std::vector<uint32_t>& beam_ids,
                                                  std::vector<uint8_t>& dst) {
    const std::size_t row_in_bytes = static_cast<std::size_t>(max_beams) * sample_bytes;
    const std::size_t n_rows = (row_in_bytes > 0) ? (frame_bytes / row_in_bytes) : 0;
    const std::size_t n_sel = beam_ids.size();
    const std::size_t row_out_bytes = n_sel * sample_bytes;
    dst.resize(n_rows * row_out_bytes);
    uint8_t* out = dst.data();

    if (sample_bytes == 1U) {
        if (n_sel == 1U) {
            const std::size_t b0 = beam_ids[0];
            for (std::size_t r = 0; r < n_rows; ++r) {
                out[r] = src[r * max_beams + b0];
            }
            return;
        }
        if (n_sel == 2U) {
            const std::size_t b0 = beam_ids[0];
            const std::size_t b1 = beam_ids[1];
            for (std::size_t r = 0; r < n_rows; ++r) {
                const uint8_t* row = src + r * max_beams;
                out[2 * r] = row[b0];
                out[2 * r + 1] = row[b1];
            }
            return;
        }
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = src + r * max_beams;
            uint8_t* dst_row = out + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    if (sample_bytes == 2U) {
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        auto* out16 = reinterpret_cast<uint16_t*>(out);
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint16_t* row = src16 + r * max_beams;
            uint16_t* dst_row = out16 + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    for (std::size_t r = 0; r < n_rows; ++r) {
        const uint8_t* row = src + r * row_in_bytes;
        uint8_t* dst_row = out + r * row_out_bytes;
        for (std::size_t k = 0; k < n_sel; ++k) {
            std::memcpy(dst_row + k * sample_bytes, row + beam_ids[k] * sample_bytes, sample_bytes);
        }
    }
}

BasebandHostRingBuffer::DumpSliceResult
BasebandHostRingBuffer::dump_selected_window(const std::string& out_dir,
                                             const std::vector<int>& subband_ids,
                                             const std::vector<uint32_t>& beam_ids,
                                             int64_t seq_start, int64_t seq_end,
                                             uint32_t frames_per_file) const {
    DumpSliceResult res;
    const std::size_t n_sb = _subbands.size();
    if (_subbands.empty() || _ring_frames == 0 || beam_ids.empty()
        || subband_ids.size() != n_sb) {
        res.error = "Ring buffer not configured or empty beam_ids";
        return res;
    }
    for (uint32_t b : beam_ids) {
        if (b >= _max_beams) {
            res.error = "Selected beam_id out of range";
            return res;
        }
    }

    // Phase 1: Scan candidate slots per subband (seqlock-safe with acquire fence) and intersect
    // available sequences overlapping [seq_start, seq_end] across ALL subbands.
    std::vector<std::map<int64_t, std::size_t>> sb_seq_to_slot(n_sb);
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        const auto& sr = *_subbands[sb];
        const uint64_t wc = sr.write_count.load(std::memory_order_acquire);
        if (wc == 0) {
            res.error = fmt::format("Subband {:d} has no ingested frames in ring buffer",
                                    subband_ids[sb]);
            return res;
        }
        const uint64_t n_avail = std::min<uint64_t>(wc, _ring_frames - 1U);
        const uint64_t first_abs = wc - n_avail;
        for (uint64_t k = 0; k < n_avail; ++k) {
            const std::size_t sidx = static_cast<std::size_t>((first_abs + k) % _ring_frames);
            FrameMeta meta{};
            if (!read_slot_meta(sr.slots[sidx], meta, 4)) {
                continue;
            }
            const int64_t seq = meta.fpga_seq_num;
            if ((seq + _samples_per_data_set > seq_start) && (seq <= seq_end)) {
                sb_seq_to_slot[sb][seq] = sidx;
            }
        }
    }

    // Build sorted intersection of FPGA sequences present in ALL subbands (oldest-first!)
    std::vector<int64_t> common_seqs;
    common_seqs.reserve(sb_seq_to_slot[0].size());
    for (const auto& kv : sb_seq_to_slot[0]) {
        const int64_t seq = kv.first;
        bool in_all = true;
        for (std::size_t sb = 1; sb < n_sb; ++sb) {
            if (sb_seq_to_slot[sb].find(seq) == sb_seq_to_slot[sb].end()) {
                in_all = false;
                break;
            }
        }
        if (in_all) {
            common_seqs.push_back(seq);
        }
    }

    if (common_seqs.empty()) {
        res.error = "No ring buffer frames matched requested FPGA sequence window across all subbands";
        return res;
    }

    // Phase 2 & 3 (bounded-memory streaming): extract and write selected beams in oldest-first
    // chunks interleaved across all subbands so peak heap stays < ~0.5 GiB (instead of buffering
    // multi-GiB high-DM sweeps in RAM) while advancing all subbands together ahead of overwrite.
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        res.error = "Failed to create dump directory: " + ec.message();
        return res;
    }

    std::vector<int> open_fds(n_sb, -1);
    std::vector<uint32_t> file_nums(n_sb, 0);
    std::vector<uint32_t> frames_in_file(n_sb, 0);
    std::vector<std::string> cur_paths(n_sb);

    auto cleanup_on_failure = [&]() {
        for (int& fd : open_fds) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
        std::error_code rm_ec;
        std::filesystem::remove_all(out_dir, rm_ec);
        res.ok = false;
        res.files.clear();
        res.total_bytes = 0;
        res.frames_written_per_subband.assign(n_sb, 0);
        res.files_written_per_subband.assign(n_sb, 0);
    };

    auto sync_and_close_sb = [&](std::size_t sb) -> bool {
        if (open_fds[sb] < 0) {
            return true;
        }
        const int sync_rc = ::fsync(open_fds[sb]);
        const int saved_errno = errno;
        ::close(open_fds[sb]);
        open_fds[sb] = -1;
        if (sync_rc != 0) {
            res.error =
                fmt::format("fsync error on {:s}: {:s}", cur_paths[sb], strerror(saved_errno));
            return false;
        }
        return true;
    };

    json sel_manifest = {
        {"beam_ids", beam_ids},
        {"num_selected_beams", beam_ids.size()},
        {"file_names", json::array()},
        {"stream_max_beams", json::array()},
        {"stream_sample_bytes", json::array()},
    };
    for (int sb_id : subband_ids) {
        sel_manifest["file_names"].push_back(fmt::format("formed_beam_chunk{:d}", sb_id));
        sel_manifest["stream_max_beams"].push_back(_max_beams);
        sel_manifest["stream_sample_bytes"].push_back(_sample_bytes);
    }
    if (!write_json_atomic(std::filesystem::path(out_dir) / "beam_selection.json", sel_manifest)) {
        res.error = "Failed to write beam_selection.json";
        cleanup_on_failure();
        return res;
    }

    const uint32_t fpf = std::max<uint32_t>(1, frames_per_file);
    const std::size_t chunk_cap = std::max<std::size_t>(1, std::min<std::size_t>(fpf, 32U));
    res.frames_written_per_subband.assign(n_sb, 0);
    res.files_written_per_subband.assign(n_sb, 0);

    struct StagedFrame {
        FrameMeta meta;
        std::vector<uint8_t> payload;
    };
    std::vector<std::vector<StagedFrame>> chunk_staged(n_sb);
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        chunk_staged[sb].reserve(chunk_cap);
    }
    std::vector<StagedFrame> per_seq_frames(n_sb);

    bool have_written = false;
    FrameMeta first_meta{};
    FrameMeta last_meta{};

    for (std::size_t offset = 0; offset < common_seqs.size(); offset += chunk_cap) {
        const std::size_t end_idx = std::min(common_seqs.size(), offset + chunk_cap);
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            chunk_staged[sb].clear();
        }

        // Stage one bounded chunk interleaved across subbands (oldest-frame-first)
        for (std::size_t ci = offset; ci < end_idx; ++ci) {
            const int64_t seq = common_seqs[ci];
            bool all_copied = true;
            for (std::size_t sb = 0; sb < n_sb; ++sb) {
                const auto& sr = *_subbands[sb];
                const std::size_t sidx = sb_seq_to_slot[sb][seq];
                const Slot& slot = sr.slots[sidx];
                const uint8_t* src = sr.storage.data() + sidx * _frame_bytes;

                FrameMeta copied_meta{};
                bool copied_ok = false;
                for (int attempt = 0; attempt < 2; ++attempt) {
                    const uint64_t g1 = slot.gen.load(std::memory_order_acquire);
                    if ((g1 & 1ULL) != 0ULL || g1 == 0ULL) {
                        res.torn_retries++;
                        continue;
                    }
                    copied_meta = slot.meta;
                    extract_beam_columns(src, _frame_bytes, _max_beams, _sample_bytes, beam_ids,
                                         per_seq_frames[sb].payload);
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint64_t g2 = slot.gen.load(std::memory_order_acquire);
                    if (g1 == g2 && copied_meta.fpga_seq_num == seq) {
                        per_seq_frames[sb].meta = copied_meta;
                        copied_ok = true;
                        break;
                    }
                    res.torn_retries++;
                }
                if (!copied_ok) {
                    all_copied = false;
                    break;
                }
            }
            if (all_copied) {
                if (!have_written) {
                    first_meta = per_seq_frames[0].meta;
                    have_written = true;
                }
                last_meta = per_seq_frames[0].meta;
                for (std::size_t sb = 0; sb < n_sb; ++sb) {
                    chunk_staged[sb].push_back(std::move(per_seq_frames[sb]));
                }
            }
        }

        // Flush this bounded chunk to disk before staging the next chunk
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            for (const auto& sf : chunk_staged[sb]) {
                if (open_fds[sb] < 0) {
                    cur_paths[sb] = fmt::format("{:s}/formed_beam_chunk{:d}_{:07d}.bin", out_dir,
                                                subband_ids[sb], file_nums[sb]);
                    open_fds[sb] =
                        ::open(cur_paths[sb].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
                    if (open_fds[sb] < 0) {
                        res.error = fmt::format("Failed to open {:s}: {:s}", cur_paths[sb],
                                                strerror(errno));
                        cleanup_on_failure();
                        return res;
                    }
                    frames_in_file[sb] = 0;
                    res.files.push_back(std::filesystem::path(cur_paths[sb]).filename().string());
                    res.files_written_per_subband[sb]++;
                }

                const auto hdr = pack_compact_header(sf.meta);
                if (!write_all_fd(open_fds[sb], hdr.data(), hdr.size())
                    || !write_all_fd(open_fds[sb], sf.payload.data(), sf.payload.size())) {
                    res.error = fmt::format("Write error on {:s}: {:s}", cur_paths[sb],
                                            strerror(errno));
                    cleanup_on_failure();
                    return res;
                }
                res.total_bytes += hdr.size() + sf.payload.size();
                res.frames_written_per_subband[sb]++;
                frames_in_file[sb]++;

                if (frames_in_file[sb] >= fpf) {
                    if (!sync_and_close_sb(sb)) {
                        cleanup_on_failure();
                        return res;
                    }
                    file_nums[sb]++;
                }
            }
        }
    }

    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        if (!sync_and_close_sb(sb)) {
            cleanup_on_failure();
            return res;
        }
    }

    if (!have_written) {
        res.error = "All candidate ring buffer frames were overwritten during seqlock staging";
        cleanup_on_failure();
        return res;
    }

    // Record exact actual sequence/time coverage (end of last frame!) and truncation flag
    res.actual_seq_start = first_meta.fpga_seq_num;
    res.actual_seq_end = last_meta.fpga_seq_num + _samples_per_data_set;
    res.actual_time_start_us = first_meta.time0_fpga_us;
    res.actual_time_end_us =
        last_meta.time0_fpga_us
        + static_cast<uint64_t>(
            std::llround(static_cast<double>(_samples_per_data_set) * _sample_period_s * 1.0e6));
    res.truncated = (res.actual_seq_start > seq_start);

    uint32_t total_frames = 0;
    for (uint32_t c : res.frames_written_per_subband) {
        total_frames += c;
    }
    res.ok = (total_frames > 0);
    if (!res.ok && res.error.empty()) {
        res.error = "No ring buffer frames written";
    }
    return res;
}

// =============================================================================
// chartsBasebandTrigger Stage
// =============================================================================

chartsBasebandTrigger::chartsBasebandTrigger(Config& config, const std::string& unique_name,
                                             bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&chartsBasebandTrigger::main_thread, this)) {

    const auto formed_names = config.get<std::vector<std::string>>(unique_name, "formed_beam_bufs");
    _gpu_fdmt_trigger = config.get_default<bool>(unique_name, "gpu_fdmt_trigger", false);
    const auto fb_names = config.get_default<std::vector<std::string>>(
        unique_name, "fine_filterbank_bufs", std::vector<std::string>{});
    if (formed_names.empty()) {
        throw std::invalid_argument("chartsBasebandTrigger: formed_beam_bufs must be non-empty");
    }
    if (!_gpu_fdmt_trigger && fb_names.size() != formed_names.size()) {
        throw std::invalid_argument(
            "chartsBasebandTrigger: fine_filterbank_bufs must match formed_beam_bufs when "
            "gpu_fdmt_trigger is false");
    }

    _subband_ids = config.get_default<std::vector<int>>(unique_name, "subbands", {});
    if (_subband_ids.empty()) {
        for (std::size_t i = 0; i < formed_names.size(); ++i) {
            _subband_ids.push_back(static_cast<int>(i));
        }
    }
    if (_subband_ids.size() != formed_names.size()) {
        throw std::invalid_argument(
            "chartsBasebandTrigger: subbands length must match formed_beam_bufs");
    }

    _node_id = config.get_default<std::string>(unique_name, "node_id", "node0");
    _endpoint_prefix =
        config.get_default<std::string>(unique_name, "endpoint_prefix", "/transient_trigger");
    if (_endpoint_prefix.empty() || _endpoint_prefix.front() != '/') {
        throw std::invalid_argument("chartsBasebandTrigger: endpoint_prefix must start with '/'");
    }
    _dump_directory = config.get_default<std::string>(unique_name, "dump_directory",
                                                      "/dev/shm/charts_campaign/transient_dumps");
    _fallback_dump_directory = config.get_default<std::string>(
        unique_name, "fallback_dump_directory", "/data/charts_campaign/held_raw/baseband_triggers");
    _alerts_jsonl_path = config.get_default<std::string>(
        unique_name, "alerts_jsonl_path", "/data/charts_campaign/logs/transient_alerts.jsonl");
    _output_format = config.get_default<std::string>(unique_name, "output_format", "int4x2");
    _output_scale = config.get_default<float>(unique_name, "output_scale", 0.6f);
    _gains_file = config.get_default<std::string>(unique_name, "gains_file", "");
    _sefd_weights_file = config.get_default<std::string>(unique_name, "sefd_weights_file", "");

    _max_beams = static_cast<uint32_t>(std::max(1, config.get_default<int>(unique_name, "max_beams", 8)));
    _sample_bytes =
        static_cast<uint32_t>(std::max(1, config.get_default<int>(unique_name, "sizeof_formed_sample", 1)));
    _fb_sample_bytes = static_cast<uint32_t>(
        std::max(2, config.get_default<int>(unique_name, "sizeof_filterbank_sample", 2)));
    _frames_per_file =
        static_cast<uint32_t>(std::max(1, config.get_default<int>(unique_name, "frames_per_file", 20)));
    _sample_period_s = config.get_default<double>(unique_name, "sample_period_s",
                                                  charts::constants::fpga_time_resolution_s);
    _samples_per_data_set =
        config.get_default<int64_t>(unique_name, "samples_per_data_set", 15360);
    _pre_margin_s = std::max(0.05, config.get_default<double>(unique_name, "pre_margin_s", 0.35));
    _post_margin_s = std::max(0.05, config.get_default<double>(unique_name, "post_margin_s", 0.35));
    _min_free_disk_gb = std::max(1.0, config.get_default<double>(unique_name, "min_free_disk_gb", 25.0));
    _max_dump_dir_gib = std::max(0.0, config.get_default<double>(unique_name, "max_dump_dir_gib", 40.0));
    _max_dumps_per_hour = static_cast<uint32_t>(
        std::max(1, config.get_default<int>(unique_name, "max_dumps_per_hour", 12)));
    _max_total_dumps = static_cast<uint32_t>(
        std::max(1, config.get_default<int>(unique_name, "max_total_dumps", 200)));
    _manual_cooldown_s =
        std::max(0.0, config.get_default<double>(unique_name, "manual_trigger_cooldown_s", 5.0));
    _max_manual_dumps_per_hour = static_cast<uint32_t>(
        std::max(1, config.get_default<int>(unique_name, "max_manual_dumps_per_hour", 30)));
    _enabled = config.get_default<bool>(unique_name, "enabled", true);
    _auto_dump_enabled = config.get_default<bool>(unique_name, "auto_dump_enabled", true);
    _trigger_cpu_affinity =
        config.get_default<std::vector<int>>(unique_name, "trigger_cpu_affinity", {10, 11, 12, 13});

    // Register buffer consumers
    _formed_bufs.reserve(formed_names.size());
    for (std::size_t i = 0; i < formed_names.size(); ++i) {
        Buffer* b_form = buffer_container.get_buffer(formed_names[i]);
        b_form->register_consumer(unique_name);
        _formed_bufs.push_back(b_form);
    }
    if (!_gpu_fdmt_trigger) {
        _fine_fb_bufs.reserve(fb_names.size());
        for (std::size_t i = 0; i < fb_names.size(); ++i) {
            Buffer* b_fb = buffer_container.get_buffer(fb_names[i]);
            b_fb->register_consumer(unique_name);
            _fine_fb_bufs.push_back(b_fb);
        }
    }

    // Configure Real-Time Full-Band 18.75 kHz Dispersed Trigger Engine FIRST so auto-floored
    // ring_duration_s uses the engine's actual active band edges (_f_low_mhz / _f_high_mhz).
    FineDispersedConfig fcfg;
    fcfg.subbands = _subband_ids;
    fcfg.n_local_freq =
        static_cast<std::size_t>(std::max(1, config.get_default<int>(unique_name, "num_local_freq", 336)));
    fcfg.upchan_factor =
        static_cast<std::size_t>(std::max(1, config.get_default<int>(unique_name, "upchan_factor", 16)));
    fcfg.fine_collapse_factor = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "fine_collapse_factor", 1)));
    fcfg.invert_fine_freq_order =
        config.get_default<bool>(unique_name, "invert_fine_freq_order", true);
    fcfg.freq_start_mhz = config.get_default<double>(unique_name, "freq_start_mhz", 300.0);
    fcfg.coarse_step_mhz = config.get_default<double>(unique_name, "coarse_step_mhz", 0.3);
    fcfg.ref_freq_mhz = config.get_default<double>(
        unique_name, "ref_freq_mhz", charts::constants::charts_frequency_end_hz * 1.0e-6);
    const std::size_t presum_blocks = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "filterbank_presum_blocks", 20)));
    fcfg.sample_period_s = _sample_period_s;
    fcfg.samples_per_frame = static_cast<std::size_t>(_samples_per_data_set);
    fcfg.bins_per_frame =
        std::max<std::size_t>(1, (fcfg.samples_per_frame / fcfg.upchan_factor) / presum_blocks);
    fcfg.dt_bin_s = static_cast<double>(fcfg.upchan_factor * presum_blocks) * _sample_period_s;
    fcfg.max_beams = _max_beams;

    const double req_ring_duration_s =
        config.get_default<double>(unique_name, "ring_duration_s", 28.0);
    const double min_sweep_ring_s =
        FineChannelDispersedEngine::sweep_seconds_for_config(fcfg, 1050.0) + _pre_margin_s
        + _post_margin_s + 3.5;
    const double effective_ring_duration_s = std::max(req_ring_duration_s, min_sweep_ring_s);
    fcfg.history_s = std::max(effective_ring_duration_s,
                              config.get_default<double>(unique_name, "dispersion_history_s",
                                                         effective_ring_duration_s));
    fcfg.snr_threshold = config.get_default<float>(unique_name, "dispersed_snr_threshold", 7.5f);
    fcfg.dm0_ratio_min = config.get_default<float>(unique_name, "dm0_ratio_min", 1.5f);
    fcfg.max_veto_beam_ratio = config.get_default<float>(unique_name, "max_veto_beam_ratio", 0.45f);
    fcfg.veto_snr_max = config.get_default<float>(unique_name, "veto_snr_max", 5.0f);
    fcfg.rfi_ch_sigma = config.get_default<float>(unique_name, "rfi_ch_sigma", 5.0f);
    fcfg.cooldown_s = config.get_default<double>(unique_name, "cooldown_s", 30.0);
    fcfg.rfi_notch_ranges_mhz = config.get_default<std::string>(
        unique_name, "rfi_notch_ranges_mhz",
        "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0");
    fcfg.veto_beam_ids.clear();
    for (int vb : config.get_default<std::vector<int>>(unique_name, "veto_beam_ids",
                                                       {static_cast<int>(_max_beams) - 1})) {
        if (vb >= 0 && static_cast<uint32_t>(vb) < _max_beams) {
            fcfg.veto_beam_ids.push_back(static_cast<uint32_t>(vb));
        }
    }
    // When GPU FDMT is active, keep host _engine lightweight (metadata/sweep math only; zero host
    // z-ring allocation!) while GPU 0 owns the 2-tier rolling int8 ring + 2-stage FDMT search.
    if (_gpu_fdmt_trigger) {
        fcfg.history_s = 1.0;
    }
    _engine.configure(fcfg);

    if (_gpu_fdmt_trigger) {
        ChartsGpuFdmtBridge::instance().register_sink(
            _endpoint_prefix, [this](const FineDispersedEvent& ev, double latency_ms) {
                handle_dispersed_event(ev, latency_ms);
            });
    }

    // Configure Host-RAM Tier-1 Baseband Ring Buffer using engine's exact DM=1050 sweep floor
    const double engine_ring_floor_s =
        _engine.sweep_seconds_for_dm(1050.0) + _pre_margin_s + _post_margin_s + 3.5;
    const double final_ring_duration_s = std::max(effective_ring_duration_s, engine_ring_floor_s);
    if (final_ring_duration_s > req_ring_duration_s + 1.0e-6) {
        INFO("chartsBasebandTrigger: Auto-floored ring_duration_s from {:.2f} s to {:.2f} s "
             "(DM=1050 sweep={:.2f} s + margins + 3.5 s safety)",
             req_ring_duration_s, final_ring_duration_s, _engine.sweep_seconds_for_dm(1050.0));
    }
    const double max_ring_gib = config.get_default<double>(unique_name, "max_ring_gib", 64.0);
    const double frame_period_s = static_cast<double>(_samples_per_data_set) * _sample_period_s;
    const std::size_t formed_frame_bytes = _formed_bufs[0]->frame_size;
    _ring.configure(_formed_bufs.size(), formed_frame_bytes, _max_beams, _sample_bytes,
                    final_ring_duration_s, frame_period_s, max_ring_gib, _samples_per_data_set,
                    _sample_period_s);
    if (_ring.was_clamped()) {
        if (_ring.ring_duration_s() < 10.0) {
            FATAL_ERROR("chartsBasebandTrigger: max_ring_gib={:.2f} GiB clamped ring_frames from "
                        "{:d} to {:d} ({:.2f} s < 10.0 s minimum)!",
                        max_ring_gib, _ring.desired_frames(), _ring.ring_frames(),
                        _ring.ring_duration_s());
        } else {
            WARN("chartsBasebandTrigger: max_ring_gib={:.2f} GiB clamped ring_frames from {:d} to "
                 "{:d} ({:.2f} s < desired {:.2f} s); high-DM sweeps may be truncated!",
                 max_ring_gib, _ring.desired_frames(), _ring.ring_frames(), _ring.ring_duration_s(),
                 final_ring_duration_s);
        }
    }

    INFO("chartsBasebandTrigger: Armed unified Tier-2->Tier-1 engine (node={:s}, subbands={:d}, "
         "ring={:d} fr / {:.2f} s / {:.2f} GiB host RAM, fine_ch={:d}/{:d} active @ {:.2f} ms, "
         "auto_dump={:s}, cap={:d}/hr)",
         _node_id, _subband_ids.size(), _ring.ring_frames(), _ring.ring_duration_s(),
         static_cast<double>(_ring.total_ring_bytes()) / (1024.0 * 1024.0 * 1024.0),
         _engine.stats().active_channels, _engine.stats().total_channels, fcfg.dt_bin_s * 1e3,
         _auto_dump_enabled ? "ON" : "OFF", _max_dumps_per_hour);

    // Register unified REST API
    auto& rest = restServer::instance();
    rest.register_get_callback(_endpoint_prefix + "/status",
                               [this](connectionInstance& conn) { conn.send_json_reply(status()); });
    rest.register_post_callback(
        _endpoint_prefix + "/beam_targets", [this](connectionInstance& conn, json& req) {
            try {
                conn.send_json_reply(update_beam_targets(req));
            } catch (const std::exception& ex) {
                conn.send_error(ex.what(), HTTP_RESPONSE::BAD_REQUEST);
            }
        });
    rest.register_post_callback(
        _endpoint_prefix + "/set_thresholds", [this](connectionInstance& conn, json& req) {
            try {
                conn.send_json_reply(set_thresholds(req));
            } catch (const std::exception& ex) {
                conn.send_error(ex.what(), HTTP_RESPONSE::BAD_REQUEST);
            }
        });
    rest.register_post_callback(
        _endpoint_prefix + "/enable", [this](connectionInstance& conn, json& req) {
            try {
                conn.send_json_reply(set_enabled(req));
            } catch (const std::exception& ex) {
                conn.send_error(ex.what(), HTTP_RESPONSE::BAD_REQUEST);
            }
        });
    rest.register_post_callback(
        _endpoint_prefix + "/manual_trigger", [this](connectionInstance& conn, json& req) {
            try {
                conn.send_json_reply(manual_trigger(req));
            } catch (const std::exception& ex) {
                conn.send_error(ex.what(), HTTP_RESPONSE::BAD_REQUEST);
            }
        });
}

chartsBasebandTrigger::~chartsBasebandTrigger() {
    if (_gpu_fdmt_trigger) {
        ChartsGpuFdmtBridge::instance().unregister_sink(_endpoint_prefix);
    }
    _stopping.store(true, std::memory_order_release);
    _fb_queue_cv.notify_all();
    _dump_queue_cv.notify_all();
    auto& rest = restServer::instance();
    rest.remove_get_callback(_endpoint_prefix + "/status");
    rest.remove_json_callback(_endpoint_prefix + "/beam_targets");
    rest.remove_json_callback(_endpoint_prefix + "/set_thresholds");
    rest.remove_json_callback(_endpoint_prefix + "/enable");
    rest.remove_json_callback(_endpoint_prefix + "/manual_trigger");
    stop();
    join();
    for (Buffer* buf : _formed_bufs) {
        if (buf) {
            buf->unregister_consumer(unique_name, true);
        }
    }
    for (Buffer* buf : _fine_fb_bufs) {
        if (buf) {
            buf->unregister_consumer(unique_name, true);
        }
    }
}

void chartsBasebandTrigger::pin_current_thread_off_dpdk() const {
    if (_trigger_cpu_affinity.empty()) {
        return;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : _trigger_cpu_affinity) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &cpuset);
        }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

void chartsBasebandTrigger::main_thread() {
    // Keep lightweight zero-backpressure buffer ingest threads (main_thread + formed_beam_ingest_worker)
    // on Kotekan's real-time cpu_affinity (isolated from DPDK AND from heavy OpenMP trigger compute).
    // Heavy compute (fine_filterbank_compute_worker) and async disk dumps (dump_worker_loop) pin
    // themselves to trigger_cpu_affinity.
    std::vector<std::thread> ingest_threads;
    ingest_threads.reserve(_formed_bufs.size());
    for (std::size_t sb = 0; sb < _formed_bufs.size(); ++sb) {
        ingest_threads.emplace_back(&chartsBasebandTrigger::formed_beam_ingest_worker, this, sb);
    }

    std::thread dump_thread(&chartsBasebandTrigger::dump_worker_loop, this);

    if (_gpu_fdmt_trigger) {
        // GPU 0 (cudaFineFdmtTriggerCommand) performs Tier-2 FDMT entirely on-device and invokes
        // handle_dispersed_event() asynchronously via ChartsGpuFdmtBridge. Zero CPU filterbank scan!
        while (!stop_thread) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } else {
        std::thread fb_compute_thread(&chartsBasebandTrigger::fine_filterbank_compute_worker, this);
        // Fast zero-backpressure fine-filterbank buffer drain on main_thread
        fine_filterbank_ingest_worker();

        _stopping.store(true, std::memory_order_release);
        _fb_queue_cv.notify_all();
        if (fb_compute_thread.joinable()) {
            fb_compute_thread.join();
        }
    }

    _stopping.store(true, std::memory_order_release);
    _fb_queue_cv.notify_all();
    _dump_queue_cv.notify_all();

    for (auto& t : ingest_threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    if (dump_thread.joinable()) {
        dump_thread.join();
    }
}

void chartsBasebandTrigger::formed_beam_ingest_worker(std::size_t sb_idx) {
    Buffer* buf = _formed_bufs[sb_idx];
    int frame_id = 0;
    while (!stop_thread) {
        const timespec timeout = double_to_ts(current_time() + 0.2);
        const int wait_rc = buf->wait_for_full_frame_timeout(unique_name, frame_id, timeout);
        if (wait_rc == -1) {
            break;
        }
        if (wait_rc == 1) {
            continue;
        }
        uint8_t* frame = buf->frames[frame_id];
        BasebandHostRingBuffer::FrameMeta meta{};
        if (auto cm = get_charts_metadata(buf, frame_id)) {
            constexpr uint64_t kMinValidUnixUs = 1577836800000000ULL;
            meta.frame_counter = cm->has_frame_counter() ? cm->get_frame_counter() : -1;
            meta.fpga_seq_num = cm->has_fpga_seq_num() ? cm->get_fpga_seq_num() : -1;
            const uint64_t raw_t0 =
                cm->has_time0_fpga() ? static_cast<uint64_t>(cm->get_time0_fpga()) : 0ULL;
            meta.time0_fpga_us =
                (raw_t0 >= kMinValidUnixUs) ? raw_t0 : (now_unix_ns() / 1000ULL);
        }
        _ring.push_frame(sb_idx, frame, buf->frame_size, meta);
        buf->mark_frame_empty(unique_name, frame_id);
        frame_id = (frame_id + 1) % buf->num_frames;
    }
}

void chartsBasebandTrigger::fine_filterbank_ingest_worker() {
    const std::size_t n_sb = _fine_fb_bufs.size();
    std::vector<int> frame_ids(n_sb, 0);
    std::vector<uint8_t*> ptrs(n_sb, nullptr);
    std::vector<int64_t> seqs(n_sb, 0);
    std::vector<uint64_t> times_us(n_sb, 0);
    std::vector<bool> have(n_sb, false);

    auto release_sb = [&](std::size_t i) {
        if (have[i]) {
            _fine_fb_bufs[i]->mark_frame_empty(unique_name, frame_ids[i]);
            frame_ids[i] = (frame_ids[i] + 1) % _fine_fb_bufs[i]->num_frames;
            ptrs[i] = nullptr;
            have[i] = false;
        }
    };

    while (!stop_thread) {
        bool aborted = false;
        bool timed_out = false;
        for (std::size_t i = 0; i < n_sb; ++i) {
            if (!have[i]) {
                const timespec timeout = double_to_ts(current_time() + 0.2);
                const int wait_rc =
                    _fine_fb_bufs[i]->wait_for_full_frame_timeout(unique_name, frame_ids[i], timeout);
                if (wait_rc == -1) {
                    aborted = true;
                    break;
                }
                if (wait_rc == 1) {
                    timed_out = true;
                    break;
                }
                ptrs[i] = _fine_fb_bufs[i]->frames[frame_ids[i]];
                if (auto cm = get_charts_metadata(_fine_fb_bufs[i], frame_ids[i])) {
                    constexpr uint64_t kMinValidUnixUs = 1577836800000000ULL;
                    seqs[i] = cm->has_fpga_seq_num() ? cm->get_fpga_seq_num() : 0;
                    const uint64_t raw_t0 =
                        cm->has_time0_fpga() ? static_cast<uint64_t>(cm->get_time0_fpga()) : 0ULL;
                    times_us[i] = (raw_t0 >= kMinValidUnixUs) ? raw_t0 : (now_unix_ns() / 1000ULL);
                } else {
                    seqs[i] = 0;
                    times_us[i] = now_unix_ns() / 1000ULL;
                }
                have[i] = true;
            }
        }
        if (aborted) {
            break;
        }
        if (timed_out) {
            continue;
        }

        if (n_sb > 1) {
            int64_t max_seq = seqs[0];
            bool all_equal = true;
            for (std::size_t i = 1; i < n_sb; ++i) {
                if (seqs[i] != seqs[0]) {
                    all_equal = false;
                }
                max_seq = std::max(max_seq, seqs[i]);
            }
            if (!all_equal) {
                for (std::size_t i = 0; i < n_sb; ++i) {
                    if (seqs[i] < max_seq) {
                        release_sb(i);
                    }
                }
                continue;
            }
        }

        // Fast memcpy (~0.4 ms) and immediate buffer release so host_fine_filterbank_buffer
        // can NEVER backpressure GPU or DPDK ingest!
        StagedFbFrame staged;
        staged.seq = seqs[0];
        staged.time_unix_ns = (times_us[0] > 0) ? (times_us[0] * 1000ULL) : now_unix_ns();
        staged.subbands.resize(n_sb);
        for (std::size_t i = 0; i < n_sb; ++i) {
            const std::size_t sz = _fine_fb_bufs[i]->frame_size;
            staged.subbands[i].resize(sz);
            std::memcpy(staged.subbands[i].data(), ptrs[i], sz);
            release_sb(i);
        }

        {
            std::lock_guard<std::mutex> lk(_fb_queue_mutex);
            while (_fb_queue.size() >= 8U) {
                _fb_queue.pop_front();
                _fb_frames_dropped.fetch_add(1ULL, std::memory_order_relaxed);
            }
            _fb_queue.push_back(std::move(staged));
        }
        _fb_queue_cv.notify_one();
    }

    for (std::size_t i = 0; i < n_sb; ++i) {
        release_sb(i);
    }
}

void chartsBasebandTrigger::fine_filterbank_compute_worker() {
    pin_current_thread_off_dpdk();
    const std::size_t n_sb = _fine_fb_bufs.size();

    while (true) {
        StagedFbFrame staged;
        {
            std::unique_lock<std::mutex> lk(_fb_queue_mutex);
            _fb_queue_cv.wait(lk, [this]() { return _stopping.load() || !_fb_queue.empty(); });
            if (_stopping.load() && _fb_queue.empty()) {
                break;
            }
            staged = std::move(_fb_queue.front());
            _fb_queue.pop_front();
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<FineDispersedEvent> events;
        bool is_enabled = true;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            is_enabled = _enabled;
            if (is_enabled) {
                const std::size_t n_bins = _engine.config().bins_per_frame;
                if (_fb_sample_bytes == 4U) {
                    std::vector<const float*> f32_ptrs(n_sb);
                    for (std::size_t i = 0; i < n_sb; ++i) {
                        f32_ptrs[i] = reinterpret_cast<const float*>(staged.subbands[i].data());
                    }
                    events = _engine.push_frame_f32(f32_ptrs, n_bins, staged.seq, staged.time_unix_ns);
                } else {
                    std::vector<const uint16_t*> f16_ptrs(n_sb);
                    for (std::size_t i = 0; i < n_sb; ++i) {
                        f16_ptrs[i] = reinterpret_cast<const uint16_t*>(staged.subbands[i].data());
                    }
                    events = _engine.push_frame_fp16(f16_ptrs, n_bins, staged.seq, staged.time_unix_ns);
                }
            }
        }
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if (!is_enabled) {
            continue;
        }

        for (const auto& ev : events) {
            handle_dispersed_event(ev, elapsed_ms);
        }
    }
}

void chartsBasebandTrigger::handle_dispersed_event(const FineDispersedEvent& ev,
                                                   double elapsed_ms) {
    DumpRequest dreq;
    bool enqueue_dump = false;
    json alert_rec;
    {
        std::lock_guard<std::mutex> lk(_mutex);
        if (!_enabled) {
            return;
        }
        constexpr uint64_t kMinValidUnixNs = 1577836800000000000ULL;
        const uint64_t safe_toa_ns =
            (ev.toa_unix_ns >= kMinValidUnixNs) ? ev.toa_unix_ns : now_unix_ns();
        const uint64_t ev_num = ++_event_counter;
        const std::string tag = sanitize_tag(ev.target_name);
        const std::string ev_id = fmt::format("{:s}_{:s}_b{:d}_ev{:04d}",
                                              unix_s_to_compact_stamp(safe_toa_ns), tag,
                                              ev.beam_id, ev_num);
        alert_rec = {
            {"schema_version", "2.0"},
            {"event_id", ev_id},
            {"trigger_type", "dispersed_auto"},
            {"trigger_backend", _gpu_fdmt_trigger ? "gpu_fdmt" : "cpu_fine"},
            {"stage", unique_name},
            {"node_id", _node_id},
            {"subbands", _subband_ids},
            {"beam_id", ev.beam_id},
            {"veto_beam_id", ev.veto_beam_id},
            {"target", ev.target_name},
            {"ra_deg", ev.ra_deg},
            {"dec_deg", ev.dec_deg},
            {"dm", ev.dm},
            {"snr", ev.snr},
            {"snr_dm0", ev.snr_dm0},
            {"dm0_ratio", ev.dm0_ratio},
            {"veto_snr", ev.veto_snr},
            {"veto_ratio", ev.veto_ratio},
            {"width_bins", ev.width_bins},
            {"width_ms", ev.width_ms},
            {"toa_unix_ns", safe_toa_ns},
            {"toa_utc", unix_ns_to_iso_utc(safe_toa_ns)},
            {"ref_freq_mhz", ev.ref_freq_mhz},
            {"sweep_s", ev.sweep_s},
            {"subband_snrs", ev.subband_snrs},
            {"min_loo_snr", ev.min_loo_snr},
            {"max_subband_frac", ev.max_subband_frac},
            {"latency_ms", elapsed_ms},
        };
        _last_dispersed_event = alert_rec;
        _recent_alerts.push_back(alert_rec);
        while (_recent_alerts.size() > 64) {
            _recent_alerts.pop_front();
        }

        if (_auto_dump_enabled) {
            const double now_s = current_time();
            std::lock_guard<std::mutex> qlk(_dump_queue_mutex);
            if (ev.sweep_s > (_ring.ring_duration_s() - 0.5)) {
                alert_rec["dump_enqueued"] = false;
                alert_rec["dump_skip_reason"] = "sweep_exceeds_ring";
            } else if (_dump_queue.size() >= 4U) {
                alert_rec["dump_enqueued"] = false;
                alert_rec["dump_skip_reason"] = "dump_queue_full";
            } else if (_total_auto_dumps >= _max_total_dumps
                       || !check_and_record_hourly_cap_locked(now_s)) {
                _rejected_rate_cap++;
                alert_rec["dump_enqueued"] = false;
                alert_rec["dump_skip_reason"] = "rate_limit_or_total_cap";
            } else {
                _total_auto_dumps++;
                enqueue_dump = true;
                alert_rec["dump_enqueued"] = true;
                dreq.event_id = ev_id;
                dreq.trigger_type = "dispersed_auto";
                dreq.reason = _gpu_fdmt_trigger ? "gpu_fdmt_dispersed_trigger"
                                                : "fine_channel_dispersed_trigger";
                dreq.beam_id = ev.beam_id;
                dreq.veto_beam_id = ev.veto_beam_id;
                dreq.beam_ids = {ev.beam_id};
                if (ev.veto_beam_id != ev.beam_id && ev.veto_beam_id < _max_beams) {
                    dreq.beam_ids.push_back(ev.veto_beam_id);
                }
                dreq.target_name = ev.target_name;
                dreq.ra_deg = ev.ra_deg;
                dreq.dec_deg = ev.dec_deg;
                dreq.dm = ev.dm;
                dreq.snr = ev.snr;
                dreq.snr_dm0 = ev.snr_dm0;
                dreq.dm0_ratio = ev.dm0_ratio;
                dreq.veto_snr = ev.veto_snr;
                dreq.veto_ratio = ev.veto_ratio;
                dreq.width_bins = ev.width_bins;
                dreq.width_ms = ev.width_ms;
                dreq.toa_unix_ns = safe_toa_ns;
                dreq.ref_freq_mhz = ev.ref_freq_mhz;
                dreq.sweep_s = ev.sweep_s;
                dreq.pre_margin_s = _pre_margin_s;
                dreq.post_margin_s = _post_margin_s;
                const int64_t pre_samp =
                    static_cast<int64_t>(std::llround(_pre_margin_s / _sample_period_s));
                const int64_t post_samp =
                    static_cast<int64_t>(std::llround(_post_margin_s / _sample_period_s));
                dreq.seq_start = std::max<int64_t>(0, ev.fpga_seq_fhigh - pre_samp);
                dreq.seq_end = ev.fpga_seq_flow + post_samp;
                dreq.subband_snrs = ev.subband_snrs;
                dreq.min_loo_snr = ev.min_loo_snr;
                _dump_queue.push_back(std::move(dreq));
            }
        } else {
            alert_rec["dump_enqueued"] = false;
        }
    }

    INFO("DISPERSED {:s} TRIGGER! [node={:s} beam={:d} target={:s}] DM={:.2f} "
         "S/N={:.2f} dm0_ratio={:.2f} veto_snr={:.2f} w={:.2f}ms sweep={:.2f}s dump={:s}",
         _gpu_fdmt_trigger ? "GPU-FDMT" : "FINE-CHANNEL", _node_id, ev.beam_id, ev.target_name,
         ev.dm, ev.snr, ev.dm0_ratio, ev.veto_snr, ev.width_ms, ev.sweep_s,
         enqueue_dump ? "ENQUEUED" : "SKIPPED");
    append_alert_jsonl(alert_rec);

    if (enqueue_dump) {
        _dump_queue_cv.notify_one();
    }
}

void chartsBasebandTrigger::dump_worker_loop() {
    pin_current_thread_off_dpdk();
    while (true) {
        DumpRequest req;
        {
            std::unique_lock<std::mutex> lk(_dump_queue_mutex);
            _dump_queue_cv.wait(lk, [this]() { return _stopping.load() || !_dump_queue.empty(); });
            if (_stopping.load() && _dump_queue.empty()) {
                break;
            }
            req = std::move(_dump_queue.front());
            _dump_queue.pop_front();
        }
        _dump_in_flight.store(true, std::memory_order_release);
        execute_dump_request(req);
        _dump_in_flight.store(false, std::memory_order_release);
    }
}

std::string chartsBasebandTrigger::resolve_dump_root(uint64_t est_bytes,
                                                     std::string& chosen_tier) const {
    auto has_space = [&](const std::string& dir, double dir_cap_gib) -> bool {
        if (dir.empty()) {
            return false;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            return false;
        }
        auto sp = std::filesystem::space(dir, ec);
        if (ec) {
            return false;
        }
        const uint64_t reserve =
            static_cast<uint64_t>(_min_free_disk_gb * 1024.0 * 1024.0 * 1024.0);
        if (sp.available <= (reserve + est_bytes)) {
            return false;
        }
        if (dir_cap_gib > 0.0) {
            const uint64_t cap_bytes =
                static_cast<uint64_t>(dir_cap_gib * 1024.0 * 1024.0 * 1024.0);
            const uint64_t used_bytes = directory_bytes_used(dir);
            if (used_bytes + est_bytes > cap_bytes) {
                return false;
            }
        }
        return true;
    };

    if (has_space(_dump_directory, _max_dump_dir_gib)) {
        chosen_tier = "primary";
        return _dump_directory;
    }
    if (has_space(_fallback_dump_directory, 0.0)) {
        chosen_tier = "held_raw_fallback";
        return _fallback_dump_directory;
    }
    chosen_tier = "insufficient_space";
    return "";
}

void chartsBasebandTrigger::execute_dump_request(const DumpRequest& req) {
    // Wait briefly if seq_end is still arriving (post_margin_s), up to post_margin_s + 1.0 s
    const auto wait_deadline =
        std::chrono::steady_clock::now()
        + std::chrono::milliseconds(static_cast<int>((req.post_margin_s + 1.0) * 1000.0));
    while (!_stopping.load() && std::chrono::steady_clock::now() < wait_deadline) {
        int64_t s_old = 0, s_new = 0;
        uint64_t t_old = 0, t_new = 0;
        if (_ring.available_seq_range(s_old, s_new, t_old, t_new) && s_new >= req.seq_end) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    const double frame_period_s = static_cast<double>(_samples_per_data_set) * _sample_period_s;
    const double window_s =
        std::max(frame_period_s,
                 static_cast<double>(std::max<int64_t>(0, req.seq_end - req.seq_start))
                     * _sample_period_s);
    const uint64_t est_frames = static_cast<uint64_t>(std::ceil(window_s / frame_period_s)) + 1ULL;
    const uint64_t per_frame_payload = static_cast<uint64_t>(_samples_per_data_set)
                                       * static_cast<uint64_t>(_engine.config().n_local_freq)
                                       * static_cast<uint64_t>(req.beam_ids.size())
                                       * static_cast<uint64_t>(_sample_bytes);
    const uint64_t est_bytes =
        est_frames * static_cast<uint64_t>(_subband_ids.size()) * (28ULL + per_frame_payload);

    std::string tier;
    const std::string root = resolve_dump_root(est_bytes, tier);
    if (root.empty()) {
        ERROR("chartsBasebandTrigger: DISK SAFETY TRIP! Neither {:s} nor {:s} has enough free "
              "space for event {:s}",
              _dump_directory, _fallback_dump_directory, req.event_id);
        json disk_full_rec = {
            {"schema_version", "2.0"},
            {"event_id", req.event_id},
            {"trigger_type", req.trigger_type},
            {"reason", req.reason},
            {"status", "disk_full"},
            {"error", "Insufficient free disk space in primary and fallback dump directories"},
            {"storage_tier", tier},
            {"node_id", _node_id},
            {"subbands", _subband_ids},
            {"beam_id", req.beam_id},
            {"veto_beam_id", req.veto_beam_id},
            {"selected_beam_ids", req.beam_ids},
            {"target", req.target_name},
            {"dm", req.dm},
            {"snr", req.snr},
            {"requested_seq_start", req.seq_start},
            {"requested_seq_end", req.seq_end},
            {"estimated_bytes", est_bytes},
            {"created_utc", unix_ns_to_iso_utc(now_unix_ns())},
        };
        std::lock_guard<std::mutex> lk(_mutex);
        if (req.trigger_type == "dispersed_auto" && _total_auto_dumps > 0) {
            --_total_auto_dumps;
            if (!_auto_dump_timestamps_s.empty()) {
                _auto_dump_timestamps_s.pop_back();
            }
        }
        _recent_dumps.push_back(std::move(disk_full_rec));
        while (_recent_dumps.size() > 32) {
            _recent_dumps.pop_front();
        }
        return;
    }

    const std::string out_dir = root + "/" + req.event_id;
    const auto t0 = std::chrono::steady_clock::now();
    const auto slice = _ring.dump_selected_window(out_dir, _subband_ids, req.beam_ids,
                                                  req.seq_start, req.seq_end, _frames_per_file);
    const double dump_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    json manifest = {
        {"schema_version", "2.0"},
        {"event_id", req.event_id},
        {"trigger_type", req.trigger_type},
        {"reason", req.reason},
        {"status", slice.ok ? "ok" : "error"},
        {"error", slice.error},
        {"truncated", slice.truncated},
        {"storage_tier", tier},
        {"node_id", _node_id},
        {"subbands", _subband_ids},
        {"beam_id", req.beam_id},
        {"veto_beam_id", req.veto_beam_id},
        {"selected_beam_ids", req.beam_ids},
        {"target", req.target_name},
        {"ra_deg", req.ra_deg},
        {"dec_deg", req.dec_deg},
        {"dm", req.dm},
        {"snr", req.snr},
        {"snr_dm0", req.snr_dm0},
        {"dm0_ratio", req.dm0_ratio},
        {"veto_snr", req.veto_snr},
        {"veto_ratio", req.veto_ratio},
        {"width_bins", req.width_bins},
        {"width_ms", req.width_ms},
        {"subband_snrs", req.subband_snrs},
        {"min_loo_snr", req.min_loo_snr},
        {"toa_unix_ns", req.toa_unix_ns},
        {"toa_utc", unix_ns_to_iso_utc(req.toa_unix_ns)},
        {"ref_freq_mhz", req.ref_freq_mhz},
        {"sweep_s", req.sweep_s},
        {"pre_margin_s", req.pre_margin_s},
        {"post_margin_s", req.post_margin_s},
        {"requested_seq_start", req.seq_start},
        {"requested_seq_end", req.seq_end},
        {"fpga_seq_start", slice.actual_seq_start},
        {"fpga_seq_end", slice.actual_seq_end},
        {"time_start_us", slice.actual_time_start_us},
        {"time_end_us", slice.actual_time_end_us},
        {"time_start_utc", unix_ns_to_iso_utc(slice.actual_time_start_us * 1000ULL)},
        {"time_end_utc", unix_ns_to_iso_utc(slice.actual_time_end_us * 1000ULL)},
        {"frames_written_per_subband", slice.frames_written_per_subband},
        {"files_written_per_subband", slice.files_written_per_subband},
        {"files", slice.files},
        {"total_bytes", slice.total_bytes},
        {"torn_retries", slice.torn_retries},
        {"dump_elapsed_s", dump_s},
        {"output_format", _output_format},
        {"output_scale", _output_scale},
        {"samples_per_data_set", _samples_per_data_set},
        {"sample_period_s", _sample_period_s},
        {"num_local_freq", _engine.config().n_local_freq},
        {"gains_file", _gains_file},
        {"sefd_weights_file", _sefd_weights_file},
        {"dump_dir", out_dir},
        {"created_utc", unix_ns_to_iso_utc(now_unix_ns())},
    };
    if (slice.ok) {
        if (!write_json_atomic(std::filesystem::path(out_dir) / "trigger_event.json", manifest)) {
            manifest["status"] = "error";
            manifest["error"] = "Failed to write trigger_event.json";
        }
    }

    {
        std::lock_guard<std::mutex> lk(_mutex);
        if (slice.ok) {
            _last_dump_path = out_dir;
        }
        _recent_dumps.push_back(manifest);
        while (_recent_dumps.size() > 32) {
            _recent_dumps.pop_front();
        }
    }

    if (slice.ok) {
        std::ostringstream beams_oss;
        for (std::size_t i = 0; i < req.beam_ids.size(); ++i) {
            if (i > 0) {
                beams_oss << ",";
            }
            beams_oss << req.beam_ids[i];
        }
        INFO("chartsBasebandTrigger: Dumped Tier-1 baseband event {:s} -> {:s} ({:.2f} MiB, "
             "beams=[{:s}], seq=[{:d}..{:d}], truncated={:s}, {:.2f}s, tier={:s})",
             req.event_id, out_dir, static_cast<double>(slice.total_bytes) / (1024.0 * 1024.0),
             beams_oss.str(), slice.actual_seq_start, slice.actual_seq_end,
             slice.truncated ? "true" : "false", dump_s, tier);
    } else {
        ERROR("chartsBasebandTrigger: Dump failed for event {:s}: {:s}", req.event_id, slice.error);
    }
}

void chartsBasebandTrigger::append_alert_jsonl(const json& record) {
    if (_alerts_jsonl_path.empty()) {
        return;
    }
    try {
        std::filesystem::path p(_alerts_jsonl_path);
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        std::ofstream af(_alerts_jsonl_path, std::ios::app);
        if (af.is_open()) {
            af << record.dump() << "\n";
        }
    } catch (...) {
    }
}

bool chartsBasebandTrigger::check_and_record_hourly_cap_locked(double now_s) {
    while (!_auto_dump_timestamps_s.empty() && (now_s - _auto_dump_timestamps_s.front()) > 3600.0) {
        _auto_dump_timestamps_s.pop_front();
    }
    if (_auto_dump_timestamps_s.size() >= _max_dumps_per_hour) {
        return false;
    }
    _auto_dump_timestamps_s.push_back(now_s);
    return true;
}

json chartsBasebandTrigger::status() const {
    std::lock_guard<std::mutex> lk(_mutex);
    int64_t seq_old = 0, seq_new = 0;
    uint64_t t_old = 0, t_new = 0;
    const bool has_range = _ring.available_seq_range(seq_old, seq_new, t_old, t_new);
    const double ring_span_s =
        has_range ? (static_cast<double>(seq_new - seq_old) * _sample_period_s) : 0.0;

    const auto& st = _engine.stats();
    const auto& cfg = _engine.config();

    json beams_arr = json::array();
    for (const auto& bt : _engine.beam_targets()) {
        beams_arr.push_back({
            {"beam_id", bt.beam_id},
            {"target_name", bt.target_name},
            {"role", bt.role},
            {"ra_deg", bt.ra_deg},
            {"dec_deg", bt.dec_deg},
            {"enabled", bt.enabled},
            {"target_dm", bt.target_dm},
            {"dm_half_width", bt.dm_half_width},
            {"dm_step", bt.dm_step},
        });
    }

    json recent_alerts_arr = json::array();
    for (const auto& a : _recent_alerts) {
        recent_alerts_arr.push_back(a);
    }
    json recent_dumps_arr = json::array();
    for (const auto& d : _recent_dumps) {
        recent_dumps_arr.push_back(d);
    }

    std::vector<uint64_t> ingested;
    for (std::size_t sb = 0; sb < _ring.num_subbands(); ++sb) {
        ingested.push_back(_ring.frames_ingested(sb));
    }

    json gpu_engine_status;
    if (_gpu_fdmt_trigger) {
        gpu_engine_status = ChartsGpuFdmtBridge::instance().query_engine_status(_endpoint_prefix);
    }

    const uint64_t total_alerts_emitted =
        (_gpu_fdmt_trigger && gpu_engine_status.is_object()
         && gpu_engine_status.contains("alerts_emitted"))
            ? gpu_engine_status["alerts_emitted"].get<uint64_t>()
            : st.alerts_emitted;

    json engine_json;
    if (_gpu_fdmt_trigger && gpu_engine_status.is_object() && !gpu_engine_status.empty()) {
        engine_json = gpu_engine_status;
        engine_json["rejected_rate_cap"] = _rejected_rate_cap;
        engine_json.erase("beam_targets");
        if (gpu_engine_status.contains("beam_targets")
            && gpu_engine_status["beam_targets"].is_array()) {
            beams_arr = gpu_engine_status["beam_targets"];
        }
    } else {
        engine_json = {
            {"backend", _gpu_fdmt_trigger ? "gpu_fdmt" : "cpu_fine"},
            {"frames_processed", st.frames_processed},
            {"total_bins", st.total_bins},
            {"active_channels", st.active_channels},
            {"total_channels", st.total_channels},
            {"dt_ms", cfg.dt_bin_s * 1e3},
            {"f_low_mhz", _engine.f_low_mhz()},
            {"f_high_mhz", _engine.f_high_mhz()},
            {"ref_freq_mhz", cfg.ref_freq_mhz},
            {"z_ring_mib", static_cast<double>(st.ring_bytes) / (1024.0 * 1024.0)},
            {"dropped_bins", st.dropped_bins},
            {"seq_gaps", st.seq_gaps},
            {"rejected_dm0", st.rejected_dm0},
            {"rejected_veto", st.rejected_veto},
            {"rejected_subband", st.rejected_subband},
            {"rejected_cross_beam", st.rejected_cross_beam},
            {"rejected_cooldown", st.rejected_cooldown},
            {"rejected_rate_cap", _rejected_rate_cap},
            {"ema_reseeds", st.ema_reseeds},
            {"dynamic_rfi_channels_last", st.dynamic_rfi_channels_last},
            {"last_frame_ms", st.last_frame_ms},
            {"ema_frame_ms", st.ema_frame_ms},
            {"trigger_frames_dropped", _fb_frames_dropped.load(std::memory_order_relaxed)},
        };
    }

    return {
        {"version", _gpu_fdmt_trigger
                        ? "chartsBasebandTrigger v2.1 (GPU 2-Tier FDMT -> Host-RAM Ring)"
                        : "chartsBasebandTrigger v2.0 (Unified 18.75kHz Tier-2->Tier-1 Host-RAM Ring)"},
        {"gpu_fdmt_trigger", _gpu_fdmt_trigger},
        {"node_id", _node_id},
        {"subbands", _subband_ids},
        {"enabled", _enabled},
        {"auto_dump_enabled", _auto_dump_enabled},
        {"output_format", _output_format},
        {"output_scale", _output_scale},
        {"dump_directory", _dump_directory},
        {"fallback_dump_directory", _fallback_dump_directory},
        {"min_free_disk_gb", _min_free_disk_gb},
        {"max_dump_dir_gib", _max_dump_dir_gib},
        {"max_dumps_per_hour", _max_dumps_per_hour},
        {"max_total_dumps", _max_total_dumps},
        {"manual_trigger_cooldown_s", _manual_cooldown_s},
        {"max_manual_dumps_per_hour", _max_manual_dumps_per_hour},
        {"auto_dumps_written", _total_auto_dumps},
        {"manual_dumps_written", _total_manual_dumps},
        {"total_dispersed_alerts", total_alerts_emitted},
        {"total_triggers_fired", total_alerts_emitted},
        {"dump_in_flight", _dump_in_flight.load()},
        {"last_dump_path", _last_dump_path},
        {"last_dispersed_event", _last_dispersed_event},
        {"thresholds",
         {
             {"snr_threshold", cfg.snr_threshold},
             {"dm0_ratio_min", cfg.dm0_ratio_min},
             {"max_veto_beam_ratio", cfg.max_veto_beam_ratio},
             {"veto_snr_max", cfg.veto_snr_max},
             {"cooldown_s", cfg.cooldown_s},
             {"pre_margin_s", _pre_margin_s},
             {"post_margin_s", _post_margin_s},
         }},
        {"ring_buffer",
         {
             {"ring_frames", _ring.ring_frames()},
             {"ring_duration_s", _ring.ring_duration_s()},
             {"ring_gib", static_cast<double>(_ring.total_ring_bytes()) / (1024.0 * 1024.0 * 1024.0)},
             {"frames_ingested", ingested},
             {"has_data", has_range},
             {"available_span_s", ring_span_s},
             {"seq_oldest", seq_old},
             {"seq_newest", seq_new},
             {"time_oldest_utc", has_range ? unix_ns_to_iso_utc(t_old * 1000ULL) : ""},
             {"time_newest_utc", has_range ? unix_ns_to_iso_utc(t_new * 1000ULL) : ""},
         }},
        {"engine", engine_json},
        {"beam_targets", beams_arr},
        {"recent_alerts", recent_alerts_arr},
        {"recent_dumps", recent_dumps_arr},
    };
}

json chartsBasebandTrigger::update_beam_targets(const json& req) {
    if (!req.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }
    std::vector<json> items;
    if (req.contains("beams") && req["beams"].is_array()) {
        for (const auto& item : req["beams"]) {
            items.push_back(item);
        }
    } else if (req.contains("beam_id")) {
        items.push_back(req);
    } else {
        throw std::invalid_argument("Expected 'beams' array or single 'beam_id' object");
    }

    std::vector<FineBeamTargetSpec> updated_specs;
    bool any_reset_ema = false;
    {
        std::lock_guard<std::mutex> lk(_mutex);
        for (const auto& item : items) {
            if (!item.is_object() || !item.contains("beam_id")) {
                continue;
            }
            const int bid = item.at("beam_id").get<int>();
            if (bid < 0 || static_cast<uint32_t>(bid) >= _max_beams) {
                throw std::invalid_argument(fmt::format("beam_id {:d} out of range", bid));
            }
            FineBeamTargetSpec spec;
            spec.beam_id = static_cast<uint32_t>(bid);
            spec.target_name =
                item.value("target_name", item.value("target", "beam_" + std::to_string(bid)));
            spec.role = item.value("role", "science");
            spec.ra_deg = item.value("ra_deg", 0.0);
            spec.dec_deg = item.value("dec_deg", 0.0);
            spec.enabled = item.value("enabled", spec.role != "veto");
            spec.target_dm = item.value("target_dm", item.value("dm", 0.0));
            spec.dm_half_width = item.value("dm_half_width", 4.0);
            spec.dm_step = item.value("dm_step", 0.5);
            if (item.contains("dm_trials") && item["dm_trials"].is_array()) {
                for (const auto& d : item["dm_trials"]) {
                    spec.dm_trials.push_back(d.get<double>());
                }
            }
            const bool reset_ema = item.value("reset_ema", true);
            any_reset_ema = any_reset_ema || reset_ema;
            _engine.update_beam_target(spec, reset_ema);
            updated_specs.push_back(std::move(spec));
        }
    }
    if (_gpu_fdmt_trigger && !updated_specs.empty()) {
        ChartsGpuFdmtBridge::instance().push_beam_targets(_endpoint_prefix, updated_specs,
                                                          any_reset_ema);
    }
    return {{"updated", static_cast<uint32_t>(updated_specs.size())}, {"status", "ok"}};
}

json chartsBasebandTrigger::set_thresholds(const json& req) {
    if (!req.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }
    std::lock_guard<std::mutex> lk(_mutex);
    auto cfg = _engine.config();
    const float snr_th = req.value("dispersed_snr_threshold", req.value("snr_threshold", cfg.snr_threshold));
    const float dm0_min = req.value("dm0_ratio_min", cfg.dm0_ratio_min);
    const float max_vr = req.value("max_veto_beam_ratio", cfg.max_veto_beam_ratio);
    const float veto_max = req.value("veto_snr_max", cfg.veto_snr_max);
    const double cd_s = req.value("cooldown_s", cfg.cooldown_s);
    _engine.update_thresholds(snr_th, dm0_min, max_vr, veto_max, cd_s);
    if (_gpu_fdmt_trigger) {
        ChartsGpuFdmtBridge::instance().push_thresholds(_endpoint_prefix, snr_th, dm0_min, max_vr,
                                                        veto_max, cd_s);
    }

    if (req.contains("auto_dump_enabled")) {
        _auto_dump_enabled = req["auto_dump_enabled"].get<bool>();
    }
    if (req.contains("pre_margin_s")) {
        _pre_margin_s = std::max(0.05, req["pre_margin_s"].get<double>());
    }
    if (req.contains("post_margin_s")) {
        _post_margin_s = std::max(0.05, req["post_margin_s"].get<double>());
    }
    if (req.contains("max_dumps_per_hour")) {
        _max_dumps_per_hour = static_cast<uint32_t>(std::max(1, req["max_dumps_per_hour"].get<int>()));
    }
    if (req.contains("max_total_dumps")) {
        _max_total_dumps = static_cast<uint32_t>(std::max(1, req["max_total_dumps"].get<int>()));
    }
    if (req.contains("min_free_disk_gb")) {
        _min_free_disk_gb = std::max(1.0, req["min_free_disk_gb"].get<double>());
    }
    if (req.contains("max_dump_dir_gib")) {
        _max_dump_dir_gib = std::max(0.0, req["max_dump_dir_gib"].get<double>());
    }
    if (req.value("reset_quota", false)) {
        _total_auto_dumps = 0;
        _auto_dump_timestamps_s.clear();
    }
    return {{"status", "ok"}};
}

json chartsBasebandTrigger::set_enabled(const json& req) {
    std::lock_guard<std::mutex> lk(_mutex);
    if (req.contains("enabled")) {
        _enabled = req["enabled"].get<bool>();
        if (_gpu_fdmt_trigger) {
            ChartsGpuFdmtBridge::instance().push_enabled(_endpoint_prefix, _enabled);
        }
    }
    if (req.contains("auto_dump_enabled")) {
        _auto_dump_enabled = req["auto_dump_enabled"].get<bool>();
    }
    return {{"enabled", _enabled}, {"auto_dump_enabled", _auto_dump_enabled}};
}

json chartsBasebandTrigger::manual_trigger(const json& req) {
    int64_t seq_old = 0, seq_new = 0;
    uint64_t t_old = 0, t_new = 0;
    if (!_ring.available_seq_range(seq_old, seq_new, t_old, t_new)) {
        throw std::runtime_error("Baseband ring buffer has no ingested frames yet");
    }

    DumpRequest dreq;
    {
        std::lock_guard<std::mutex> lk(_mutex);
        const auto targets = _engine.beam_targets();
        const uint32_t bid = static_cast<uint32_t>(req.value("beam_id", 0));
        if (bid >= _max_beams) {
            throw std::invalid_argument("beam_id out of range");
        }

        const double now_s = current_time();
        if (_has_last_manual_trigger && _manual_cooldown_s > 0.0
            && (now_s - _last_manual_trigger_s) < _manual_cooldown_s) {
            throw std::runtime_error(fmt::format(
                "manual_trigger cooldown active ({:.2f}s remaining)",
                _manual_cooldown_s - (now_s - _last_manual_trigger_s)));
        }
        while (!_manual_dump_timestamps_s.empty()
               && (now_s - _manual_dump_timestamps_s.front()) > 3600.0) {
            _manual_dump_timestamps_s.pop_front();
        }
        if (_manual_dump_timestamps_s.size() >= _max_manual_dumps_per_hour) {
            throw std::runtime_error(fmt::format("manual_trigger hourly cap reached ({:d}/hr)",
                                                 _max_manual_dumps_per_hour));
        }

        std::lock_guard<std::mutex> qlk(_dump_queue_mutex);
        if (_dump_queue.size() >= 4U) {
            throw std::runtime_error("manual_trigger rejected: dump queue full (max 4)");
        }

        uint32_t vbid = (_max_beams >= 2) ? (_max_beams - 1U) : bid;
        for (const auto& bt : targets) {
            if (bt.role == "veto") {
                vbid = bt.beam_id;
                break;
            }
        }
        const auto& bspec = targets[bid];
        const double dm = req.value("dm", (bspec.target_dm > 0.0) ? bspec.target_dm : 68.0);
        const double sweep_s = _engine.sweep_seconds_for_dm(dm);
        const double pre_s = std::max(0.05, req.value("pre_margin_s", _pre_margin_s));
        const double post_s = std::max(0.05, req.value("post_margin_s", _post_margin_s));
        const double dur_s = req.value("duration_s", 0.0);
        const double total_span_s = (dur_s > 0.0) ? dur_s : (sweep_s + pre_s + post_s);

        const uint64_t ev_num = ++_event_counter;
        _total_manual_dumps++;
        _has_last_manual_trigger = true;
        _last_manual_trigger_s = now_s;
        _manual_dump_timestamps_s.push_back(now_s);

        const uint64_t toa_ns = t_new * 1000ULL;
        const std::string tname = req.value("target_name", bspec.target_name);
        dreq.event_id = fmt::format("{:s}_manual_{:s}_b{:d}_ev{:04d}",
                                    unix_s_to_compact_stamp(toa_ns), sanitize_tag(tname), bid,
                                    ev_num);
        dreq.trigger_type = "manual";
        dreq.reason = req.value("reason", "operator_manual_trigger");
        dreq.beam_id = bid;
        dreq.veto_beam_id = vbid;
        dreq.beam_ids = {bid};
        if (req.value("include_veto", true) && vbid != bid && vbid < _max_beams) {
            dreq.beam_ids.push_back(vbid);
        }
        dreq.target_name = tname;
        dreq.ra_deg = bspec.ra_deg;
        dreq.dec_deg = bspec.dec_deg;
        dreq.dm = dm;
        dreq.snr = 0.0f;
        dreq.toa_unix_ns = toa_ns;
        dreq.ref_freq_mhz = _engine.config().ref_freq_mhz;
        dreq.sweep_s = sweep_s;
        dreq.pre_margin_s = pre_s;
        dreq.post_margin_s = post_s;

        // Extract trailing [seq_new - total_span, seq_new] from ring buffer (clamped to seq_old)
        const int64_t span_samp =
            static_cast<int64_t>(std::llround(total_span_s / _sample_period_s));
        dreq.seq_end = seq_new;
        dreq.seq_start = std::max(seq_old, seq_new - span_samp);
        _dump_queue.push_back(dreq);
    }
    _dump_queue_cv.notify_one();

    return {
        {"accepted", true},
        {"event_id", dreq.event_id},
        {"trigger_type", "manual"},
        {"node_id", _node_id},
        {"subbands", _subband_ids},
        {"beam_id", dreq.beam_id},
        {"beam_ids", dreq.beam_ids},
        {"target", dreq.target_name},
        {"dm", dreq.dm},
        {"sweep_s", dreq.sweep_s},
        {"seq_start", dreq.seq_start},
        {"seq_end", dreq.seq_end},
        {"dump_dir", _dump_directory + "/" + dreq.event_id},
    };
}

} // namespace kotekan
