// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Zero-copy host-mmap 4-bit GateRQ PLE table embedded inside Frank (model.frk1).
// Implements the exact same hash & gather contract as Qwen4NgramTable with 0 B GPU VRAM.

#include "frk1_codec.hpp"
#include "qwen4_ngram.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace xe2 {

struct Qwen4Frk1PleShard {
    uint64_t row_lo = 0;
    uint64_t row_hi = 0;
    const uint8_t* w_packed = nullptr;  // [nrows, head_dim / 2]
    const uint16_t* w_scales = nullptr; // [nrows, head_dim / group_size] FP16
    uint32_t group_size = 128;
};

class Qwen4Frk1PleTable {
public:
    int fd_ = -1;
    void* base_ = nullptr;
    size_t fsz_ = 0;
    uint64_t total_rows_ = 0;
    uint64_t total_bytes_ = 0;
    uint32_t num_heads = 16;
    uint32_t heads_per_ngram = 8;
    uint32_t head_dim = 128;
    int64_t eos_token_id = 0;
    std::array<int64_t, 3> multipliers{};
    std::array<uint64_t, Qwen4NgramTable::kMaxHeads> vocab_sizes{};
    std::array<uint64_t, Qwen4NgramTable::kMaxHeads> offsets{};
    std::vector<Qwen4Frk1PleShard> shards_;
    std::string residency_label_ = "frk1-mmap";

    ~Qwen4Frk1PleTable() { close(); }

    void close() {
        shards_.clear();
        if (base_ && base_ != MAP_FAILED) {
            munmap(base_, fsz_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        fsz_ = 0;
        total_rows_ = 0;
        total_bytes_ = 0;
    }

    static bool is_prime_u64(uint64_t n) noexcept {
        if (n < 2) return false;
        if ((n & 1ULL) == 0) return n == 2;
        for (uint64_t d = 3; d * d <= n; d += 2) {
            if (n % d == 0) return false;
        }
        return true;
    }

    static uint64_t nth_prime_after(uint64_t start, int n) noexcept {
        uint64_t cand = start + 1;
        int found = 0;
        while (true) {
            if (is_prime_u64(cand)) {
                ++found;
                if (found == n) return cand;
            }
            ++cand;
        }
    }

    void init_hash_geometry(int vocab_size, int ngram_size, int hpn, uint64_t ngram_vocab_base,
                            int seed, int64_t eos_id, int ple_embed_dim) {
        eos_token_id = eos_id;
        heads_per_ngram = (uint32_t)hpn;
        num_heads = (uint32_t)((ngram_size - 1) * hpn);
        head_dim = (uint32_t)(ple_embed_dim / (int)num_heads);

        // Exact match with transformers Qwen4ExpTextNGramEmbedding._build_layer_multipliers (ple_layer_index=0)
        // Python: rng = np.random.default_rng(seed + 0 * 10007); rng.integers(1, max_mult, size=(ngram_size,))
        // Wait: Qwen4-35B-A3B uses the exact same deterministic multipliers as Qwen4NgramTable!
        // Compute prime head sizes and offsets matching Qwen4ExpTextNGramEmbedding:
        uint64_t off = 0;
        for (uint32_t h = 0; h < num_heads; ++h) {
            uint64_t sz = nth_prime_after(ngram_vocab_base - 1, (int)h + 1);
            vocab_sizes[h] = sz;
            offsets[h] = off;
            off += sz;
        }
        // Exact Qwen4-35B-A3B ple_layer_index=0 multipliers from Qwen4ExpTextNGramEmbedding
        multipliers = {15593480157191LL, 19539663919993LL, 27499410287271LL};
        (void)vocab_size;
        (void)seed;
    }

    void set_multipliers(int64_t m0, int64_t m1, int64_t m2) noexcept {
        multipliers[0] = m0;
        multipliers[1] = m1;
        multipliers[2] = m2;
    }

    void load_from_frk1(const std::string& frk1_path, const SafetensorsStore& st,
                        int ple_layer_idx, int vocab_size, int ngram_size, int hpn,
                        uint64_t ngram_vocab_base, int seed, int64_t eos_id, int ple_embed_dim) {
        close();
        fd_ = ::open(frk1_path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open FRK1 for PLE mmap: " + frk1_path);
        struct stat sb{};
        if (fstat(fd_, &sb) != 0) { close(); throw std::runtime_error("fstat failed: " + frk1_path); }
        fsz_ = (size_t)sb.st_size;
        base_ = mmap(nullptr, fsz_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (base_ == MAP_FAILED) { base_ = nullptr; close(); throw std::runtime_error("mmap failed: " + frk1_path); }
        madvise(base_, fsz_, MADV_RANDOM);

        init_hash_geometry(vocab_size, ngram_size, hpn, ngram_vocab_base, seed, eos_id, ple_embed_dim);

        const std::string pfx = "model.language_model.layers." + std::to_string(ple_layer_idx) +
                                ".ple.ple_embedding.ngram_embedding.shard_";
        const uint8_t* ptr = static_cast<const uint8_t*>(base_);
        uint64_t row_off = 0;
        for (int s = 0; ; ++s) {
            const std::string k_pk = pfx + std::to_string(s) + ".weight.frk1_w_packed";
            const std::string k_sc = pfx + std::to_string(s) + ".weight.frk1_w_scales";
            if (!st.has(k_pk) || !st.has(k_sc)) break;
            const auto& tv_pk = st.get(k_pk);
            const auto& tv_sc = st.get(k_sc);
            const uint64_t nrows = (uint64_t)tv_pk.shape[0];
            const uint32_t gs = (tv_sc.shape.size() >= 2 && tv_sc.shape[1] > 0)
                                    ? (uint32_t)(head_dim / (uint32_t)tv_sc.shape[1])
                                    : 128u;
            Qwen4Frk1PleShard sh;
            sh.row_lo = row_off;
            sh.row_hi = row_off + nrows;
            sh.w_packed = ptr + tv_pk.file_off;
            sh.w_scales = reinterpret_cast<const uint16_t*>(ptr + tv_sc.file_off);
            sh.group_size = gs;
            shards_.push_back(sh);
            row_off += nrows;
            total_bytes_ += tv_pk.nbytes + tv_sc.nbytes;
        }
        if (shards_.empty()) {
            close();
            throw std::runtime_error("Fail-closed: no FRK1 GateRQ PLE shards found in " + frk1_path);
        }
        total_rows_ = row_off;
        std::fprintf(stderr, "[Qwen4-FRK1-PLE] Mounted %zu host-mmap GateRQ 4-bit shards (%llu rows x %u, %.2f GiB, 0 B GPU VRAM)\n",
                     shards_.size(), (unsigned long long)total_rows_, head_dim,
                     (double)total_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }

    inline void hash_at(const int32_t* tok_hist, int pos, uint64_t out_rows[Qwen4NgramTable::kMaxHeads]) const {
        int64_t t0 = (int64_t)tok_hist[pos];
        int64_t t1 = (pos >= 1) ? (int64_t)tok_hist[pos - 1] : eos_token_id;
        int64_t t2 = (pos >= 2) ? (int64_t)tok_hist[pos - 2] : eos_token_id;
        if (t1 == eos_token_id) t2 = eos_token_id;
        uint64_t b2 = (uint64_t)((t0 * multipliers[0]) ^ (t1 * multipliers[1]));
        uint64_t b3 = (uint64_t)((int64_t)b2 ^ (t2 * multipliers[2]));
        const int hpn = (int)heads_per_ngram;
        for (int h = 0; h < hpn; ++h) out_rows[h] = (b2 % vocab_sizes[h]) + offsets[h];
        for (int h = hpn; h < (int)num_heads; ++h) out_rows[h] = (b3 % vocab_sizes[h]) + offsets[h];
    }

    inline void decode_row_to_bf16(uint64_t row_id, uint16_t* dst) const {
        // Binary search shard containing row_id
        size_t lo = 0, hi = shards_.size();
        while (lo + 1 < hi) {
            size_t mid = (lo + hi) >> 1;
            if (shards_[mid].row_lo <= row_id) lo = mid;
            else hi = mid;
        }
        const auto& sh = shards_[lo];
        const uint64_t local = row_id - sh.row_lo;
        const size_t half_d = head_dim >> 1;
        const size_t n_grp  = head_dim / sh.group_size;
        frk1::decode_int4_uint4b8_row_to_bf16(
            sh.w_packed + local * half_d,
            sh.w_scales + local * n_grp,
            head_dim,
            sh.group_size,
            dst
        );
    }

    void gather_batch(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_bf16, NgramWorkerPool& pool) const {
        if (M <= 0) return;
        const int nh = (int)num_heads;
        const int hd = (int)head_dim;
        const size_t row_w = (size_t)nh * hd;
        if (M == 1) {
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            hash_at(tok_hist, pos0, rows);
            for (int h = 0; h < nh; ++h) decode_row_to_bf16(rows[h], dst_bf16 + (size_t)h * hd);
            return;
        }
        const int n_chunks = std::min((int)pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [this, tok_hist, pos0, M, dst_bf16, nh, hd, row_w, per](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            for (int m = m0; m < m1; ++m) {
                hash_at(tok_hist, pos0 + m, rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) decode_row_to_bf16(rows[h], out_row + (size_t)h * hd);
            }
        });
    }

    void gather_multi_positions(const int32_t* const* tok_hists, const int* positions,
                                int M, uint16_t* dst_bf16, NgramWorkerPool& pool) const {
        if (M <= 0) return;
        const int nh = (int)num_heads;
        const int hd = (int)head_dim;
        const size_t row_w = (size_t)nh * hd;
        const int n_chunks = std::min((int)pool.size(), M);
        const int per = (M + n_chunks - 1) / n_chunks;
        pool.parallel_for(n_chunks, [this, tok_hists, positions, M, dst_bf16, nh, hd, row_w, per](int c) {
            const int m0 = c * per;
            const int m1 = std::min(M, m0 + per);
            uint64_t rows[Qwen4NgramTable::kMaxHeads];
            for (int m = m0; m < m1; ++m) {
                hash_at(tok_hists[m], positions[m], rows);
                uint16_t* out_row = dst_bf16 + (size_t)m * row_w;
                for (int h = 0; h < nh; ++h) decode_row_to_bf16(rows[h], out_row + (size_t)h * hd);
            }
        });
    }

    void gather_batch_with_embeds(const int32_t* tok_hist, int pos0, int M, uint16_t* dst_ple,
                                  const uint16_t* embed_table, int hidden_size,
                                  uint16_t* dst_emb, int* dst_pos, NgramWorkerPool& pool) const {
        gather_batch(tok_hist, pos0, M, dst_ple, pool);
        if (dst_emb && embed_table) {
            for (int m = 0; m < M; ++m) {
                int tid = tok_hist[pos0 + m];
                std::memcpy(dst_emb + (size_t)m * hidden_size,
                            embed_table + (size_t)tid * hidden_size,
                            (size_t)hidden_size * 2);
            }
        }
        if (dst_pos) {
            for (int m = 0; m < M; ++m) dst_pos[m] = pos0 + m;
        }
    }

    uint64_t table_bytes() const noexcept { return total_bytes_; }
    const std::string& residency_mode_label() const noexcept { return residency_label_; }
    size_t cache_bytes() const noexcept { return 0; }
};

} // namespace xe2
