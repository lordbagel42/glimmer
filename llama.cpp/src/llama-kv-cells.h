#pragma once

#include "llama-cparams.h"
#include "llama.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <utility>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    llama_pos p_min = -1;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    void reset() {
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i] =  0;
            seq[i].reset();
        }

        has_shift = false;

        used.clear();
        seq_pos_unsorted.reset();
        aliases.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_alias[s] = {};
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_bits[s].clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq_get_all(idx);

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq_get_all(idx);

            assert(shift[idx] == 0);
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_unalias_cell(idx);
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_unalias_cell(idx);
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used.erase(i);
    }

    // remove seq_id from its cells at positions in [p0, p1)
    // return the lowest index of a cell that becomes empty, or size() if none does
    uint32_t seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        uint32_t res = size();

        if (p1 <= p0) {
            return res;
        }

        // remove the cells of the source, the source keeps them
        if (auto & al = seq_alias[seq_id]; al.src >= 0) {
            if (p0 <= al.beg && p1 >= al.end) {
                seq_alias_drop(seq_id);
            } else if (p0 <= al.beg) {
                al.beg = std::max(al.beg, p1);
            } else if (p1 >= al.end) {
                al.end = std::min(al.end, p0);
            } else {
                seq_materialize(seq_id);
            }
        }

        // the aliases of this sequence keep the cells
        seq_materialize_aliases_of(seq_id, p0, p1);

        auto & sp   = seq_pos[seq_id];
        auto & bits = seq_bits[seq_id];

        const auto beg = seq_pos_lower_bound(seq_id, p0);
        const auto end = seq_pos_lower_bound(seq_id, p1);

        for (auto it = beg; it != end; ++it) {
            const uint32_t i = it->second;

            seq[i].reset(seq_id);
            bits[i / 64] &= ~(1ull << (i % 64));

            if (seq[i].none()) {
                pos[i] = -1;
                ext[i].reset();
                shift[i] = 0;

                used.erase(i);

                res = std::min(res, i);
            }
        }

        // erase the range at once, the speculative tree removes whole branch sequences every round
        sp.erase(beg, end);

        return res;
    }

    // add seq_id_dst to the cells of seq_id_src at positions in [p0, p1)
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
        assert(seq_id_src >= 0 && seq_id_src < LLAMA_MAX_SEQ);
        assert(seq_id_dst >= 0 && seq_id_dst < LLAMA_MAX_SEQ);
        assert(seq_id_src != seq_id_dst);

        // an alias has a single source, and the source is not an alias
        if (const auto & al = seq_alias[seq_id_src]; al.src >= 0 && p0 < al.end && p1 > al.beg) {
            seq_materialize(seq_id_src);
        }

        const auto beg = seq_pos_lower_bound(seq_id_src, p0);
        const auto end = p1 > p0 ? seq_pos_lower_bound(seq_id_src, p1) : beg;

        if (beg == end) {
            return;
        }

        if (seq_alias[seq_id_src].src < 0 && seq_alias[seq_id_dst].src < 0 && seq_pos[seq_id_dst].empty()) {
            // the speculative tree copies the whole prompt to each branch every round, so refer to the source
            seq_materialize_aliases_of(seq_id_dst, 0, std::numeric_limits<llama_pos>::max());

            seq_alias[seq_id_dst] = { seq_id_src, beg->first, std::prev(end)->first + 1 };
            aliases.push_back(seq_id_dst);

            return;
        }

        // seq_add() can sort or convert the cells of the source
        const std::vector<std::pair<llama_pos, uint32_t>> src(beg, end);

        for (const auto & [_, i] : src) {
            if (!seq_has(i, seq_id_dst)) {
                seq_add(i, seq_id_dst);
            }
        }
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());

        seq_materialize_all();

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i, false);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq_get_all(i).count();
    }

    // the full set of sequences this cell is visible to
    seq_set_t seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        seq_set_t res = seq[i];

        for (const llama_seq_id s : aliases) {
            if (seq_alias_has(s, i)) {
                res.set(s);
            }
        }

        return res;
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id) || (seq_alias[seq_id].src >= 0 && seq_alias_has(seq_id, i));
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const std::vector<std::pair<llama_pos, uint32_t>> & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        seq_materialize(seq_id);

        return seq_pos_sorted(seq_id);
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos_get(seq_id);

        auto it = std::upper_bound(sp.begin(), sp.end(), std::make_pair(p, std::numeric_limits<uint32_t>::max()));
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq_has(i, seq_id));

        seq_materialize_aliases_of(seq_id, pos[i], pos[i] + 1);

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i, true);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that get_seq_cells() lists for the slice
    uint32_t get_seq_cells_count(const llama_kv_rows_slice & slice) const {
        if (slice.seq_ids.size() == 1) {
            const llama_seq_id seq_id = slice.seq_ids.front();

            seq_materialize(seq_id);

            return std::distance(seq_pos_lower_bound(seq_id, slice.p_min), seq_pos[seq_id].cend());
        }

        if (llama_seq_id src; get_alias_src(slice, src)) {
            return std::distance(seq_pos_lower_bound(src, slice.p_min), seq_pos[src].cend()) +
                   get_alias_cells(slice, src).size();
        }

        seq_materialize_slice(slice);

        // the branches of a speculative tree share the cells of the prompt, count each cell once
        uint32_t res = 0;

        const uint32_t n_words = (used_max_p1() + 63) / 64;

        for (uint32_t w = 0; w < n_words; ++w) {
            for (uint64_t b = get_seq_word(slice, w); b != 0; b &= b - 1) {
                res += pos[64 * w + ctz64(b)] >= slice.p_min;
            }
        }

        return res;
    }

    // list cells in position order for a single sequence, in cell order for a union of sequences
    // the cells of a sequence and its aliases: the cells of the sequence in position order, then the other cells of the aliases
    // one list of max `n_per_seq` for each slice, padded with -1
    // the cells of slice s at a position below slices[s].p_min are skipped
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        assert(slices.size() >= 1);

        const int64_t n_slices = (int64_t) slices.size();

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            const llama_pos pm = slices[s].p_min;

            int32_t * dst = data + s*n_per_seq;
            int32_t * end = dst + n_per_seq;

            // reusing a freed cell must not change the order of the attention sum
            if (slices[s].seq_ids.size() == 1) {
                const llama_seq_id seq_id = slices[s].seq_ids.front();
                const auto &       sp     = seq_pos_get(seq_id);

                std::fill(dst, end, -1);
                if (sp.empty()) {
                    continue;
                }

                const llama_pos base  = sp.front().first;
                bool            dense = base >= pm && int64_t(sp.back().first) - base + 1 == int64_t(sp.size());
                if (dense) {
                    GGML_ASSERT(sp.size() <= (size_t) n_per_seq);
                    const auto & bits = seq_bits[seq_id];
                    for (uint32_t w = 0; w < n_words; ++w) {
                        for (uint64_t b = bits[w]; b != 0; b &= b - 1) {
                            const int32_t i = 64*w + ctz64(b);
                            const int32_t j = pos[i] - base;
                            dense &= dst[j] < 0;
                            dst[j] = i;
                        }
                    }
                }

                // gaps and repeated positions can cancel out in the range check above
                if (!dense) {
                    for (auto it = seq_pos_lower_bound(seq_id, pm); it != sp.end(); ++it) {
                        GGML_ASSERT(dst < end);
                        *dst++ = it->second;
                    }
                }
                continue;
            }

            if (llama_seq_id src; get_alias_src(slices[s], src)) {
                const auto own = get_alias_cells(slices[s], src);

                auto it = seq_pos_lower_bound(src, pm);
                GGML_ASSERT(std::distance(it, seq_pos[src].cend()) + (int64_t) own.size() <= n_per_seq);

                for (; it != seq_pos[src].cend(); ++it) {
                    *dst++ = it->second;
                }
                for (const auto & [_, i] : own) {
                    *dst++ = i;
                }

                std::fill(dst, end, -1);
                continue;
            }

            seq_materialize_slice(slices[s]);

            for (uint32_t w = 0; w < n_words; ++w) {
                for (uint64_t b = get_seq_word(slices[s], w); b != 0; b &= b - 1) {
                    const int32_t i = 64*w + ctz64(b);
                    if (pos[i] >= pm) {
                        GGML_ASSERT(dst < end);
                        *dst++ = i;
                    }
                }
            }

            std::fill(dst, end, -1);
        }
    }

    // call f(pos, cell) for all cells of the sequence, without converting an alias
    template <typename F> void seq_for_each(llama_seq_id seq_id, F && f) const {
        if (const auto & al = seq_alias[seq_id]; al.src >= 0) {
            const auto end = seq_pos_lower_bound(al.src, al.end);
            for (auto it = seq_pos_lower_bound(al.src, al.beg); it != end; ++it) {
                f(it->first, it->second);
            }
        }

        for (const auto & [p, i] : seq_pos_sorted(seq_id)) {
            f(p, i);
        }
    }

    // number of cells at the start of the list of get_seq_cells() that all sequences of the slice have, at positions below p
    uint32_t get_seq_cells_shared(const llama_kv_rows_slice & slice, llama_pos p) const {
        llama_seq_id src = slice.seq_ids.front();

        if (slice.seq_ids.size() == 1) {
            seq_materialize(src);
        } else if (!get_alias_src(slice, src)) {
            return 0;
        }

        const auto beg = seq_pos_lower_bound(src, slice.p_min);

        for (const llama_seq_id s : slice.seq_ids) {
            if (s != src) {
                if (beg != seq_pos[src].cend() && seq_alias[s].beg > beg->first) {
                    return 0;
                }
                p = std::min(p, seq_alias[s].end);
            }
        }

        return std::max<int64_t>(0, std::distance(beg, seq_pos_lower_bound(src, p)));
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos_sorted(seq_id);

        llama_pos res = sp.empty() ? -1 : sp.front().first;

        if (const auto & al = seq_alias[seq_id]; al.src >= 0) {
            const auto it = seq_pos_lower_bound(al.src, al.beg);

            if (it != seq_pos[al.src].cend() && it->first < al.end) {
                res = res < 0 ? it->first : std::min(res, it->first);
            }
        }

        return res;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos_sorted(seq_id);

        llama_pos res = sp.empty() ? -1 : sp.back().first;

        if (const auto & al = seq_alias[seq_id]; al.src >= 0) {
            const auto & src = seq_pos_sorted(al.src);

            // find_slot() asks for this often, and the source mostly has no cells after the range
            const auto it =
                !src.empty() && src.back().first < al.end ? src.cend() : seq_pos_lower_bound(al.src, al.end);

            if (it != src.cbegin() && std::prev(it)->first >= al.beg) {
                res = std::max(res, std::prev(it)->first);
            }
        }

        return res;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_materialize_all();
        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used.erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        const llama_pos p_old = pos[i];

        seq_materialize_all();
        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;
    }

private:
    bool has_shift = false;

    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    std::set<uint32_t> used;

    std::vector<llama_pos> pos;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_pos> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell, except the aliases (see seq_alias)
    mutable std::vector<seq_set_t> seq;

    // the sorted array seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].front() and seq_pos[s].back() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    // tokens are mostly added at the end, and an array makes copying a whole sequence cheap
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    // read it through seq_pos_get(), which sorts the cells that seq_add() appended out of order
    //
    mutable std::vector<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];
    mutable std::bitset<LLAMA_MAX_SEQ>                  seq_pos_unsorted;

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    mutable std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    // a sequence can be an alias: it also has the cells of sequence src at positions in [beg, end)
    // these cells are not in seq, seq_pos and seq_bits of the alias, so copying a sequence does not visit its cells
    // the source is never an alias. an operation that would change the cells of the range for only one of the two
    // sequences converts the alias to ordinary cells first
    struct alias {
        llama_seq_id src = -1;

        llama_pos beg = 0;
        llama_pos end = 0;
    };

    mutable alias                     seq_alias[LLAMA_MAX_SEQ];
    mutable std::vector<llama_seq_id> aliases;  // the sequences with seq_alias[s].src >= 0

    // check if alias s has cell i through its source
    bool seq_alias_has(llama_seq_id s, uint32_t i) const {
        const auto & al = seq_alias[s];

        return pos[i] >= al.beg && pos[i] < al.end && seq[i].test(al.src);
    }

    void seq_alias_drop(llama_seq_id s) const {
        seq_alias[s] = {};
        aliases.erase(std::find(aliases.begin(), aliases.end(), s));
    }

    // convert an alias to ordinary cells
    void seq_materialize(llama_seq_id s) const {
        const alias al = seq_alias[s];
        if (al.src < 0) {
            return;
        }

        const auto beg = seq_pos_lower_bound(al.src, al.beg);
        const auto end = seq_pos_lower_bound(al.src, al.end);

        seq_alias_drop(s);

        auto & bits = seq_bits[s];
        bits.resize((pos.size() + 63) / 64, 0);

        for (auto it = beg; it != end; ++it) {
            const uint32_t i = it->second;

            seq[i].set(s);
            bits[i / 64] |= 1ull << (i % 64);
        }

        seq_pos_sorted(s);

        auto &     sp = seq_pos[s];
        const auto n  = sp.size();

        sp.insert(sp.end(), beg, end);
        std::inplace_merge(sp.begin(), sp.begin() + n, sp.end());
    }

    void seq_materialize_all() const {
        while (!aliases.empty()) {
            seq_materialize(aliases.back());
        }
    }

    // convert the aliases of sequence src that have positions in [p0, p1)
    void seq_materialize_aliases_of(llama_seq_id src, llama_pos p0, llama_pos p1) const {
        for (size_t k = aliases.size(); k-- > 0;) {
            const llama_seq_id s  = aliases[k];
            const auto &       al = seq_alias[s];

            if (al.src == src && al.beg < p1 && al.end > p0) {
                seq_materialize(s);
            }
        }
    }

    // seq[i] lists all sequences of the cell - remove the ones that have it through their source
    void seq_unalias_cell(uint32_t i) {
        const seq_set_t all = seq[i];

        for (size_t k = aliases.size(); k-- > 0;) {
            const llama_seq_id s = aliases[k];

            if (!all.test(seq_alias[s].src) || pos[i] < seq_alias[s].beg || pos[i] >= seq_alias[s].end) {
                continue;
            }

            if (all.test(s)) {
                seq[i].reset(s);
            } else {
                seq_materialize(s);
            }
        }
    }

    // check if the slice is a sequence together with its aliases, f.ex. a slot and the branches of its speculative tree
    bool get_alias_src(const llama_kv_rows_slice & slice, llama_seq_id & src) const {
        src = -1;

        for (const llama_seq_id s : slice.seq_ids) {
            const llama_seq_id cur = seq_alias[s].src >= 0 ? seq_alias[s].src : s;
            if (src >= 0 && src != cur) {
                return false;
            }
            src = cur;
        }

        return std::find(slice.seq_ids.begin(), slice.seq_ids.end(), src) != slice.seq_ids.end();
    }

    // word operations over a slice see the cells of an alias only if its source is in the slice too
    void seq_materialize_slice(const llama_kv_rows_slice & slice) const {
        for (const llama_seq_id s : slice.seq_ids) {
            if (std::find(slice.seq_ids.begin(), slice.seq_ids.end(), seq_alias[s].src) == slice.seq_ids.end()) {
                seq_materialize(s);
            }
        }
    }

    // the cells of the slice that sequence src does not have, in position order
    std::vector<std::pair<llama_pos, uint32_t>> get_alias_cells(const llama_kv_rows_slice & slice,
                                                                llama_seq_id                src) const {
        std::vector<std::pair<llama_pos, uint32_t>> res;

        for (const llama_seq_id s : slice.seq_ids) {
            if (s == src) {
                continue;
            }
            for (auto it = seq_pos_lower_bound(s, slice.p_min); it != seq_pos[s].cend(); ++it) {
                if (!seq[it->second].test(src)) {
                    res.push_back(*it);
                }
            }
        }

        std::sort(res.begin(), res.end());
        res.erase(std::unique(res.begin(), res.end()), res.end());

        return res;
    }

    // the cells of sequence s ordered by position, without the cells that it has through its source
    const std::vector<std::pair<llama_pos, uint32_t>> & seq_pos_sorted(llama_seq_id s) const {
        if (seq_pos_unsorted.test(s)) {
            std::sort(seq_pos[s].begin(), seq_pos[s].end());
            seq_pos_unsorted.reset(s);
        }

        return seq_pos[s];
    }

    // first cell of sequence s at a position >= p
    std::vector<std::pair<llama_pos, uint32_t>>::const_iterator seq_pos_lower_bound(llama_seq_id s, llama_pos p) const {
        const auto & sp = seq_pos_sorted(s);

        return std::lower_bound(sp.begin(), sp.end(), std::make_pair(p, uint32_t(0)));
    }

    // word w of the union of seq_bits over the sequences of the slice
    uint64_t get_seq_word(const llama_kv_rows_slice & slice, uint32_t w) const {
        uint64_t res = 0;

        for (const llama_seq_id seq_id : slice.seq_ids) {
            const auto & bits = seq_bits[seq_id];
            if (w < bits.size()) {
                res |= bits[w];
            }
        }

        return res;
    }

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        const auto & sp = seq_pos_sorted(s);

        const auto it = std::lower_bound(sp.begin(), sp.end(), std::make_pair(pos[i], i));
        assert(it != sp.end() && it->first == pos[i] && it->second == i);
        seq_pos[s].erase(it);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    // defer_sort: append the cell even if that breaks the order, for many additions in a row (f.ex. a restored state)
    void seq_pos_inc(llama_seq_id s, uint32_t i, bool defer_sort) {
        auto & sp = seq_pos[s];

        const auto pc = std::make_pair(pos[i], i);
        if (sp.empty() || sp.back() < pc) {
            sp.push_back(pc);
        } else if (defer_sort) {
            sp.push_back(pc);
            seq_pos_unsorted.set(s);
        } else {
            seq_pos_sorted(s);  // sort the deferred cells first
            sp.insert(std::lower_bound(sp.begin(), sp.end(), pc), pc);
        }

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i, false);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
