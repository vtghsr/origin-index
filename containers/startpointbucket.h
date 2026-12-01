#pragma once
#include "../origin_types.h"
#include "relation.h"
#include "bitvector_adapters.h"

struct CompressSpRangeEntry
{
    uint32_t offs_pos;
    uint32_t len;

    CompressSpRangeEntry() = default;
    CompressSpRangeEntry(uint32_t p, uint32_t l) : offs_pos(p), len(l) {}
};

struct CacheOffMeta
{
    uint32_t off_idx;
    uint32_t start;
};

class StartpointBucket_MidTailCache
{
public:
    uint32_t num_dense_blocks;
    uint32_t num_sparse_blocks;
    uint32_t bucket_width;
    uint32_t bucket_idx;

    RelationId flat_buc_cache;

    vector<unique_ptr<BitvectorInterface>> bitvector_vec;
    vector<uint32_t> buc_rank_offsets;
    vector<CacheOffMeta> cache_off_metas;

    StartpointBucket_MidTailCache(Relation &R, uint32_t left, uint32_t right, uint32_t rec_num, uint32_t bucket_width, uint32_t bucket_idx, uint8_t block_num);
    ~StartpointBucket_MidTailCache() = default;

    size_t getTotalMemoryUsage() const;

    void for_each_id_end_gt(Timestamp val, size_t &result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int offset = val - (bucket_idx + 1) * bucket_width;
        int block_id = offset / bucket_width;
        int pos = offset % bucket_width;
        const auto& bitvec = bitvector_vec[block_id];
        int r = bitvec->rank1(pos + 1);
        auto& meta = cache_off_metas[block_id];
        auto begin_pos = meta.start + buc_rank_offsets[meta.off_idx + r];
        iterIBegin = flat_buc_cache.begin() + begin_pos;
        iterIEnd = flat_buc_cache.end();
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }
    void for_each_id_end_gt_collect(Timestamp val, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int offset = val - (bucket_idx + 1) * bucket_width;
        int block_id = offset / bucket_width;
        int pos = offset % bucket_width;
        const auto& bitvec = bitvector_vec[block_id];
        int r = bitvec->rank1(pos + 1);
        auto& meta = cache_off_metas[block_id];
        auto begin_pos = meta.start + buc_rank_offsets[meta.off_idx + r];
        iterIBegin = flat_buc_cache.begin() + begin_pos;
        iterIEnd = flat_buc_cache.end();
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
    }

    void for_each_id_end_gt_Idview(Timestamp val, vector<IdRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int offset = val - (bucket_idx + 1) * bucket_width;
        int block_id = offset / bucket_width;
        int pos = offset % bucket_width;

        const auto& bitvec = bitvector_vec[block_id];
        int r = bitvec->rank1(pos + 1);
        auto& meta = cache_off_metas[block_id];
        auto begin_pos = meta.start + buc_rank_offsets[meta.off_idx + r];
        iterIBegin = flat_buc_cache.begin() + begin_pos;
        iterIEnd = flat_buc_cache.end();
        views.emplace_back(&(*iterIBegin), iterIEnd - iterIBegin);
    }
    void for_each_id_end_gt_view(Timestamp val, vector<ResultRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int offset = val - (bucket_idx + 1) * bucket_width;
        int block_id = offset / bucket_width;
        int pos = offset % bucket_width;

        const auto& bitvec = bitvector_vec[block_id];
        int r = bitvec->rank1(pos + 1);
        auto& meta = cache_off_metas[block_id];
        auto begin_pos = meta.start + buc_rank_offsets[meta.off_idx + r];
        iterIBegin = flat_buc_cache.begin() + begin_pos;
        iterIEnd = flat_buc_cache.end();
        views.emplace_back(&(*iterIBegin), iterIEnd - iterIBegin);
    }
};

class StartpointBucket_FirstBlock_Simple
{
public:

    unique_ptr<BitvectorInterface> bitvec;
    bool choose_dense;

    Timestamp base_val;
    uint32_t bucket_width;

    RelationId flatten_valid_sp_ids;
    vector<uint32_t> flatten_valid_sp_timestamps;
    vector<uint32_t> flatten_valid_sp_rec_offs;

    StartpointBucket_FirstBlock_Simple(Relation &R, uint32_t left, uint32_t right, uint32_t rec_num, uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions);
    ~StartpointBucket_FirstBlock_Simple() = default;
    size_t getTotalMemoryUsage() const;

    void for_each_id_st_le_end_gt(Timestamp val, size_t& result)
    {
        vector<uint32_t>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;

        int r = bitvec->rank1(val - base_val + 1);

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;

            auto rel_val = val - base_val;
            iter = upper_bound(iterBegin, iterEnd, rel_val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;

            while (iter != iterEnd)
            {
                result ^= (*iterI);
                iter++;
                iterI++;
            }
        }
    }
    void for_each_id_st_le_end_gt_collect(Timestamp val, vector<RecordId>& out_ids)
    {
        vector<uint32_t>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;
        int r = bitvec->rank1(val - base_val + 1);

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
            auto rel_val = val - base_val;
            iter = upper_bound(iterBegin, iterEnd, rel_val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;

            while (iter != iterEnd)
            {
                out_ids.push_back(*iterI);
                iter++;
                iterI++;
            }
        }

    }
    void for_each_id_st_le_end_gt_Idview(Timestamp val, vector<IdRangeView>& views)
    {
        vector<uint32_t>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;
        int r = bitvec->rank1(val - base_val + 1);

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
            auto rel_val = val - base_val;
            iter = upper_bound(iterBegin, iterEnd, rel_val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;
            auto len = static_cast<uint32_t>(iterEnd - iter);
            if (len > 0) views.emplace_back(&(*iterI), len);
        }
    }
    void for_each_id_st_le_end_gt_view(
        Timestamp val,
        vector<ResultRangeView>& views,
        size_t *rank_calls = nullptr,
        size_t *boundary_groups = nullptr)
    {
        vector<uint32_t>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;
        int r = bitvec->rank1(val - base_val + 1);

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
            auto rel_val = val - base_val;
            iter = upper_bound(iterBegin, iterEnd, rel_val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;
            auto len = static_cast<uint32_t>(iterEnd - iter);
            if (len > 0) views.emplace_back(&(*iterI), len);
        }
    }

};

class StartpointBucket_Simple
{
public:

    unique_ptr<BitvectorInterface> bitvec;
    bool choose_dense;
    Timestamp base_val;
    uint32_t bucket_width;

    RelationId flatten_valid_sp_ids;
    vector<uint16_t> flatten_valid_sp_timestamps;
    vector<Timestamp> flatten_valid_sp_timestamps_legacy;
    bool use_compact_ep16;
    vector<uint32_t> flatten_valid_sp_rec_offs;

    StartpointBucket_Simple(Relation &R, uint32_t left, uint32_t right, uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions);
    ~StartpointBucket_Simple()  = default;
    size_t getTotalMemoryUsage() const;

    void for_each_id_st_le_end_gt(Timestamp val, size_t& result)
    {
        int r = bitvec->rank1(val - base_val + 1);

        if (use_compact_ep16)
        {
            vector<uint16_t>::iterator iter, iterBegin, iterEnd;
            RelationIdIterator iterI;

            for (auto i = 0; i < r; ++i)
            {
                uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
                uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

                iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
                iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;

                auto rel_val = static_cast<uint16_t>(val - base_val);
                iter = upper_bound(iterBegin, iterEnd, rel_val);

                iterI = this->flatten_valid_sp_ids.begin() + start_idx;
                iterI += iter - iterBegin;

                while (iter != iterEnd)
                {
                    result ^= (*iterI);
                    iter++;
                    iterI++;
                }
            }
            return;
        }

        vector<Timestamp>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps_legacy.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps_legacy.begin() + end_idx;
            iter = upper_bound(iterBegin, iterEnd, val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;

            while (iter != iterEnd)
            {
                result ^= (*iterI);
                iter++;
                iterI++;
            }
        }
    }
    void for_each_id_st_le_end_gt_collect(Timestamp val, vector<RecordId>& out_ids)
    {
        int r = bitvec->rank1(val - base_val + 1);

        if (use_compact_ep16)
        {
            vector<uint16_t>::iterator iter, iterBegin, iterEnd;
            RelationIdIterator iterI;

            for (auto i = 0; i < r; ++i)
            {
                uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
                uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

                iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
                iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
                auto rel_val = static_cast<uint16_t>(val - base_val);
                iter = upper_bound(iterBegin, iterEnd, rel_val);

                iterI = this->flatten_valid_sp_ids.begin() + start_idx;
                iterI += iter - iterBegin;

                while (iter != iterEnd)
                {
                    out_ids.push_back(*iterI);
                    iter++;
                    iterI++;
                }
            }
            return;
        }

        vector<Timestamp>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps_legacy.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps_legacy.begin() + end_idx;
            iter = upper_bound(iterBegin, iterEnd, val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;

            while (iter != iterEnd)
            {
                out_ids.push_back(*iterI);
                iter++;
                iterI++;
            }
        }
    }
    void for_each_id_st_le_end_gt_Idview(Timestamp val, vector<IdRangeView>& views)
    {
        int r = bitvec->rank1(val - base_val + 1);

        if (use_compact_ep16)
        {
            vector<uint16_t>::iterator iter, iterBegin, iterEnd;
            RelationIdIterator iterI;

            for (auto i = 0; i < r; ++i)
            {
                uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
                uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

                iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
                iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
                auto rel_val = static_cast<uint16_t>(val - base_val);
                iter = upper_bound(iterBegin, iterEnd, rel_val);

                iterI = this->flatten_valid_sp_ids.begin() + start_idx;
                iterI += iter - iterBegin;
                auto len = static_cast<uint32_t>(iterEnd - iter);
                if (len > 0) views.emplace_back(&(*iterI), len);
            }
            return;
        }

        vector<Timestamp>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps_legacy.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps_legacy.begin() + end_idx;
            iter = upper_bound(iterBegin, iterEnd, val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;
            auto len = static_cast<uint32_t>(iterEnd - iter);
            if (len > 0) views.emplace_back(&(*iterI), len);
        }
    }
    void for_each_id_st_le_end_gt_view(
        Timestamp val,
        vector<ResultRangeView>& views,
        size_t *rank_calls = nullptr,
        size_t *boundary_groups = nullptr)
    {
        int r = bitvec->rank1(val - base_val + 1);

        if (use_compact_ep16)
        {
            vector<uint16_t>::iterator iter, iterBegin, iterEnd;
            RelationIdIterator iterI;

            for (auto i = 0; i < r; ++i)
            {
                uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
                uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

                iterBegin = this->flatten_valid_sp_timestamps.begin() + start_idx;
                iterEnd = this->flatten_valid_sp_timestamps.begin() + end_idx;
                auto rel_val = static_cast<uint16_t>(val - base_val);
                iter = upper_bound(iterBegin, iterEnd, rel_val);

                iterI = this->flatten_valid_sp_ids.begin() + start_idx;
                iterI += iter - iterBegin;
                auto len = static_cast<uint32_t>(iterEnd - iter);
                if (len > 0) views.emplace_back(&(*iterI), len);
            }
            return;
        }

        vector<Timestamp>::iterator iter, iterBegin, iterEnd;
        RelationIdIterator iterI;

        for (auto i = 0; i < r; ++i)
        {
            uint32_t start_idx = this->flatten_valid_sp_rec_offs[i];
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[i + 1];

            iterBegin = this->flatten_valid_sp_timestamps_legacy.begin() + start_idx;
            iterEnd = this->flatten_valid_sp_timestamps_legacy.begin() + end_idx;
            iter = upper_bound(iterBegin, iterEnd, val);

            iterI = this->flatten_valid_sp_ids.begin() + start_idx;
            iterI += iter - iterBegin;
            auto len = static_cast<uint32_t>(iterEnd - iter);
            if (len > 0) views.emplace_back(&(*iterI), len);
        }
    }

};

class StartpointBucket_FirstBlock_SimpleSkip
{
public:

    unique_ptr<BitvectorInterface> bitvec;
    bool choose_dense_st;

    Timestamp base_val;
    uint32_t bucket_width;

    RelationId flatten_valid_sp_ids;
    vector<CompressSpRangeEntry> compress_first_ep_offsets_flat;
    vector<uint32_t> compress_first_ep_row_offs;
    vector<uint32_t> row_sp_limits;
    vector<uint32_t> flatten_valid_sp_rec_offs;

    unique_ptr<BitvectorInterface> first_block_bitvec;
    bool choose_dense_ep;

    StartpointBucket_FirstBlock_SimpleSkip(Relation &R, uint32_t left, uint32_t right, uint32_t rec_num, uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions, size_t expected_entries = numeric_limits<size_t>::max());
    ~StartpointBucket_FirstBlock_SimpleSkip() = default;
    size_t getTotalMemoryUsage() const;

    void for_each_id_st_le_end_gt(Timestamp val, size_t& result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
            {
                result ^= (*iterI);
            }
            return;
        }

        if (ep_le_cnt >= compress_first_ep_row_offs.size() - 1)
        {
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
            {
                result ^= (*iterI);
            }
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        iterIBegin = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_pred_sp];
        iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }

    void for_each_id_st_le_end_gt_collect(Timestamp val, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
            return;
        }

        if (ep_le_cnt >= compress_first_ep_row_offs.size() - 1)
        {
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;

            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.emplace_back(*iterI);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        iterIBegin = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_pred_sp];
        iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.emplace_back(*iterI);
    }

    void for_each_id_st_le_end_gt_Idview(Timestamp val, vector<IdRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;

        int r_sp = bitvec->rank1(val - base_val + 1);

        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        if (ep_le_cnt >= compress_first_ep_row_offs.size() - 1)
        {
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;

            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            views.emplace_back(&(*iterIBegin), len);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        auto len = static_cast<uint32_t>(flatten_valid_sp_rec_offs[r_sp] - flatten_valid_sp_rec_offs[r_pred_sp]);
        if (len > 0) views.emplace_back(&(*(flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[r_pred_sp])), len);
    }
    void for_each_id_st_le_end_gt_view(
        Timestamp val,
        vector<ResultRangeView> &views
        )
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;

        int r_sp = bitvec->rank1(val - base_val + 1);

        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        if (ep_le_cnt >= compress_first_ep_row_offs.size() - 1)
        {
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;

            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            views.emplace_back(&(*iterIBegin), len);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        auto len = static_cast<uint32_t>(flatten_valid_sp_rec_offs[r_sp] - flatten_valid_sp_rec_offs[r_pred_sp]);
        if (len > 0) views.emplace_back(&(*(flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[r_pred_sp])), len);
    }

};

class StartpointBucket_FirstBlockTail
{
public:

    unique_ptr<BitvectorInterface> bitvec;
    bool choose_dense;
    Timestamp base_val;
    uint32_t bucket_width;

    RelationId flatten_tail_sp_ids;
    vector<uint32_t> tail_sp_rec_offs;

    StartpointBucket_FirstBlockTail(Relation &R, uint32_t left, uint32_t right, uint32_t rec_num, uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions);
    ~StartpointBucket_FirstBlockTail() = default;

    size_t getTotalMemoryUsage() const;

    void for_each_id_st_le(Timestamp val, size_t &result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = bitvec->rank1(val - base_val + 1);
        iterIBegin = flatten_tail_sp_ids.begin();
        iterIEnd = flatten_tail_sp_ids.begin() + tail_sp_rec_offs[r];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }

    void for_each_id_st_le_collect(Timestamp val, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = bitvec->rank1(val - base_val + 1);
        iterIBegin = flatten_tail_sp_ids.begin();
        iterIEnd = flatten_tail_sp_ids.begin() + tail_sp_rec_offs[r];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
    }

    void for_each_id_st_le_Idview(Timestamp val, vector<IdRangeView> &views)
    {
        int r = bitvec->rank1(val - base_val + 1);
        uint32_t len = tail_sp_rec_offs[r];
        if (len > 0) views.emplace_back(&(*flatten_tail_sp_ids.begin()), len);
    }
    void for_each_id_st_le_view(
        Timestamp val,
        vector<ResultRangeView> &views
        )
    {
        int r = bitvec->rank1(val - base_val + 1);
        uint32_t len = tail_sp_rec_offs[r];
        if (len > 0) views.emplace_back(&(*flatten_tail_sp_ids.begin()), len);
    }
};

class StartpointBucket_SimpleSkip
{
public:

    unique_ptr<BitvectorInterface> bitvec;
    bool choose_dense_st;
    Timestamp base_val;
    uint32_t bucket_width;

    RelationId flatten_valid_sp_ids;
    vector<CompressSpRangeEntry> compress_first_ep_offsets_flat;
    vector<uint32_t> compress_first_ep_row_offs;
    vector<uint32_t> row_sp_limits;
    vector<uint32_t> flatten_valid_sp_rec_offs;

    unique_ptr<BitvectorInterface> first_block_bitvec;
    bool choose_dense_ep;
    vector<uint32_t> ep_aft_first_block_rec_nums;

    StartpointBucket_SimpleSkip(Relation &R, uint32_t left, uint32_t right, uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions, size_t expected_entries = numeric_limits<size_t>::max());
    ~StartpointBucket_SimpleSkip() = default;
    size_t getTotalMemoryUsage() const;
    void for_each_id_st_le_end_gt(Timestamp val, size_t &result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        if (compress_first_ep_row_offs.size() <= 1)
        {
            auto r_sp = bitvec->rank1(val - base_val + 1);

            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
            {
                result ^= (*iterI);
            }
            return;
        }

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = this->first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
            {
                result ^= (*iterI);
            }
            return;
        }

        if (ep_le_cnt >= static_cast<int>(compress_first_ep_row_offs.size()) - 1)
        {
            for (int i = 0; i < r_sp; ++i)
            {
                if (ep_aft_first_block_rec_nums[i] == 0) continue;
                iterIEnd = this->flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[i + 1];
                iterIBegin = iterIEnd - ep_aft_first_block_rec_nums[i];
                for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
                {
                    result ^= (*iterI);
                }
            }
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
            {
                result ^= (*iterI);
            }
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        iterIBegin = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_pred_sp];
        iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }

    void for_each_id_st_le_end_gt_collect(Timestamp val, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        if (compress_first_ep_row_offs.size() <= 1)
        {
            int r_sp = bitvec->rank1(val - base_val + 1);

            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
            return;
        }

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            iterIBegin = this->flatten_valid_sp_ids.begin();
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
            return;
        }

        if (ep_le_cnt >= static_cast<int>(compress_first_ep_row_offs.size()) - 1)
        {
            for (int i = 0; i < r_sp; ++i)
            {
                if (ep_aft_first_block_rec_nums[i] == 0) continue;
                iterIEnd = this->flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[i + 1];
                iterIBegin = iterIEnd - ep_aft_first_block_rec_nums[i];
                for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
            }
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        iterIBegin = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_pred_sp];
        iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[r_sp];
        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
    }
    void for_each_id_st_le_end_gt_Idview(Timestamp val, vector<IdRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        if (compress_first_ep_row_offs.size() <= 1)
        {
            int r_sp = bitvec->rank1(val - base_val + 1);
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        if (ep_le_cnt >= static_cast<int>(compress_first_ep_row_offs.size()) - 1)
        {
            for (int i = 0; i < r_sp; ++i)
            {
                auto len = ep_aft_first_block_rec_nums[i];
                if (len == 0) continue;
                iterIEnd = this->flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[i + 1];
                iterIBegin = iterIEnd - len;
                views.emplace_back(&(*iterIBegin), len);
            }
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            views.emplace_back(&(*iterIBegin), len);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        auto len = static_cast<uint32_t>(flatten_valid_sp_rec_offs[r_sp] - flatten_valid_sp_rec_offs[r_pred_sp]);
        if (len > 0) views.emplace_back(&(*(flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[r_pred_sp])), len);
    }
    void for_each_id_st_le_end_gt_view(
        Timestamp val,
        vector<ResultRangeView> &views
        )
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        if (compress_first_ep_row_offs.size() <= 1)
        {
            int r_sp = bitvec->rank1(val - base_val + 1);
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        int r_sp = bitvec->rank1(val - base_val + 1);
        int ep_le_cnt = first_block_bitvec->rank1(val - base_val + 1);

        if (ep_le_cnt == 0)
        {
            if (flatten_valid_sp_rec_offs[r_sp] > 0) views.emplace_back(&(*flatten_valid_sp_ids.begin()), flatten_valid_sp_rec_offs[r_sp]);
            return;
        }

        if (ep_le_cnt >= static_cast<int>(compress_first_ep_row_offs.size()) - 1)
        {
            for (int i = 0; i < r_sp; ++i)
            {
                auto len = ep_aft_first_block_rec_nums[i];
                if (len == 0) continue;
                iterIEnd = this->flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[i + 1];
                iterIBegin = iterIEnd - len;
                views.emplace_back(&(*iterIBegin), len);
            }
            return;
        }

        int pred_row = ep_le_cnt - 1;
        uint32_t row_begin = compress_first_ep_row_offs[pred_row];
        uint32_t row_end = compress_first_ep_row_offs[pred_row + 1];
        for (uint32_t p = row_begin; p < row_end; ++p)
        {
            const auto &entry = compress_first_ep_offsets_flat[p];
            uint32_t off_pos = entry.offs_pos;
            uint32_t len = entry.len;
            iterIEnd = this->flatten_valid_sp_ids.begin() + this->flatten_valid_sp_rec_offs[off_pos];
            iterIBegin = iterIEnd - len;
            views.emplace_back(&(*iterIBegin), len);
        }

        int r_pred_sp = this->row_sp_limits[pred_row];
        auto len = static_cast<uint32_t>(flatten_valid_sp_rec_offs[r_sp] - flatten_valid_sp_rec_offs[r_pred_sp]);
        if (len > 0) views.emplace_back(&(*(flatten_valid_sp_ids.begin() + flatten_valid_sp_rec_offs[r_pred_sp])), len);
    }

};

class StartpointBucket_Agg
{
public:
    uint32_t bucket_width;
    uint32_t agg_num;
    RelationId agg_flat_buc_cache;

    bool choose_dense;
    unique_ptr<BitvectorInterface> first_block_bitvec;

    vector<uint32_t> first_block_rank_offsets;

    StartpointBucket_Agg(uint32_t bucket_width, uint32_t agg_num, const vector<uint32_t> &all_rank_offsets, const vector<uint32_t> &all_ep_positions);
    ~StartpointBucket_Agg() = default;
    void add_interval(const RecordId id, uint32_t write_pos);
    size_t getTotalMemoryUsage() const;

    void for_each_id_end_gt(Timestamp end, size_t &result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        uint32_t pos = end - bucket_width * agg_num;
        int r = first_block_bitvec->rank1(pos + 1);
        iterIBegin = agg_flat_buc_cache.begin() + first_block_rank_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }

    void for_each_id_end_gt_collect(Timestamp end, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        uint32_t pos = end - bucket_width * agg_num;
        int r = first_block_bitvec->rank1(pos + 1);
        iterIBegin = agg_flat_buc_cache.begin() + first_block_rank_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
    }

    void for_each_id_end_gt_Idview(Timestamp end, vector<IdRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        uint32_t pos = end - bucket_width * agg_num;
        int r = first_block_bitvec->rank1(pos + 1);
        iterIBegin = agg_flat_buc_cache.begin() + first_block_rank_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        auto len = static_cast<uint32_t>(iterIEnd - iterIBegin);
        if (len > 0) views.emplace_back(&(*iterIBegin), len);
    }
    void for_each_id_end_gt_view(Timestamp end, vector<ResultRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        uint32_t pos = end - bucket_width * agg_num;
        int r = first_block_bitvec->rank1(pos + 1);
        iterIBegin = agg_flat_buc_cache.begin() + first_block_rank_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        auto len = static_cast<uint32_t>(iterIEnd - iterIBegin);
        if (len > 0) views.emplace_back(&(*iterIBegin), len);
    }
};

class StartpointBucket_AggLast
{
public:
    RelationId agg_flat_buc_cache;
    Timestamp base_ep;
    bool choose_dense;
    unique_ptr<BitvectorInterface> ep_bitvec;

    vector<uint32_t> ep_prefix_offsets;

    StartpointBucket_AggLast(uint32_t bucket_width, uint32_t agg_num, const vector<uint32_t> &all_rank_offsets, const vector<uint32_t> &all_ep_positions);
    ~StartpointBucket_AggLast() = default;
    void add_interval(const RecordId id, uint32_t write_pos);
    size_t getTotalMemoryUsage() const;

    void for_each_id_end_gt(Timestamp end, size_t &result)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = ep_bitvec->rank1(end - base_ep + 1);
        iterIBegin = agg_flat_buc_cache.begin() + ep_prefix_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI)
        {
            result ^= (*iterI);
        }
    }

    void for_each_id_end_gt_collect(Timestamp end, vector<RecordId> &out_ids)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = ep_bitvec->rank1(end - base_ep + 1);
        iterIBegin = agg_flat_buc_cache.begin() + ep_prefix_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        for (iterI = iterIBegin; iterI != iterIEnd; ++iterI) out_ids.push_back(*iterI);
    }

    void for_each_id_end_gt_Idview(Timestamp end, vector<IdRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = ep_bitvec->rank1(end - base_ep + 1);
        iterIBegin = agg_flat_buc_cache.begin() + ep_prefix_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        auto len = static_cast<uint32_t>(iterIEnd - iterIBegin);
        if (len > 0) views.emplace_back(&(*iterIBegin), len);
    }
    void for_each_id_end_gt_view(Timestamp end, vector<ResultRangeView> &views)
    {
        RelationIdIterator iterI, iterIBegin, iterIEnd;
        int r = ep_bitvec->rank1(end - base_ep + 1);
        iterIBegin = agg_flat_buc_cache.begin() + ep_prefix_offsets[r];
        iterIEnd = agg_flat_buc_cache.end();

        auto len = static_cast<uint32_t>(iterIEnd - iterIBegin);
        if (len > 0) views.emplace_back(&(*iterIBegin), len);
    }
};
