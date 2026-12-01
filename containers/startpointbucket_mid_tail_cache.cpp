#include "startpointbucket.h"

StartpointBucket_MidTailCache::StartpointBucket_MidTailCache(Relation &R,
    uint32_t left, uint32_t right, uint32_t rec_num,
    uint32_t bucket_width, uint32_t bucket_idx, uint8_t block_num)
    : bucket_width(bucket_width), bucket_idx(bucket_idx), num_dense_blocks(0), num_sparse_blocks(0)
{
    const auto base_val = bucket_idx * bucket_width;
    const auto first_block_lower = base_val + bucket_width;

    vector<uint32_t> block_rec_counts(block_num, 0);
    uint32_t total_cached = 0;
    uint32_t tail_count = 0;
    for (uint32_t i = left; i < right; ++i)
    {
        Timestamp end = R[i].end;
        if (end < first_block_lower) continue;

        ++total_cached;
        int offset = end - base_val;
        int block_id = offset / bucket_width - 1;
        if (block_id >= 0 && block_id < static_cast<int>(block_num))
        {
            ++block_rec_counts[block_id];
        }
        else
        {
            ++tail_count;
        }
    }

    if (total_cached == 0)
    {
        return;
    }

    vector<vector<uint32_t>> bitvec_ones(block_num);
    for (uint32_t b = 0; b < block_num; ++b)
    {
        bitvec_ones[b].reserve(block_rec_counts[b]);
    }

    for (uint32_t i = left; i < right; ++i)
    {
        Timestamp end = R[i].end;
        if (end < first_block_lower) continue;

        uint32_t offset = end - base_val;
        uint32_t block_id = offset / bucket_width - 1;
        if (block_id < 0 || block_id >= static_cast<uint32_t>(block_num)) continue;

        auto block_base = base_val + (block_id + 1) * bucket_width;
        bitvec_ones[block_id].emplace_back(end - block_base);
    }

    this->bitvector_vec.resize(block_num);

    vector<vector<uint32_t>> size_counts(block_num);
    size_t total_rank_offsets = 0;
    for (auto block_id = 0; block_id < block_num; ++block_id)
    {
        auto &positions = bitvec_ones[block_id];
        sort(positions.begin(), positions.end());
        positions.erase(unique(positions.begin(), positions.end()), positions.end());

        uint32_t distinct_ep_count_in_block = positions.size();
        if (distinct_ep_count_in_block > 0)
        {
            const size_t sparse_bytes = sizeof(SparseBitvector) + distinct_ep_count_in_block * sizeof(uint32_t);
            const size_t words = (bucket_width + 63) / 64;
            const size_t dense_bytes = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

            if (dense_bytes <= 3.0 * sparse_bytes)
            {

                this->bitvector_vec[block_id] = std::make_unique<DenseBitvectorAdapter>(bucket_width, positions);
                this->num_dense_blocks++;
            }
            else
            {

                this->bitvector_vec[block_id] = std::make_unique<SparseBitvectorAdapter>(positions);
                this->num_sparse_blocks++;
            }

        }
        else
        {

            this->bitvector_vec[block_id] = std::make_unique<SparseBitvectorAdapter>(vector<uint32_t>());
        }
        size_counts[block_id].resize(positions.size(), 0);
        total_rank_offsets += positions.size() + 1;
    }
    this->cache_off_metas.resize(block_num);
    this->buc_rank_offsets.resize(total_rank_offsets);

    for (uint32_t i = left; i < right; ++i)
    {
        Timestamp end = R[i].end;
        if (end < first_block_lower) continue;

        uint32_t offset = end - base_val;
        uint32_t block_id = offset / bucket_width - 1;
        if (block_id < 0 || block_id >= static_cast<uint32_t>(block_num)) continue;

        if (size_counts[block_id].empty()) continue;
        auto block_base = base_val + (block_id + 1) * bucket_width;
        auto pos = end - block_base;
        int r = this->bitvector_vec[block_id]->rank1(pos);
        ++size_counts[block_id][r];
    }

    uint32_t global_offset = 0;
    uint32_t off_cursor = 0;
    for (uint32_t block_id = 0; block_id < block_num; ++block_id)
    {
        auto &meta = this->cache_off_metas[block_id];
        meta.off_idx = off_cursor;
        meta.start = global_offset;

        this->buc_rank_offsets[off_cursor] = 0;
        const auto &counts = size_counts[block_id];
        for (auto j = 0; j < counts.size(); ++j)
        {
            this->buc_rank_offsets[off_cursor + j + 1] = this->buc_rank_offsets[off_cursor + j] + counts[j];
        }

        global_offset += this->buc_rank_offsets[off_cursor + counts.size()];
        off_cursor += counts.size() + 1;
    }

    this->flat_buc_cache.resize(total_cached);
    vector<uint32_t> write_pos = this->buc_rank_offsets;
    uint32_t tail_write_pos = global_offset;

    for (uint32_t i = left; i < right; ++i)
    {
        Timestamp end = R[i].end;
        if (end < first_block_lower) continue;

        uint32_t offset = end - base_val;
        uint32_t block_id = offset / bucket_width - 1;
        if (block_id < 0 || block_id >= static_cast<uint32_t>(block_num))
        {
            this->flat_buc_cache[tail_write_pos++] = R[i].id;
            continue;
        }

        uint32_t block_base = base_val + (block_id + 1) * bucket_width;
        uint32_t pos = end - block_base;
        int r = this->bitvector_vec[block_id]->rank1(pos);

        const auto &meta = this->cache_off_metas[block_id];
        uint32_t write_idx = static_cast<uint32_t>(meta.off_idx + r);
        uint32_t real_pos = meta.start + write_pos[write_idx]++;
        this->flat_buc_cache[real_pos] = R[i].id;
    }
}

size_t StartpointBucket_MidTailCache::getTotalMemoryUsage() const
{
    size_t total = sizeof(*this);
    total += flat_buc_cache.capacity() * sizeof(RecordId);
    total += buc_rank_offsets.capacity() * sizeof(uint32_t);
    total += cache_off_metas.capacity() * sizeof(CacheOffMeta);

    total += bitvector_vec.capacity() * sizeof(BitvectorInterface);
    for (const auto &bitvec : bitvector_vec)
    {
        total += bitvec->getMemoryUsage();
    }

    return total;
}
