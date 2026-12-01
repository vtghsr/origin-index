#include "startpointbucket.h"

StartpointBucket_FirstBlock_SimpleSkip::StartpointBucket_FirstBlock_SimpleSkip(Relation &R,
    uint32_t left, uint32_t right, uint32_t rec_num,
    uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions, size_t expected_entries)

    : bucket_width(bucket_width), base_val(base), choose_dense_st(false), choose_dense_ep(false)
{
    const auto valid_size = valid_sp_positions.size();

    const size_t sparse_bytes_st = sizeof(SparseBitvector) + valid_size * sizeof(uint32_t);
    const size_t words = (bucket_width + 63) / 64;
    const size_t dense_bytes_st = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

    if (dense_bytes_st <= 3.0 * sparse_bytes_st)
    {

        this->bitvec = std::make_unique<DenseBitvectorAdapter>(bucket_width, valid_sp_positions);
        this->choose_dense_st = true;
    }
    else
    {

        this->bitvec = std::make_unique<SparseBitvectorAdapter>(valid_sp_positions);
    }

    const auto first_block_upper = base + bucket_width;

    this->flatten_valid_sp_ids.reserve(rec_num);
    this->flatten_valid_sp_rec_offs.reserve(valid_size + 1);

    vector<Timestamp> first_block_ends;
    first_block_ends.reserve(rec_num);
    vector<uint8_t> ep_exists(bucket_width, static_cast<uint8_t>(0));

    this->flatten_valid_sp_rec_offs.emplace_back(0);

    uint32_t group_begin = left;
    while (group_begin < right)
    {
        Timestamp current_val = R[group_begin].start;
        uint32_t group_end = group_begin;
        bool has_first_block = false;
        while (group_end < right && R[group_end].start == current_val)
        {
            Timestamp end = R[group_end].end;
            if (end >= base && end < first_block_upper)
            {
                has_first_block = true;
                this->flatten_valid_sp_ids.emplace_back(R[group_end].id);
                first_block_ends.emplace_back(end);
                ep_exists[end - base] = static_cast<uint8_t>(1);
            }
            ++group_end;
        }
        if (has_first_block)
        {
            this->flatten_valid_sp_rec_offs.emplace_back(this->flatten_valid_sp_ids.size());
        }
        group_begin = group_end;
    }

    vector<uint32_t> valid_ep_positions;
    valid_ep_positions.reserve(bucket_width);
    for (uint32_t pos = 0; pos < bucket_width; ++pos)
    {
        if (ep_exists[pos]) valid_ep_positions.emplace_back(pos);
    }

    uint32_t ep_count = valid_ep_positions.size();
    const size_t sparse_bytes_end = sizeof(SparseBitvector) + ep_count * sizeof(uint32_t);
    const size_t dense_bytes_end = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

    if (dense_bytes_end <= 3.0 * sparse_bytes_end)
    {

        this->first_block_bitvec = std::make_unique<DenseBitvectorAdapter>(bucket_width, valid_ep_positions);
        this->choose_dense_ep = true;
    }
    else
    {

        this->first_block_bitvec = std::make_unique<SparseBitvectorAdapter>(valid_ep_positions);
    }

    this->compress_first_ep_offsets_flat.clear();
    if (expected_entries != numeric_limits<size_t>::max())
        this->compress_first_ep_offsets_flat.reserve(expected_entries);
    this->compress_first_ep_row_offs.clear();
    this->compress_first_ep_row_offs.reserve(ep_count + 1);
    this->compress_first_ep_row_offs.emplace_back(0);
    this->row_sp_limits.resize(ep_count);

    vector<uint32_t> cursor;
    cursor.reserve(valid_size);
    for (uint32_t i = 0; i < valid_size; ++i)
    {
        cursor.emplace_back(this->flatten_valid_sp_rec_offs[i]);
    }

    uint32_t rank_limit = 0;
    for (auto row_idx = 0; row_idx < ep_count; ++row_idx)
    {
        uint32_t ep_pos = valid_ep_positions[row_idx];
        while (rank_limit < valid_size && valid_sp_positions[rank_limit] <= ep_pos)
        {
            ++rank_limit;
        }
        this->row_sp_limits[row_idx] = rank_limit;

        Timestamp t = base + ep_pos;
        for (uint32_t j = 0; j < rank_limit; ++j)
        {
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[j + 1];
            uint32_t cur = cursor[j];
            while (cur < end_idx && first_block_ends[cur] <= t)
            {
                ++cur;
            }
            cursor[j] = cur;
        }

        for (uint32_t j = 0; j < this->row_sp_limits[row_idx]; ++j)
        {
            uint32_t end_idx = this->flatten_valid_sp_rec_offs[j + 1];
            uint32_t cur = cursor[j];
            if (cur < end_idx)
            {
                uint32_t len = end_idx - cur;

                this->compress_first_ep_offsets_flat.emplace_back(j + 1, len);
            }
        }
        this->compress_first_ep_row_offs.emplace_back(static_cast<uint32_t>(this->compress_first_ep_offsets_flat.size()));
    }
    if (expected_entries != numeric_limits<size_t>::max() &&
        compress_first_ep_offsets_flat.size() != expected_entries)
        throw logic_error("summary entry estimate does not match constructed table");
}

size_t StartpointBucket_FirstBlock_SimpleSkip::getTotalMemoryUsage() const
{
    size_t total = sizeof(*this);

    total += bitvec->getMemoryUsage() + first_block_bitvec->getMemoryUsage();

    total += flatten_valid_sp_ids.capacity() * sizeof(int);

    total += flatten_valid_sp_rec_offs.capacity() * sizeof(uint32_t);

    total += compress_first_ep_offsets_flat.capacity() * sizeof(CompressSpRangeEntry);

    total += compress_first_ep_row_offs.capacity() * sizeof(uint32_t);

    total += row_sp_limits.capacity() * sizeof(uint32_t);

    return total;
}
