#include "startpointbucket.h"

StartpointBucket_Simple::StartpointBucket_Simple(Relation &R,
    uint32_t left, uint32_t right,
    uint32_t bucket_width, Timestamp base,
    const vector<uint32_t> &valid_sp_positions)

    : bucket_width(bucket_width), base_val(base), choose_dense(false)
{

    auto valid_size = valid_sp_positions.size();

    const size_t sparse_bytes = sizeof(SparseBitvector) + valid_size * sizeof(uint32_t);
    const size_t words = (bucket_width + 63) / 64;
    const size_t dense_bytes = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

    if (dense_bytes <= 3.0 * sparse_bytes)
    {

        this->bitvec = std::make_unique<DenseBitvectorAdapter>(bucket_width, valid_sp_positions);
        this->choose_dense = true;
    }
    else
    {

        this->bitvec = std::make_unique<SparseBitvectorAdapter>(valid_sp_positions);
    }

    uint32_t rec_num = right - left;

    this->flatten_valid_sp_ids.reserve(rec_num);
    this->flatten_valid_sp_rec_offs.reserve(valid_size + 1);

    Timestamp max_ep = R[left].end;
    for (uint32_t i = left + 1; i < right; ++i)
    {
        Timestamp end = R[i].end;
        if (end > max_ep) max_ep = end;
    }

    this->use_compact_ep16 = (max_ep - base_val) <= static_cast<Timestamp>(std::numeric_limits<uint16_t>::max());

    if (this->use_compact_ep16)
    {
        this->flatten_valid_sp_timestamps.reserve(rec_num);
    }
    else
    {
        this->flatten_valid_sp_timestamps_legacy.reserve(rec_num);
    }

    Timestamp current_val = R[left].start;
    this->flatten_valid_sp_ids.emplace_back(R[left].id);
    this->flatten_valid_sp_rec_offs.emplace_back(0);
    if (this->use_compact_ep16)
    {
        this->flatten_valid_sp_timestamps.emplace_back(static_cast<uint16_t>(R[left].end - base_val));
    }
    else
    {
        this->flatten_valid_sp_timestamps_legacy.emplace_back(R[left].end);
    }

    for (uint32_t i = left + 1; i < right; ++i)
    {
        RecordId id = R[i].id;
        Timestamp start = R[i].start, end = R[i].end;
        this->flatten_valid_sp_ids.emplace_back(id);

        if (this->use_compact_ep16)
        {
            this->flatten_valid_sp_timestamps.emplace_back(static_cast<uint16_t>(end - base_val));
        }
        else
        {
            this->flatten_valid_sp_timestamps_legacy.emplace_back(end);
        }

        if (start != current_val)
        {
            this->flatten_valid_sp_rec_offs.emplace_back(i - left);
            current_val = start;
        }
    }
    this->flatten_valid_sp_rec_offs.emplace_back(right - left);
}

size_t StartpointBucket_Simple::getTotalMemoryUsage() const
{
    size_t total = sizeof(*this);

    total += bitvec->getMemoryUsage();

    total += flatten_valid_sp_ids.capacity() * sizeof(RecordId);

    total += flatten_valid_sp_timestamps.capacity() * sizeof(uint16_t);

    total += flatten_valid_sp_timestamps_legacy.capacity() * sizeof(Timestamp);

    total += flatten_valid_sp_rec_offs.capacity() * sizeof(uint32_t);

    return total;
}
