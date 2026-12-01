#include "startpointbucket.h"

StartpointBucket_FirstBlockTail::StartpointBucket_FirstBlockTail(Relation &R,
    uint32_t left, uint32_t right, uint32_t rec_num,
    uint32_t bucket_width, Timestamp base, const vector<uint32_t> &valid_sp_positions)

    : bucket_width(bucket_width), base_val(base), choose_dense(false)
{

    uint32_t distinct_sp = valid_sp_positions.size();
    const size_t sparse_bytes = sizeof(SparseBitvector) + distinct_sp * sizeof(uint32_t);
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

    const auto first_block_upper = base + bucket_width;
    this->flatten_tail_sp_ids.reserve(rec_num);
    this->tail_sp_rec_offs.reserve(valid_sp_positions.size() + 1);
    this->tail_sp_rec_offs.emplace_back(0);

    uint32_t group_begin = left;
    while (group_begin < right)
    {
        Timestamp current_val = R[group_begin].start;
        uint32_t group_end = group_begin;
        bool has_tail = false;
        while (group_end < right && R[group_end].start == current_val)
        {
            if (R[group_end].end >= first_block_upper)
            {
                this->flatten_tail_sp_ids.emplace_back(R[group_end].id);
                has_tail = true;
            }
            ++group_end;
        }

        if (has_tail)
        {
            this->tail_sp_rec_offs.emplace_back(this->flatten_tail_sp_ids.size());
        }
        group_begin = group_end;
    }

}

size_t StartpointBucket_FirstBlockTail::getTotalMemoryUsage() const
{
    size_t total = sizeof(*this);

    total += bitvec->getMemoryUsage();

    total += flatten_tail_sp_ids.capacity() * sizeof(int);

    total += tail_sp_rec_offs.capacity() * sizeof(uint32_t);

    return total;
}
