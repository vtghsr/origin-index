#include "startpointbucket.h"

StartpointBucket_Agg::StartpointBucket_Agg(uint32_t bucket_width, uint32_t agg_num,
    const vector<uint32_t> &all_rank_offsets, const vector<uint32_t> &all_ep_positions)
    : choose_dense(false)
{

    this->bucket_width = bucket_width;
    this->agg_num = agg_num;
    this->agg_flat_buc_cache.resize(all_rank_offsets.back());

    vector<uint32_t> block0_positions;
    block0_positions.reserve(all_ep_positions.size());

    for (auto i = 0; i < all_ep_positions.size(); ++i)
    {
        if (all_ep_positions[i] >= bucket_width) break;
        block0_positions.push_back(all_ep_positions[i]);
    }

    if (!block0_positions.empty())
    {
        uint32_t distinct_ep_count_in_block0 = block0_positions.size();
        const size_t sparse_bytes = sizeof(SparseBitvector) + distinct_ep_count_in_block0 * sizeof(uint32_t);
        const size_t words = (bucket_width + 63) / 64;
        const size_t dense_bytes = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

        if (dense_bytes <= 3.0 * sparse_bytes)
        {

            this->first_block_bitvec = std::make_unique<DenseBitvectorAdapter>(bucket_width, block0_positions);
            this->choose_dense = true;
        }
        else
        {

            this->first_block_bitvec = std::make_unique<SparseBitvectorAdapter>(block0_positions);
        }
    }
    else
    {

        this->first_block_bitvec = std::make_unique<SparseBitvectorAdapter>(vector<uint32_t>());
    }

    int k = block0_positions.size();
    this->first_block_rank_offsets.resize(k + 1);
    for (int j = 0; j < k; ++j)
    {
        this->first_block_rank_offsets[j] = all_rank_offsets[j];
    }
    this->first_block_rank_offsets[k] = all_rank_offsets[k];
}

void StartpointBucket_Agg::add_interval(const RecordId id, uint32_t write_pos)
{
    this->agg_flat_buc_cache[write_pos] = id;
}

size_t StartpointBucket_Agg::getTotalMemoryUsage() const
{

    size_t total = sizeof(*this);

    total += agg_flat_buc_cache.capacity() * sizeof(RecordId);

    total += first_block_rank_offsets.capacity() * sizeof(uint32_t);

    if (first_block_bitvec != nullptr)
    {
        total += first_block_bitvec->getMemoryUsage();
    }
    return total;
}

StartpointBucket_AggLast::StartpointBucket_AggLast(uint32_t bucket_width, uint32_t agg_num,
    const vector<uint32_t> &all_rank_offsets, const vector<uint32_t> &all_ep_positions)
    : choose_dense(false)
{
    uint32_t total_size = all_rank_offsets.back();
    this->agg_flat_buc_cache.resize(total_size);

    uint32_t ep_count = all_ep_positions.size();
    this->base_ep = bucket_width * agg_num;

    if (ep_count > 0)
    {
        uint32_t distinct_ep_count = all_ep_positions.size();
        const size_t sparse_bytes = sizeof(SparseBitvector) + distinct_ep_count * sizeof(uint32_t);
        uint32_t dense_bitvec_width = *max_element(all_ep_positions.begin(), all_ep_positions.end()) + 1;
        const size_t words = (dense_bitvec_width + 63) / 64;
        const size_t dense_bytes = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

        if (dense_bytes <= 3.0 * sparse_bytes)
        {

            this->ep_bitvec = std::make_unique<DenseBitvectorAdapter>(dense_bitvec_width, all_ep_positions);
            this->choose_dense = true;
        }
        else
        {

            this->ep_bitvec = std::make_unique<SparseBitvectorAdapter>(all_ep_positions);
        }
    }
    else
    {

        this->ep_bitvec = std::make_unique<SparseBitvectorAdapter>(vector<uint32_t>());
    }

    this->ep_prefix_offsets.resize(ep_count + 1);
    for (uint32_t i = 0; i <= ep_count; ++i)
    {
        this->ep_prefix_offsets[i] = all_rank_offsets[i];
    }

}

void StartpointBucket_AggLast::add_interval(const RecordId id, uint32_t write_pos)
{
    this->agg_flat_buc_cache[write_pos] = id;
}

size_t StartpointBucket_AggLast::getTotalMemoryUsage() const
{
    size_t total = sizeof(*this);
    total += agg_flat_buc_cache.capacity() * sizeof(RecordId);
    total += ep_prefix_offsets.capacity() * sizeof(uint32_t);
    if (ep_bitvec != nullptr)
    {
        total += ep_bitvec->getMemoryUsage();
    }
    return total;
}
