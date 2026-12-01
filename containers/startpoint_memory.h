#pragma once

#include "startpointbucket.h"

namespace index_memory
{
inline void rank(MemoryBreakdown& m, const std::unique_ptr<BitvectorInterface>& b)
{
    if (b) m += b->getMemoryBreakdown();
}

template<class T> MemoryBreakdown boundary(const T& b)
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(b);
    rank(m, b.bitvec);
    m.array(MemoryBreakdown::Ids, b.flatten_valid_sp_ids);
    m.offsets(b.flatten_valid_sp_rec_offs, 1);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_Simple& b)
{
    auto m = boundary(b);
    m.array(MemoryBreakdown::BinaryEndpoints, b.flatten_valid_sp_timestamps);
    m.array(MemoryBreakdown::BinaryEndpoints, b.flatten_valid_sp_timestamps_legacy);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_FirstBlock_Simple& b)
{
    auto m = boundary(b);
    m.array(MemoryBreakdown::BinaryEndpoints, b.flatten_valid_sp_timestamps);
    return m;
}
template<class T> MemoryBreakdown summary(const T& b)
{
    auto m = boundary(b);
    rank(m, b.first_block_bitvec);
    m.array(MemoryBreakdown::SummaryEntries, b.compress_first_ep_offsets_flat);
    m.offsets(b.compress_first_ep_row_offs, 1);
    m.array(MemoryBreakdown::GroupCounters, b.row_sp_limits);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_FirstBlock_SimpleSkip& b)
{
    return summary(b);
}
inline MemoryBreakdown measure(const StartpointBucket_SimpleSkip& b)
{
    auto m = summary(b);
    m.array(MemoryBreakdown::GroupCounters, b.ep_aft_first_block_rec_nums);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_FirstBlockTail& b)
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(b);
    rank(m, b.bitvec);
    m.array(MemoryBreakdown::Ids, b.flatten_tail_sp_ids);
    m.offsets(b.tail_sp_rec_offs, 1);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_MidTailCache& b)
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(b);
    m.array(MemoryBreakdown::Ids, b.flat_buc_cache);
    m.array(MemoryBreakdown::Directories, b.bitvector_vec);
    m.array(MemoryBreakdown::Directories, b.cache_off_metas);
    m.offsets(b.buc_rank_offsets, b.cache_off_metas.size());
    for (const auto& bv : b.bitvector_vec) rank(m, bv);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_Agg& b)
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(b);
    rank(m, b.first_block_bitvec);
    m.array(MemoryBreakdown::Ids, b.agg_flat_buc_cache);
    m.offsets(b.first_block_rank_offsets, 1);
    return m;
}
inline MemoryBreakdown measure(const StartpointBucket_AggLast& b)
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(b);
    rank(m, b.ep_bitvec);
    m.array(MemoryBreakdown::Ids, b.agg_flat_buc_cache);
    m.offsets(b.ep_prefix_offsets, 1);
    return m;
}
template<class T> void buckets(MemoryBreakdown& m, T* const* buckets, size_t count)
{
    if (!buckets) return;
    m.bytes[MemoryBreakdown::Directories] += count * sizeof(T*);
    for (size_t i = 0; i < count; ++i)
        if (buckets[i]) m += measure(*buckets[i]);
}
}
