#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>

// Object sizes include embedded container headers; array() adds only heap payloads.
// Capacity, rather than size, accounts for all bytes retained by each vector.
struct MemoryBreakdown
{
    enum Category { Objects, Directories, OffsetSentinels, Offsets, DenseBits,
        DenseRank, SparsePositions, SummaryEntries, GroupCounters,
        BinaryEndpoints, Ids, Count };
    std::array<uint64_t, Count> bytes{};
    std::array<uint64_t, Count> unused{};

    static const char* name(size_t i)
    {
        static const char* names[] = {"objects", "directories", "offset_sentinels",
            "offset_values", "dense_bits", "dense_rank_lut", "sparse_positions",
            "summary_entries", "group_counters", "binary_endpoints", "ids"};
        return names[i];
    }
    uint64_t total() const
    {
        uint64_t n = 0;
        for (auto b : bytes) n += b;
        return n;
    }
    uint64_t metadata() const { return total() - bytes[Ids]; }
    MemoryBreakdown& operator+=(const MemoryBreakdown& other)
    {
        for (size_t i = 0; i < Count; ++i)
        {
            bytes[i] += other.bytes[i];
            unused[i] += other.unused[i];
        }
        return *this;
    }
    template<class T> void array(Category c, const std::vector<T>& v)
    {
        bytes[c] += v.capacity() * sizeof(T);
        unused[c] += (v.capacity() - v.size()) * sizeof(T);
    }
    void offsets(const std::vector<uint32_t>& v, size_t sentinels)
    {
        sentinels = std::min(sentinels, v.size());
        bytes[OffsetSentinels] += sentinels * sizeof(uint32_t);
        bytes[Offsets] += (v.capacity() - sentinels) * sizeof(uint32_t);
        unused[Offsets] += (v.capacity() - v.size()) * sizeof(uint32_t);
    }
};
