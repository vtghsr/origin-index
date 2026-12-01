#pragma once
#include "../origin_types.h"
#include "memory_breakdown.h"

class SparseBitvector
{
public:

    SparseBitvector() {};

    SparseBitvector(const vector<uint32_t>& valid_positions)
    {
        this->positions.reserve(valid_positions.size());
        for (auto p : valid_positions) this->positions.emplace_back(p);
    }

    inline bool get(uint32_t pos) const
    {
        if (pos < 0 || positions.empty()) return false;
        return binary_search(this->positions.begin(), this->positions.end(), pos);
    }

    inline int rank1(uint32_t pos) const
    {
        if (pos == 0) return 0;
        if (positions.empty()) return 0;
        return upper_bound(this->positions.begin(), this->positions.end(), pos - 1)
            - this->positions.begin();
    }

    inline size_t size() const
    {
        return positions.size();
    }

    size_t getMemoryUsage() const
    {
        return getMemoryBreakdown().total();
    }

    MemoryBreakdown getMemoryBreakdown() const {
        MemoryBreakdown m;
        m.bytes[MemoryBreakdown::Objects] = sizeof(*this);
        m.array(MemoryBreakdown::SparsePositions, positions);
        return m;
    }

private:
    vector<uint32_t> positions;

};
