#ifndef _BITVECTOR_H_
#define _BITVECTOR_H_

#include "../origin_types.h"
#include "memory_breakdown.h"

class BitVector
{
public:

    BitVector() {}

    BitVector(uint32_t size, const vector<uint32_t>& ones)
    {
        auto bits_size = (size + 63) / 64;
        this->bits.resize(bits_size, 0);
        this->rank_lut.resize(bits_size + 1, 0);

        for (uint32_t pos : ones)
        {
            auto word_idx = pos / 64;
            auto bit_idx = pos % 64;
            this->bits[word_idx] |= (1ULL << bit_idx);
        }

        for (auto i = 0; i < bits_size; ++i)
        {
            this->rank_lut[i + 1] = this->rank_lut[i] + __builtin_popcountll(bits[i]);
        }
    }

    inline void set(uint32_t pos){
        auto word_idx = pos / 64;
        auto bit_idx = pos % 64;
        uint64_t mask = 1ULL << bit_idx;
        auto rank_lut_size = this->rank_lut.size();
        if ((this->bits[word_idx] & mask) == 0)
        {
            this->bits[word_idx] |= mask;
            for (auto j = word_idx + 1; j < rank_lut_size; ++j)
            {
                this->rank_lut[j] += 1;
            }
        }
    }

    inline bool get(uint32_t pos) const{
        if (this->bits.size() == 0) return false;
        return (this->bits[pos / 64] >> (pos % 64)) & 1;
    }

    inline int rank1(uint32_t pos) const{
        if (this->bits.size() == 0) return 0;
        auto word_idx = pos / 64;
        auto bit_idx = pos % 64;
        if (word_idx >= this->bits.size()) return this->rank_lut.back();
        auto in_word = __builtin_popcountll(this->bits[word_idx] & ((1ULL << bit_idx) - 1));
        return this->rank_lut[word_idx] + in_word;
    }

    size_t getMemoryUsage() const{
        return getMemoryBreakdown().total();
    }

    MemoryBreakdown getMemoryBreakdown() const {
        MemoryBreakdown m;
        m.bytes[MemoryBreakdown::Objects] = sizeof(*this);
        m.array(MemoryBreakdown::DenseBits, bits);
        m.array(MemoryBreakdown::DenseRank, rank_lut);
        return m;
    }

private:
    vector<uint64_t> bits;
    vector<uint32_t> rank_lut;

};

#endif
