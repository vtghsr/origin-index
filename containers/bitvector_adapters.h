#pragma once

#include "bitvector_interface.h"
#include "sparsebitvector.h"
#include "../containers/bitvector.h"

class SparseBitvectorAdapter : public BitvectorInterface {
public:
    SparseBitvectorAdapter(const std::vector<uint32_t>& pos)
        : v(pos) {}
    bool get(uint32_t p) const override { return v.get(p); }
    int rank1(uint32_t p) const override { return v.rank1(p); }
    size_t getMemoryUsage() const override { return getMemoryBreakdown().total(); }
    MemoryBreakdown getMemoryBreakdown() const override {
        auto m = v.getMemoryBreakdown();
        m.bytes[MemoryBreakdown::Objects] = sizeof(*this);
        return m;
    }
private:
    SparseBitvector v;
};

class DenseBitvectorAdapter : public BitvectorInterface {
public:
    DenseBitvectorAdapter(uint32_t size, const std::vector<uint32_t>& ones)
        : v(size, ones) {}
    bool get(uint32_t p) const override { return v.get(p); }
    int rank1(uint32_t p) const override { return v.rank1(p); }
    size_t getMemoryUsage() const override { return getMemoryBreakdown().total(); }
    MemoryBreakdown getMemoryBreakdown() const override {
        auto m = v.getMemoryBreakdown();
        m.bytes[MemoryBreakdown::Objects] = sizeof(*this);
        return m;
    }
private:
    BitVector v;
};
