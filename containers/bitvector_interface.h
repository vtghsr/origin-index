#pragma once
#include "memory_breakdown.h"

struct BitvectorInterface {
    virtual ~BitvectorInterface() = default;
    virtual bool get(uint32_t pos) const = 0;
    virtual int rank1(uint32_t pos) const = 0;
    virtual size_t getMemoryUsage() const = 0;
    virtual MemoryBreakdown getMemoryBreakdown() const = 0;
};
