#include "../indices/origin_index.h"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>

// Independently count outstanding requested heap bytes. This checks ownership
// accounting, not merely that the reported categories sum to their own total.
namespace {
size_t live_bytes = 0;
// On macOS/arm64, max_align_t can be 8 while operator new promises 16.
// Preserve both guarantees when placing the accounting header before a block.
struct alignas(std::max_align_t) alignas(16) Header { size_t bytes; };
}
void* operator new(size_t n)
{
    auto* h = static_cast<Header*>(std::malloc(sizeof(Header) + (n ? n : 1)));
    if (!h) throw std::bad_alloc();
    h->bytes = n;
    live_bytes += n;
    return h + 1;
}
void operator delete(void* p) noexcept
{
    if (!p) return;
    auto* h = static_cast<Header*>(p) - 1;
    live_bytes -= h->bytes;
    std::free(h);
}
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }

int main()
{
    {
        std::vector<uint32_t> positions{1, 17, 64, 99};
        const size_t before = live_bytes;
        {
            DenseBitvectorAdapter dense(128, positions);
            SparseBitvectorAdapter sparse(positions);
            assert(dense.getMemoryUsage() + sparse.getMemoryUsage()
                == live_bytes - before + sizeof(dense) + sizeof(sparse));
            assert(dense.rank1(65) == 3 && sparse.rank1(65) == 3);
        }
        assert(live_bytes == before);
    }
    for (bool summary : {false, true})
    for (bool split : {false, true})
    for (uint8_t alpha : {1, 3, 6})
    {
        Relation r;
        r.reserve(512);
        for (int i = 0; i < 512; ++i)
        {
            const int start = summary ? (i % 8) * 3 : i * 3;
            r.emplace_back(i, start, start + (split && i % 3 == 0 ? 100 : 10));
        }
        r.calculateDistinctRatio();
        const size_t before = live_bytes;
        {
            OriginIndex index(r, 64, alpha);
            const auto m = index.getMemoryBreakdown();
            assert(m.total() == live_bytes - before + sizeof(index));
            assert((m.bytes[MemoryBreakdown::SummaryEntries] > 0) == summary);
            for (size_t c = 0; c < MemoryBreakdown::Count; ++c) assert(m.unused[c] <= m.bytes[c]);
            for (int t : {0, 35, 64, 120, 190})
            {
                size_t expected = 0;
                for (const auto& rec : r)
                    if (rec.start <= t + 5 && rec.end >= t) expected ^= rec.id;
                assert(index.execute_Overlaps(RangeQuery(0, t, t + 5)) == expected);
            }
        }
        assert(live_bytes == before);
    }
    // Account for both pointer directories and mixed bucket ownership.
    {
        Relation r;
        for (int i = 0; i < 1000; ++i) {
            const int start = i < 500 ? (i % 2) + 2 : 128 + i % 16;
            r.emplace_back(i, start, i < 500 ? 10 : 160 + i % 16);
        }
        r.calculateDistinctRatio();
        SummaryLayoutOptions options;
        options.per_bucket_bytes = options.total_bytes = 64;
        const size_t before = live_bytes;
        {
            OriginIndex index(r, 64, 3, options);
            assert(index.summaryBuckets() == 1 && index.binaryBuckets() == 1);
            assert(index.getMemoryBreakdown().total() == live_bytes - before + sizeof(index));
        }
        assert(live_bytes == before);
    }
    std::cout << "Memory ownership and query tests passed (12 original configurations plus mixed layout).\n";
}
