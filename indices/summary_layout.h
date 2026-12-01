#pragma once
#include "../containers/relation.h"

// Budgets cover summary entries, row offsets and row limits, not the entire index.
struct SummaryLayoutOptions
{
    enum class Policy { Adaptive, Legacy, Binary };
    Policy policy = Policy::Adaptive;
    size_t per_bucket_bytes = size_t(64) * 1024 * 1024;
    size_t total_bytes = size_t(256) * 1024 * 1024;
};

struct SummaryBucketEstimate
{
    uint64_t entries = 0;
    uint64_t table_bytes = 0;
    uint32_t records = 0;
    uint32_t starts = 0;
    uint32_t thresholds = 0;
    bool locally_repeated = false;
};

// R is sorted by (start,end). Estimate exactly, without expanding summary rows.
inline SummaryBucketEstimate estimateSummaryBucket(
    const Relation &R, uint32_t left, uint32_t right, Timestamp upper, bool first_only)
{
    SummaryBucketEstimate out;
    vector<Timestamp> thresholds;
    vector<pair<Timestamp, Timestamp>> groups;
    thresholds.reserve(right - left);
    for (uint32_t begin = left; begin < right; )
    {
        const Timestamp start = R[begin].start;
        Timestamp maximum = numeric_limits<Timestamp>::min();
        bool included = false;
        uint32_t end = begin;
        while (end < right && R[end].start == start)
        {
            if (!first_only || R[end].end < upper)
            {
                ++out.records;
                included = true;
                maximum = max(maximum, R[end].end);
                if (R[end].end < upper) thresholds.push_back(R[end].end);
            }
            ++end;
        }
        if (included) groups.emplace_back(start, maximum);
        begin = end;
    }
    sort(thresholds.begin(), thresholds.end());
    thresholds.erase(unique(thresholds.begin(), thresholds.end()), thresholds.end());
    out.starts = static_cast<uint32_t>(groups.size());
    out.thresholds = static_cast<uint32_t>(thresholds.size());
    for (const auto &group : groups)
    {
        const auto first = lower_bound(thresholds.begin(), thresholds.end(), group.first);
        const auto last = lower_bound(first, thresholds.end(), group.second);
        out.entries += static_cast<uint64_t>(last - first);
    }
    out.table_bytes = out.entries * 8 + (uint64_t(2) * out.thresholds + 1) * sizeof(uint32_t);
    // Repetition is evaluated on the records/thresholds represented by this table.
    out.locally_repeated = out.records != 0 &&
        uint64_t(max(out.starts, out.thresholds)) * 10 <= out.records;
    return out;
}
