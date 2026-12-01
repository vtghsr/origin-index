#pragma once
#include "origin_index_base.h"
#include "summary_layout.h"
#include "../containers/startpointbucket.h"

struct EpOffMeta
{
    uint32_t off_idx;
    uint32_t start;
};

// Static ALL layout. Construction reorders R but retains independent storage.
// Record IDs are preserved; returned views remain valid until index destruction.
class OriginIndex : public OriginIndexBase
{

private:
    uint32_t num_dense_ep_buckets;

    bool should_split;
    vector<uint8_t> summary_layout;
    SummaryLayoutOptions summary_options;
    size_t summary_bucket_count = 0, binary_bucket_count = 0;
    uint64_t predicted_summary_bytes = 0, selected_summary_bytes = 0;

    StartpointBucket_FirstBlockTail** first_block_tail_sp_buckets;

    StartpointBucket_FirstBlock_SimpleSkip** first_block_skip_sp_buckets;

    StartpointBucket_FirstBlock_Simple** first_block_sp_buckets;

    StartpointBucket_Simple** simple_sp_buckets;

    StartpointBucket_SimpleSkip** simple_skip_sp_buckets;

    StartpointBucket_MidTailCache** mid_tail_sp_buckets;
    StartpointBucket_Agg** agg_sp_buckets;
    StartpointBucket_AggLast* last_agg_sp_bucket;
    vector<Timestamp> max_r_each_bucket;

    RelationId all_flatten_valid_ep_ids;
    vector<unique_ptr<BitvectorInterface>> ep_bucket_bitvecs;
    vector<uint32_t> ep_bucket_valid_ep_offs;
    vector<EpOffMeta> ep_bucket_off_meta;

public:
    // R contains valid integer intervals; populate its distinct statistics
    // with calculateDistinctRatio() before requesting the Legacy summary policy.
    OriginIndex(Relation &R, const uint32_t bucket_width, const uint8_t alpha,
               const SummaryLayoutOptions &options = SummaryLayoutOptions());
    size_t summaryBuckets() const { return summary_bucket_count; }
    size_t binaryBuckets() const { return binary_bucket_count; }
    uint64_t selectedSummaryBytes() const { return selected_summary_bytes; }
    bool bucketUsesSummary(size_t i) const { return summary_layout.at(i) != 0; }
    ~OriginIndex();
    OriginIndex(const OriginIndex&) = delete;
    OriginIndex& operator=(const OriginIndex&) = delete;
    // Object sizes plus owned allocation capacities, without input/output buffers.
    uint64_t indexOwnedBytes() const { return getMemoryBreakdown().total(); }
    MemoryBreakdown getMemoryBreakdown() const;
    size_t execute_Overlaps(RangeQuery Q);
    void execute_Overlaps_Collect(RangeQuery Q, vector<RecordId> &out_ids);
    void execute_Overlaps_IdView(RangeQuery Q, vector<IdRangeView> &views);
    void execute_Overlaps_View(RangeQuery Q, vector<ResultRangeView> &views);
};
