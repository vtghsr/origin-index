#pragma once

#include "../origin_types.h"
#include "../containers/relation.h"

class OriginIndexBase
{
public:

    uint32_t bucket_width;
    uint32_t agg_bucket_width;
    uint8_t alpha;

    uint32_t num_ep_buckets;
    uint32_t num_sp_buckets;
    uint32_t num_agg_sp_buckets;

    uint32_t num_empty_ep_buckets;
    uint32_t num_empty_sp_buckets;
    uint32_t num_empty_agg_buckets;

    float avg_simple_sp_bucket_recs;
    float avg_first_block_tail_sp_bucket_recs;
    float avg_first_block_sp_bucket_recs;
    float avg_mid_bucket_recs;
    float avg_agg_bucket_recs;
    float avg_ep_bucket_recs;

    size_t total_records;
    size_t num_simple_sp_bucket_recs;
    size_t num_first_block_sp_bucket_recs;
    size_t num_first_block_tail_sp_bucket_recs;
    size_t num_mid_bucket_recs;
    size_t num_agg_bucket_recs;
    size_t num_ep_bucket_recs;

    OriginIndexBase(Relation &R, const uint32_t bucket_width, const uint8_t alpha);
    virtual ~OriginIndexBase() {};

    virtual size_t execute_Overlaps(RangeQuery Q) {return 0;};

    virtual void execute_Overlaps_Collect(RangeQuery Q, vector<RecordId> &out_ids) {return;};

    virtual void execute_Overlaps_IdView(RangeQuery Q, vector<IdRangeView> &views) {return;};

    virtual void execute_Overlaps_View(RangeQuery Q, vector<ResultRangeView> &views) {return;};
};
