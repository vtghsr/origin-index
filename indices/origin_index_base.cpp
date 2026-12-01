#include "origin_index_base.h"

OriginIndexBase::OriginIndexBase(Relation &R, const uint32_t bucket_width, const uint8_t alpha)
{
    if (R.empty() || R.size() > static_cast<size_t>(std::numeric_limits<RecordId>::max()))
        throw std::invalid_argument("Require 1..2147483647 intervals");
    const uint64_t aggregate_width = uint64_t(bucket_width) * alpha;
    const uint64_t timestamp_max = std::numeric_limits<Timestamp>::max();
    if (!bucket_width || !alpha || aggregate_width > timestamp_max)
        throw std::invalid_argument("Require positive w and alpha with w * alpha <= 2147483647");
    Timestamp max_endpoint = 0;
    for (const auto& record : R) {
        if (record.start < 0 || record.end < record.start || record.end >= Timestamp(timestamp_max))
            throw std::invalid_argument("Require 0 <= start <= end < 2147483647");
        max_endpoint = std::max(max_endpoint, record.end);
    }
    // Constructors store exclusive bucket upper bounds in Timestamp as well.
    if ((uint64_t(max_endpoint) / aggregate_width + 1) * aggregate_width > timestamp_max)
        throw std::invalid_argument("Bucket upper bound exceeds 2147483647; choose smaller w or alpha");
    this->bucket_width = bucket_width;
    this->alpha = alpha;
    this->agg_bucket_width = static_cast<uint32_t>(aggregate_width);

    this->num_ep_buckets = 0;
    this->num_sp_buckets = 0;
    this->num_agg_sp_buckets = 0;

    this->num_empty_ep_buckets = 0;
    this->num_empty_sp_buckets = 0;
    this->num_empty_agg_buckets = 0;

    this->total_records = R.size();
    this->num_simple_sp_bucket_recs = 0;
    this->num_first_block_tail_sp_bucket_recs = 0;
    this->num_first_block_sp_bucket_recs = 0;
    this->num_ep_bucket_recs = 0;
    this->num_mid_bucket_recs = 0;
    this->num_agg_bucket_recs = 0;

    this->avg_simple_sp_bucket_recs = 0.0;
    this->avg_first_block_tail_sp_bucket_recs = 0.0;
    this->avg_first_block_sp_bucket_recs = 0.0;
    this->avg_ep_bucket_recs = 0.0;
    this->avg_mid_bucket_recs = 0.0;
    this->avg_agg_bucket_recs = 0.0;
}

