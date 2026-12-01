#include "origin_index.h"
#include "../containers/startpoint_memory.h"

static_assert(sizeof(CompressSpRangeEntry) == 8, "Update summary byte estimate when entry layout changes");

namespace
{
constexpr double kSplitTailThreshold = 0.20;
constexpr double kSummaryDistinctThreshold = 0.10;


}

OriginIndex::OriginIndex(Relation &R, const uint32_t bucket_width, const uint8_t alpha,
                         const SummaryLayoutOptions &options)
    : OriginIndexBase(R, bucket_width, alpha),
      first_block_tail_sp_buckets(nullptr),
      first_block_skip_sp_buckets(nullptr),
      first_block_sp_buckets(nullptr),
      simple_sp_buckets(nullptr),
      simple_skip_sp_buckets(nullptr),
      mid_tail_sp_buckets(nullptr),
      agg_sp_buckets(nullptr),
      last_agg_sp_bucket(nullptr),
      should_split(false), summary_options(options)
{

    sort(R.begin(), R.end(), CompareStartAscEndAsc);

    const Timestamp max_startpoint = R.back().start;
    const uint32_t sp_bucket_count = (max_startpoint / bucket_width) + 1;
    const uint32_t agg_bucket_count = (max_startpoint / agg_bucket_width) + 1;

    const bool legacy_summary = options.policy == SummaryLayoutOptions::Policy::Legacy &&
        R.distinct_ratio <= kSummaryDistinctThreshold;

    vector<uint32_t> sp_bucket_offsets(sp_bucket_count + 1, 0);
    uint32_t next_record = 0;
    for (uint32_t i = 0; i < sp_bucket_count; ++i)
    {
        const Timestamp bucket_upper = static_cast<Timestamp>((i + 1) * bucket_width);
        while (next_record < total_records && R[next_record].start < bucket_upper)
        {
            ++next_record;
        }
        sp_bucket_offsets[i + 1] = next_record;
    }

    this->max_r_each_bucket.resize(sp_bucket_count, -1);
    vector<uint32_t> first_block_rec_nums(sp_bucket_count, 0);
    vector<uint32_t> tail_rec_nums(sp_bucket_count, 0);
    size_t total_first_block_rec_num = 0;
    size_t total_tail_rec_num = 0;
    for (uint32_t i = 0; i < sp_bucket_count; ++i)
    {
        const uint32_t left = sp_bucket_offsets[i], right = sp_bucket_offsets[i + 1];
        if (left == right) continue;

        const Timestamp upper = static_cast<Timestamp>((i + 1) * bucket_width);
        Timestamp max_end = R[left].end;
        for (uint32_t j = left; j < right; ++j)
        {
            max_end = max(max_end, R[j].end);
            if (R[j].end < upper)
            {
                ++first_block_rec_nums[i];
                ++total_first_block_rec_num;
            }
            else
            {
                ++tail_rec_nums[i];
                ++total_tail_rec_num;
            }
        }
        this->max_r_each_bucket[i] = max_end;
    }

    const size_t total_simple_recs = total_first_block_rec_num + total_tail_rec_num;
    const double tail_ratio = total_simple_recs == 0
        ? 0.0
        : static_cast<double>(total_tail_rec_num) / static_cast<double>(total_simple_recs);
    this->should_split = total_tail_rec_num > 0 && tail_ratio >= kSplitTailThreshold;

    summary_layout.assign(sp_bucket_count, 0);
    vector<SummaryBucketEstimate> estimates(sp_bucket_count);
    vector<uint32_t> candidates;
    if (options.policy != SummaryLayoutOptions::Policy::Binary)
    {
        for (uint32_t i = 0; i < sp_bucket_count; ++i)
        {
            if (sp_bucket_offsets[i] == sp_bucket_offsets[i + 1]) continue;
            estimates[i] = estimateSummaryBucket(R, sp_bucket_offsets[i], sp_bucket_offsets[i + 1],
                static_cast<Timestamp>((i + 1) * bucket_width), should_split);
            const auto &estimate = estimates[i];
            if (!estimate.records) continue;
            predicted_summary_bytes += estimate.table_bytes;
            const bool repeated = options.policy == SummaryLayoutOptions::Policy::Legacy
                ? legacy_summary : estimate.locally_repeated;

            if (repeated && estimate.entries <= numeric_limits<uint32_t>::max() &&
                (options.policy == SummaryLayoutOptions::Policy::Legacy ||
                 estimate.table_bytes <= options.per_bucket_bytes))
                candidates.push_back(i);
        }

        stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
            return estimates[a].table_bytes < estimates[b].table_bytes;
        });
        for (uint32_t i : candidates)
        {
            if (options.policy == SummaryLayoutOptions::Policy::Legacy ||
                estimates[i].table_bytes <= options.total_bytes - selected_summary_bytes)
            {
                summary_layout[i] = 1;
                selected_summary_bytes += estimates[i].table_bytes;
            }
        }
    }
    for (uint32_t i = 0; i < sp_bucket_count; ++i)
    {
        const bool populated = should_split ? first_block_rec_nums[i] != 0
            : sp_bucket_offsets[i] != sp_bucket_offsets[i + 1];
        if (populated) { if (summary_layout[i]) ++summary_bucket_count; else ++binary_bucket_count; }
    }
    this->mid_tail_sp_buckets = new StartpointBucket_MidTailCache*[sp_bucket_count]();
    if (this->should_split)
    {
        this->first_block_tail_sp_buckets = new StartpointBucket_FirstBlockTail*[sp_bucket_count]();
        this->first_block_skip_sp_buckets = new StartpointBucket_FirstBlock_SimpleSkip*[sp_bucket_count]();
        this->first_block_sp_buckets = new StartpointBucket_FirstBlock_Simple*[sp_bucket_count]();
    }
    else
    {
        this->simple_skip_sp_buckets = new StartpointBucket_SimpleSkip*[sp_bucket_count]();
        this->simple_sp_buckets = new StartpointBucket_Simple*[sp_bucket_count]();
    }

    vector<uint8_t> first_bitmap(bucket_width, static_cast<uint8_t>(0));
    vector<uint8_t> tail_bitmap(bucket_width, static_cast<uint8_t>(0));
    vector<uint8_t> all_start_bitmap(bucket_width, static_cast<uint8_t>(0));
    for (uint32_t i = 0; i < sp_bucket_count; ++i)
    {
        const uint32_t left = sp_bucket_offsets[i];
        const uint32_t right = sp_bucket_offsets[i + 1];
        if (left == right) continue;

        const Timestamp base = static_cast<Timestamp>(i * bucket_width);
        const Timestamp upper = base + bucket_width;
        if (this->should_split)
        {
            fill(first_bitmap.begin(), first_bitmap.end(), static_cast<uint8_t>(0));
            fill(tail_bitmap.begin(), tail_bitmap.end(), static_cast<uint8_t>(0));
            for (uint32_t j = left; j < right; ++j)
            {
                const uint32_t pos = static_cast<uint32_t>(R[j].start - base);
                if (R[j].end < upper)
                {
                    first_bitmap[pos] = static_cast<uint8_t>(1);
                }
                else
                {
                    tail_bitmap[pos] = static_cast<uint8_t>(1);
                }
            }

            const uint32_t first_sp_count = static_cast<uint32_t>(
                accumulate(first_bitmap.begin(), first_bitmap.end(), 0u));
            const uint32_t tail_sp_count = static_cast<uint32_t>(
                accumulate(tail_bitmap.begin(), tail_bitmap.end(), 0u));
            vector<uint32_t> first_positions(first_sp_count);
            vector<uint32_t> tail_positions(tail_sp_count);
            uint32_t first_write = 0, tail_write = 0;
            for (uint32_t pos = 0; pos < bucket_width; ++pos)
            {
                if (first_bitmap[pos]) first_positions[first_write++] = pos;
                if (tail_bitmap[pos]) tail_positions[tail_write++] = pos;
            }

            if (!first_positions.empty())
            {
                if (summary_layout[i])
                {
                    this->first_block_skip_sp_buckets[i] =
                        new StartpointBucket_FirstBlock_SimpleSkip(
                            R, left, right, first_block_rec_nums[i], bucket_width, base, first_positions, static_cast<size_t>(estimates[i].entries));
                }
                else
                {
                    this->first_block_sp_buckets[i] =
                        new StartpointBucket_FirstBlock_Simple(
                            R, left, right, first_block_rec_nums[i], bucket_width, base, first_positions);
                }
            }
            if (!tail_positions.empty())
            {
                this->first_block_tail_sp_buckets[i] =
                    new StartpointBucket_FirstBlockTail(
                        R, left, right, tail_rec_nums[i], bucket_width, base, tail_positions);
            }
        }
        else
        {
            fill(all_start_bitmap.begin(), all_start_bitmap.end(), static_cast<uint8_t>(0));
            for (uint32_t j = left; j < right; ++j)
            {
                all_start_bitmap[R[j].start - base] = static_cast<uint8_t>(1);
            }
            const uint32_t valid_sp_count = static_cast<uint32_t>(
                accumulate(all_start_bitmap.begin(), all_start_bitmap.end(), 0u));
            vector<uint32_t> valid_sp_positions(valid_sp_count);
            uint32_t write = 0;
            for (uint32_t pos = 0; pos < bucket_width; ++pos)
            {
                if (all_start_bitmap[pos])
                {
                    valid_sp_positions[write++] = pos;
                }
            }
            if (summary_layout[i])
            {
                this->simple_skip_sp_buckets[i] =
                    new StartpointBucket_SimpleSkip(R, left, right, bucket_width, base, valid_sp_positions, static_cast<size_t>(estimates[i].entries));
            }
            else
            {
                this->simple_sp_buckets[i] =
                    new StartpointBucket_Simple(R, left, right, bucket_width, base, valid_sp_positions);
            }
        }

        const uint8_t block_num = static_cast<uint8_t>(alpha - 1 - (i % alpha));
        if (block_num > 0 && tail_rec_nums[i] > 0)
        {
            this->mid_tail_sp_buckets[i] =
                new StartpointBucket_MidTailCache(
                    R, left, right, tail_rec_nums[i], bucket_width, i, block_num);
        }
    }

    if (agg_bucket_count > 1)
    {
        this->agg_sp_buckets = new StartpointBucket_Agg*[agg_bucket_count - 1]();
    }
    vector<uint32_t> agg_rec_counts(agg_bucket_count, 0);
    for (const Record &rec : R)
    {
        const uint32_t l_idx = rec.start / agg_bucket_width;
        const uint32_t r_idx = rec.end / agg_bucket_width;
        for (uint32_t i = l_idx; i < min(agg_bucket_count, r_idx); ++i)
        {
            ++agg_rec_counts[i];
        }
    }

    vector<vector<uint32_t>> agg_ep_positions(agg_bucket_count);
    vector<uint32_t> agg_write_pos(agg_bucket_count, 0);
    for (uint32_t i = 0; i < agg_bucket_count; ++i)
    {
        agg_ep_positions[i].resize(agg_rec_counts[i]);
    }
    for (const Record &rec : R)
    {
        const uint32_t l_idx = rec.start / agg_bucket_width, r_idx = rec.end / agg_bucket_width;
        for (uint32_t i = l_idx; i < min(agg_bucket_count, r_idx); ++i)
        {
            agg_ep_positions[i][agg_write_pos[i]++] = rec.end - agg_bucket_width * (i + 1);
        }
    }

    vector<vector<uint32_t>> agg_value_counts(agg_bucket_count);
    vector<vector<uint32_t>> agg_rank_offsets(agg_bucket_count);
    for (uint32_t i = 0; i < agg_bucket_count; ++i)
    {
        vector<uint32_t> &positions = agg_ep_positions[i];
        sort(positions.begin(), positions.end());
        positions.erase(unique(positions.begin(), positions.end()), positions.end());
        agg_value_counts[i].resize(positions.size(), 0);
    }
    for (const Record &rec : R)
    {
        const uint32_t l_idx = rec.start / agg_bucket_width, r_idx = rec.end / agg_bucket_width;
        for (uint32_t i = l_idx; i < min(agg_bucket_count, r_idx); ++i)
        {
            const uint32_t off = rec.end - agg_bucket_width * (i + 1);
            const auto iter = lower_bound(agg_ep_positions[i].begin(), agg_ep_positions[i].end(), off);
            const uint32_t pos = static_cast<uint32_t>(iter - agg_ep_positions[i].begin());
            ++agg_value_counts[i][pos];
        }
    }
    for (uint32_t i = 0; i < agg_bucket_count; ++i)
    {
        agg_rank_offsets[i].resize(agg_value_counts[i].size() + 1, 0);
        for (uint32_t j = 0; j < agg_value_counts[i].size(); ++j)
        {
            agg_rank_offsets[i][j + 1] = agg_rank_offsets[i][j] + agg_value_counts[i][j];
        }
        if (agg_rank_offsets[i].size() <= 1) continue;
        if (i + 1 < agg_bucket_count)
        {
            this->agg_sp_buckets[i] =
                new StartpointBucket_Agg(agg_bucket_width, i + 1, agg_rank_offsets[i], agg_ep_positions[i]);
        }
        else
        {
            this->last_agg_sp_bucket =
                new StartpointBucket_AggLast(agg_bucket_width, agg_bucket_count, agg_rank_offsets[i], agg_ep_positions[i]);
        }
    }

    vector<vector<uint32_t>> agg_next_write = agg_rank_offsets;
    for (const Record &rec : R)
    {
        const uint32_t l_idx = rec.start / agg_bucket_width, r_idx = rec.end / agg_bucket_width;
        for (uint32_t i = l_idx; i < min(agg_bucket_count, r_idx); ++i)
        {
            const uint32_t off = rec.end - agg_bucket_width * (i + 1);
            const auto iter = lower_bound(agg_ep_positions[i].begin(), agg_ep_positions[i].end(), off);
            const uint32_t pos = static_cast<uint32_t>(iter - agg_ep_positions[i].begin());
            const uint32_t write_pos = agg_next_write[i][pos]++;
            if (i + 1 < agg_bucket_count)
            {
                this->agg_sp_buckets[i]->add_interval(rec.id, write_pos);
            }
            else
            {
                this->last_agg_sp_bucket->add_interval(rec.id, write_pos);
            }
        }
    }

    vector<Timestamp> all_endpoints(total_records);
    for (size_t i = 0; i < total_records; ++i)
    {
        all_endpoints[i] = R[i].end;
    }
    sort(all_endpoints.begin(), all_endpoints.end());

    const Timestamp max_endpoint = all_endpoints.back();
    const uint32_t ep_bucket_count = (max_endpoint / bucket_width) + 1;
    vector<uint32_t> ep_bucket_start(ep_bucket_count + 1, 0);
    next_record = 0;
    for (uint32_t i = 0; i < ep_bucket_count; ++i)
    {
        const Timestamp upper = static_cast<Timestamp>((i + 1) * bucket_width);
        while (next_record < total_records && all_endpoints[next_record] < upper)
        {
            ++next_record;
        }
        ep_bucket_start[i + 1] = next_record;
    }

    vector<uint32_t> ep_offset_counts(ep_bucket_count, 1);
    uint32_t total_ep_offsets = 0;
    for (uint32_t i = 0; i < ep_bucket_count; ++i)
    {
        const uint32_t left = ep_bucket_start[i], right = ep_bucket_start[i + 1];
        uint32_t distinct_in_bucket = 0;
        if (left < right)
        {
            distinct_in_bucket = 1;
            for (uint32_t j = left + 1; j < right; ++j)
            {
                if (all_endpoints[j] != all_endpoints[j - 1])
                    ++distinct_in_bucket;
            }
        }
        ep_offset_counts[i] = distinct_in_bucket + 1;
        total_ep_offsets += ep_offset_counts[i];
    }

    this->ep_bucket_bitvecs.resize(ep_bucket_count);
    this->ep_bucket_off_meta.resize(ep_bucket_count);
    this->ep_bucket_valid_ep_offs.resize(total_ep_offsets);
    uint32_t flat_cursor = 0;
    this->num_dense_ep_buckets = 0;
    for (uint32_t i = 0; i < ep_bucket_count; ++i)
    {
        const Timestamp base = static_cast<Timestamp>(i * bucket_width);
        const uint32_t left = ep_bucket_start[i], right = ep_bucket_start[i + 1];
        this->ep_bucket_off_meta[i] = {flat_cursor, left};
        this->ep_bucket_valid_ep_offs[flat_cursor++] = 0;
        if (left == right)
        {
            this->ep_bucket_bitvecs[i] = std::make_unique<SparseBitvectorAdapter>(vector<uint32_t>());
            continue;
        }

        vector<uint32_t> valid_ep_positions(ep_offset_counts[i] - 1);
        uint32_t write = 0;
        Timestamp current = all_endpoints[left];
        for (uint32_t j = left + 1; j < right; ++j)
        {
            if (all_endpoints[j] != current)
            {
                valid_ep_positions[write++] = current - base;
                this->ep_bucket_valid_ep_offs[flat_cursor++] = j - left;
                current = all_endpoints[j];
            }
        }
        valid_ep_positions[write] = current - base;
        this->ep_bucket_valid_ep_offs[flat_cursor++] = right - left;

        uint32_t distinct_ep_count_in_buc = valid_ep_positions.size();
        const size_t sparse_bytes = sizeof(SparseBitvector) + distinct_ep_count_in_buc * sizeof(uint32_t);
        const size_t words = (bucket_width + 63) / 64;
        const size_t dense_bytes = sizeof(BitVector) + words * sizeof(uint64_t) + (words + 1) * sizeof(uint32_t);

        if (dense_bytes <= 3.0 * sparse_bytes)
        {

            this->ep_bucket_bitvecs[i] = std::make_unique<DenseBitvectorAdapter>(bucket_width, valid_ep_positions);
            this->num_dense_ep_buckets++;
        }
        else
        {

            this->ep_bucket_bitvecs[i] = std::make_unique<SparseBitvectorAdapter>(valid_ep_positions);
        }

    }

    vector<uint32_t> ep_write_ptr = this->ep_bucket_valid_ep_offs;
    this->all_flatten_valid_ep_ids.resize(total_records);
    for (const Record &rec : R)
    {
        const uint32_t bucket_idx = rec.end / bucket_width;
        const uint32_t offset = rec.end - bucket_idx * bucket_width;
        const uint32_t rank = static_cast<uint32_t>(this->ep_bucket_bitvecs[bucket_idx]->rank1(offset));
        const EpOffMeta &meta = this->ep_bucket_off_meta[bucket_idx];
        const uint32_t pos = meta.off_idx + rank;
        this->all_flatten_valid_ep_ids[meta.start + ep_write_ptr[pos]++] = rec.id;
    }

    this->num_ep_buckets = ep_bucket_count;
    this->num_sp_buckets = sp_bucket_count;
    this->num_agg_sp_buckets = agg_bucket_count;
}

OriginIndex::~OriginIndex()
{
    for (uint32_t i = 0; i < num_sp_buckets; ++i)
    {
        delete (first_block_tail_sp_buckets == nullptr ? nullptr : first_block_tail_sp_buckets[i]);
        delete (first_block_skip_sp_buckets == nullptr ? nullptr : first_block_skip_sp_buckets[i]);
        delete (first_block_sp_buckets == nullptr ? nullptr : first_block_sp_buckets[i]);
        delete (simple_sp_buckets == nullptr ? nullptr : simple_sp_buckets[i]);
        delete (simple_skip_sp_buckets == nullptr ? nullptr : simple_skip_sp_buckets[i]);
        delete (mid_tail_sp_buckets == nullptr ? nullptr : mid_tail_sp_buckets[i]);
    }
    delete[] first_block_tail_sp_buckets;
    delete[] first_block_skip_sp_buckets;
    delete[] first_block_sp_buckets;
    delete[] simple_sp_buckets;
    delete[] simple_skip_sp_buckets;
    delete[] mid_tail_sp_buckets;

    if (agg_sp_buckets != nullptr)
    {
        for (uint32_t i = 0; i + 1 < num_agg_sp_buckets; ++i)
        {
            delete agg_sp_buckets[i];
        }
    }
    delete[] agg_sp_buckets;
    delete last_agg_sp_bucket;
}

size_t OriginIndex::execute_Overlaps(RangeQuery Q)
{
    size_t result = 0;
    const uint32_t l_idx = Q.start / bucket_width;
    if (l_idx >= num_ep_buckets)
    {
        return result;
    }
    const uint32_t l_offset = Q.start % bucket_width;

    const uint32_t r_idx = Q.end / bucket_width;
    const bool right_out_of_range = r_idx >= num_ep_buckets;
    const uint32_t ep_r_idx = right_out_of_range ? num_ep_buckets - 1 : r_idx;
    const uint32_t ep_r_exclusive_offset = right_out_of_range ? bucket_width : Q.end % bucket_width + 1;

    if (l_idx == r_idx)
    {
        const auto &bitvec_ptr = this->ep_bucket_bitvecs[ep_r_idx];
        const uint32_t r1 = static_cast<uint32_t>(bitvec_ptr->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(bitvec_ptr->rank1(ep_r_exclusive_offset));

        const EpOffMeta &meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        auto end = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r2];
        for (auto iter = begin; iter != end; ++iter)
        {
            result ^= *iter;
        }
    }
    else
    {
        const uint32_t r1 = static_cast<uint32_t>(this->ep_bucket_bitvecs[l_idx]->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(this->ep_bucket_bitvecs[ep_r_idx]->rank1(ep_r_exclusive_offset));
        const EpOffMeta &left_meta = this->ep_bucket_off_meta[l_idx];
        const EpOffMeta &right_meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + left_meta.start + this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        auto end = this->all_flatten_valid_ep_ids.begin() + right_meta.start + this->ep_bucket_valid_ep_offs[right_meta.off_idx + r2];
        for (auto iter = begin; iter != end; ++iter)
        {
            result ^= *iter;
        }
    }

    const uint32_t agg_idx = Q.end / agg_bucket_width;
    if (agg_idx >= num_agg_sp_buckets)
    {
        if (last_agg_sp_bucket != nullptr)
        {
            last_agg_sp_bucket->for_each_id_end_gt(Q.end, result);
        }
        return result;
    }

    const uint32_t group_left = agg_idx * alpha;
    const uint32_t mid_right = min(r_idx, num_sp_buckets);
    if (agg_idx > 0 && agg_sp_buckets[agg_idx - 1] != nullptr)
    {
        agg_sp_buckets[agg_idx - 1]->for_each_id_end_gt(Q.end, result);
    }
    for (uint32_t i = group_left; i < mid_right; ++i)
    {
        if (mid_tail_sp_buckets[i] != nullptr && max_r_each_bucket[i] > Q.end)
        {
            mid_tail_sp_buckets[i]->for_each_id_end_gt(Q.end, result);
        }
    }
    if (r_idx < num_sp_buckets && max_r_each_bucket[r_idx] > Q.end)
    {
        if (should_split)
        {
            if (summary_layout[r_idx] && first_block_skip_sp_buckets[r_idx] != nullptr)
            {
                first_block_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt(Q.end, result);
            }
            if (!summary_layout[r_idx] && first_block_sp_buckets[r_idx] != nullptr)
            {
                first_block_sp_buckets[r_idx]->for_each_id_st_le_end_gt(Q.end, result);
            }
            if (first_block_tail_sp_buckets[r_idx] != nullptr)
            {
                first_block_tail_sp_buckets[r_idx]->for_each_id_st_le(Q.end, result);
            }
        }
        else if (summary_layout[r_idx] && simple_skip_sp_buckets[r_idx] != nullptr)
        {
            simple_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt(Q.end, result);
        }
        else if (!summary_layout[r_idx] && simple_sp_buckets[r_idx] != nullptr)
        {
            simple_sp_buckets[r_idx]->for_each_id_st_le_end_gt(Q.end, result);
        }
    }

    return result;
}

void OriginIndex::execute_Overlaps_Collect(RangeQuery Q, vector<RecordId> &out_ids)
{
    out_ids.clear();
    const uint32_t l_idx = Q.start / bucket_width;
    if (l_idx >= num_ep_buckets)
    {
        return;
    }
    const uint32_t l_offset = Q.start % bucket_width;

    const uint32_t r_idx = Q.end / bucket_width;
    const bool right_out_of_range = r_idx >= num_ep_buckets;
    const uint32_t ep_r_idx = right_out_of_range ? num_ep_buckets - 1 : r_idx;
    const uint32_t ep_r_exclusive_offset = right_out_of_range ? bucket_width : Q.end % bucket_width + 1;

    if (l_idx == r_idx)
    {
        const auto &bitvec_ptr = this->ep_bucket_bitvecs[ep_r_idx];
        const uint32_t r1 = static_cast<uint32_t>(bitvec_ptr->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(bitvec_ptr->rank1(ep_r_exclusive_offset));
        const EpOffMeta &meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        auto end = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r2];
        for (auto iter = begin; iter != end; ++iter)
        {
            out_ids.push_back(*iter);
        }
    }
    else
    {
        const uint32_t r1 = static_cast<uint32_t>(this->ep_bucket_bitvecs[l_idx]->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(this->ep_bucket_bitvecs[ep_r_idx]->rank1(ep_r_exclusive_offset));
        const EpOffMeta &left_meta = this->ep_bucket_off_meta[l_idx];
        const EpOffMeta &right_meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + left_meta.start + this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        auto end = this->all_flatten_valid_ep_ids.begin() + right_meta.start + this->ep_bucket_valid_ep_offs[right_meta.off_idx + r2];
        for (auto iter = begin; iter != end; ++iter)
        {
            out_ids.push_back(*iter);
        }
    }

    const uint32_t agg_idx = Q.end / agg_bucket_width;
    if (agg_idx >= num_agg_sp_buckets)
    {
        if (last_agg_sp_bucket != nullptr)
        {
            last_agg_sp_bucket->for_each_id_end_gt_collect(Q.end, out_ids);
        }
        return;
    }
    const uint32_t group_left = agg_idx * alpha;
    const uint32_t mid_right = min(r_idx, num_sp_buckets);
    if (agg_idx > 0 && agg_sp_buckets[agg_idx - 1] != nullptr)
    {
        agg_sp_buckets[agg_idx - 1]->for_each_id_end_gt_collect(Q.end, out_ids);
    }
    for (uint32_t i = group_left; i < mid_right; ++i)
    {
        if (mid_tail_sp_buckets[i] != nullptr && max_r_each_bucket[i] > Q.end)
        {
            mid_tail_sp_buckets[i]->for_each_id_end_gt_collect(Q.end, out_ids);
        }
    }
    if (r_idx < num_sp_buckets && max_r_each_bucket[r_idx] > Q.end)
    {
        if (should_split)
        {
            if (summary_layout[r_idx] && first_block_skip_sp_buckets[r_idx] != nullptr)
            {
                first_block_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_collect(Q.end, out_ids);
            }
            if (!summary_layout[r_idx] && first_block_sp_buckets[r_idx] != nullptr)
            {
                first_block_sp_buckets[r_idx]->for_each_id_st_le_end_gt_collect(Q.end, out_ids);
            }
            if (first_block_tail_sp_buckets[r_idx] != nullptr)
            {
                first_block_tail_sp_buckets[r_idx]->for_each_id_st_le_collect(Q.end, out_ids);
            }
        }
        else if (summary_layout[r_idx] && simple_skip_sp_buckets[r_idx] != nullptr)
        {
            simple_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_collect(Q.end, out_ids);
        }
        else if (!summary_layout[r_idx] && simple_sp_buckets[r_idx] != nullptr)
        {
            simple_sp_buckets[r_idx]->for_each_id_st_le_end_gt_collect(Q.end, out_ids);
        }
    }
}

void OriginIndex::execute_Overlaps_IdView(RangeQuery Q, vector<IdRangeView> &views)
{
    views.clear();
    const uint32_t l_idx = Q.start / bucket_width;
    if (l_idx >= num_ep_buckets)
    {
        return;
    }
    const uint32_t l_offset = Q.start % bucket_width;

    const uint32_t r_idx = Q.end / bucket_width;
    const bool right_out_of_range = r_idx >= num_ep_buckets;
    const uint32_t ep_r_idx = right_out_of_range ? num_ep_buckets - 1 : r_idx;
    const uint32_t ep_r_exclusive_offset = right_out_of_range ? bucket_width : Q.end % bucket_width + 1;

    if (l_idx == r_idx)
    {

        const auto &bitvec_ptr = this->ep_bucket_bitvecs[ep_r_idx];
        const uint32_t r1 = static_cast<uint32_t>(bitvec_ptr->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(bitvec_ptr->rank1(ep_r_exclusive_offset));
        const EpOffMeta &meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        const uint32_t len = this->ep_bucket_valid_ep_offs[meta.off_idx + r2] - this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        if (len > 0) views.emplace_back(&(*begin), len);

    }
    else
    {

        const uint32_t r1 = static_cast<uint32_t>(this->ep_bucket_bitvecs[l_idx]->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(this->ep_bucket_bitvecs[ep_r_idx]->rank1(ep_r_exclusive_offset));
        const EpOffMeta &left_meta = this->ep_bucket_off_meta[l_idx];
        const EpOffMeta &right_meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + left_meta.start + this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        const uint32_t len = right_meta.start - left_meta.start + this->ep_bucket_valid_ep_offs[right_meta.off_idx + r2] - this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        if (len > 0) views.emplace_back(&(*begin), len);

    }

    const uint32_t agg_idx = Q.end / agg_bucket_width;
    if (agg_idx >= num_agg_sp_buckets)
    {
        if (last_agg_sp_bucket != nullptr)
        {
            last_agg_sp_bucket->for_each_id_end_gt_Idview(Q.end, views);
        }
        return;
    }
    const uint32_t group_left = agg_idx * alpha;
    const uint32_t mid_right = min(r_idx, num_sp_buckets);
    if (agg_idx > 0 && agg_sp_buckets[agg_idx - 1] != nullptr)
    {
        agg_sp_buckets[agg_idx - 1]->for_each_id_end_gt_Idview(Q.end, views);
    }
    for (uint32_t i = group_left; i < mid_right; ++i)
    {
        if (mid_tail_sp_buckets[i] != nullptr && max_r_each_bucket[i] > Q.end)
        {
            mid_tail_sp_buckets[i]->for_each_id_end_gt_Idview(Q.end, views);
        }
    }
    if (r_idx < num_sp_buckets && max_r_each_bucket[r_idx] > Q.end)
    {
        if (should_split)
        {
            if (summary_layout[r_idx] && first_block_skip_sp_buckets[r_idx] != nullptr)
            {
                first_block_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_Idview(Q.end, views);
            }
            if (!summary_layout[r_idx] && first_block_sp_buckets[r_idx] != nullptr)
            {
                first_block_sp_buckets[r_idx]->for_each_id_st_le_end_gt_Idview(Q.end, views);
            }
            if (first_block_tail_sp_buckets[r_idx] != nullptr)
            {
                first_block_tail_sp_buckets[r_idx]->for_each_id_st_le_Idview(Q.end, views);
            }
        }
        else if (summary_layout[r_idx] && simple_skip_sp_buckets[r_idx] != nullptr)
        {
            simple_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_Idview(Q.end, views);
        }
        else if (!summary_layout[r_idx] && simple_sp_buckets[r_idx] != nullptr)
        {
            simple_sp_buckets[r_idx]->for_each_id_st_le_end_gt_Idview(Q.end, views);
        }
    }
}

void OriginIndex::execute_Overlaps_View(RangeQuery Q, vector<ResultRangeView> &views)
{
    views.clear();
    const uint32_t l_idx = Q.start / bucket_width;
    if (l_idx >= num_ep_buckets)
    {
        return;
    }
    const uint32_t l_offset = Q.start % bucket_width;

    const uint32_t r_idx = Q.end / bucket_width;
    const bool right_out_of_range = r_idx >= num_ep_buckets;
    const uint32_t ep_r_idx = right_out_of_range ? num_ep_buckets - 1 : r_idx;
    const uint32_t ep_r_exclusive_offset = right_out_of_range ? bucket_width : Q.end % bucket_width + 1;

    if (l_idx == r_idx)
    {

        const auto &bitvec_ptr = this->ep_bucket_bitvecs[ep_r_idx];
        const uint32_t r1 = static_cast<uint32_t>(bitvec_ptr->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(bitvec_ptr->rank1(ep_r_exclusive_offset));
        const EpOffMeta &meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + meta.start + this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        const uint32_t len = this->ep_bucket_valid_ep_offs[meta.off_idx + r2] - this->ep_bucket_valid_ep_offs[meta.off_idx + r1];
        if (len > 0) views.emplace_back(&(*begin), len);

    }
    else
    {

        const uint32_t r1 = static_cast<uint32_t>(this->ep_bucket_bitvecs[l_idx]->rank1(l_offset));
        const uint32_t r2 = static_cast<uint32_t>(this->ep_bucket_bitvecs[ep_r_idx]->rank1(ep_r_exclusive_offset));
        const EpOffMeta &left_meta = this->ep_bucket_off_meta[l_idx];
        const EpOffMeta &right_meta = this->ep_bucket_off_meta[ep_r_idx];
        auto begin = this->all_flatten_valid_ep_ids.begin() + left_meta.start + this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        const uint32_t len = right_meta.start - left_meta.start + this->ep_bucket_valid_ep_offs[right_meta.off_idx + r2] - this->ep_bucket_valid_ep_offs[left_meta.off_idx + r1];
        if (len > 0) views.emplace_back(&(*begin), len);

    }

    const uint32_t agg_idx = Q.end / agg_bucket_width;
    if (agg_idx >= num_agg_sp_buckets)
    {
        if (last_agg_sp_bucket != nullptr)
        {
            last_agg_sp_bucket->for_each_id_end_gt_view(Q.end, views);
        }
        return;
    }
    const uint32_t group_left = agg_idx * alpha;
    const uint32_t mid_right = min(r_idx, num_sp_buckets);
    if (agg_idx > 0 && agg_sp_buckets[agg_idx - 1] != nullptr)
    {
        agg_sp_buckets[agg_idx - 1]->for_each_id_end_gt_view(Q.end, views);
    }
    for (uint32_t i = group_left; i < mid_right; ++i)
    {
        if (mid_tail_sp_buckets[i] != nullptr && max_r_each_bucket[i] > Q.end)
        {
            mid_tail_sp_buckets[i]->for_each_id_end_gt_view(Q.end, views);
        }
    }
    if (r_idx < num_sp_buckets && max_r_each_bucket[r_idx] > Q.end)
    {
        if (should_split)
        {
            if (summary_layout[r_idx] && first_block_skip_sp_buckets[r_idx] != nullptr)
            {
                first_block_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_view(
                    Q.end, views
                );
            }
            if (!summary_layout[r_idx] && first_block_sp_buckets[r_idx] != nullptr)
            {
                first_block_sp_buckets[r_idx]->for_each_id_st_le_end_gt_view(
                    Q.end, views
                );
            }
            if (first_block_tail_sp_buckets[r_idx] != nullptr)
            {
                first_block_tail_sp_buckets[r_idx]->for_each_id_st_le_view(
                    Q.end, views
                );
            }
        }
        else if (summary_layout[r_idx] && simple_skip_sp_buckets[r_idx] != nullptr)
        {
            simple_skip_sp_buckets[r_idx]->for_each_id_st_le_end_gt_view(
                Q.end, views
                );
        }
        else if (!summary_layout[r_idx] && simple_sp_buckets[r_idx] != nullptr)
        {
            simple_sp_buckets[r_idx]->for_each_id_st_le_end_gt_view(
                Q.end, views
                );
        }
    }
}

MemoryBreakdown OriginIndex::getMemoryBreakdown() const
{
    MemoryBreakdown m;
    m.bytes[MemoryBreakdown::Objects] = sizeof(*this);
    m.array(MemoryBreakdown::Directories, max_r_each_bucket);
    m.array(MemoryBreakdown::Directories, summary_layout);
    m.array(MemoryBreakdown::Directories, ep_bucket_bitvecs);
    m.array(MemoryBreakdown::Directories, ep_bucket_off_meta);
    m.array(MemoryBreakdown::Ids, all_flatten_valid_ep_ids);
    m.offsets(ep_bucket_valid_ep_offs, num_ep_buckets);
    for (const auto& bv : ep_bucket_bitvecs) index_memory::rank(m, bv);
    index_memory::buckets(m, first_block_tail_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, first_block_skip_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, first_block_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, simple_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, simple_skip_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, mid_tail_sp_buckets, num_sp_buckets);
    index_memory::buckets(m, agg_sp_buckets, num_agg_sp_buckets > 0 ? num_agg_sp_buckets - 1 : 0);
    if (last_agg_sp_bucket) m += index_memory::measure(*last_agg_sp_bucket);
    return m;
}

