#include "../indices/origin_index.h"
#include <cassert>
#include <random>

static void fixture(Relation &r, bool split) {
    auto add = [&](int s, int e, int n) {
        for (int k=0; k<n; ++k) r.emplace_back(static_cast<RecordId>(r.size()), s, e);
    };
    // Small repeated bucket; bucket 1 deliberately empty; large repeated bucket.
    add(2, 5, 100); add(4, 8, 100);
    for (int s=0; s<12; ++s) for (int e=15; e<30; ++e) add(128+s, 128+e, 12);
    // Sparse starts: the local repetition test must reject this bucket.
    for (int s=0; s<20; ++s) add(192+s, 220+s, 1);
    // This bucket has only tails when split; test null objects/empty first block.
    if (split) { add(2, 400, 1000); add(300, 420, 20); }
    r.calculateDistinctRatio();
}

static void checkQueries(OriginIndex &idx, const Relation &r) {
    std::mt19937 rng(41);
    vector<pair<int,int>> queries;
    for(int a=0;a<=448;++a) {
        queries.emplace_back(a,a); // every equality and bucket boundary
        queries.emplace_back(0,a);
        queries.emplace_back(a,448);
    }
    for(int k=0;k<300;++k) {
        int a=rng()%449, b=rng()%449;
        queries.emplace_back(min(a,b),max(a,b));
    }
    for(const auto &q:queries) {
        RangeQuery query(0,q.first,q.second);
        vector<RecordId> want, got, ids, ranges;
        size_t xor_value=0;
        for(const auto &rec:r) if(rec.start<=q.second && rec.end>=q.first) {
            want.push_back(rec.id); xor_value^=rec.id;
        }
        sort(want.begin(),want.end());
        assert(idx.execute_Overlaps(query)==xor_value);
        idx.execute_Overlaps_Collect(query,got);
        vector<IdRangeView> iv; idx.execute_Overlaps_IdView(query,iv);
        for(const auto &v:iv) ids.insert(ids.end(),v.begin,v.begin+v.len);
        vector<ResultRangeView> rv; idx.execute_Overlaps_View(query,rv);
        for(const auto &v:rv) for(uint32_t j=0;j<v.len;++j) ranges.push_back(v.getId(j));
        for(auto *v:{&got,&ids,&ranges}) { sort(v->begin(),v->end()); assert(*v==want); }
    }
}

int main() {
    for(bool split:{false,true}) for(uint8_t alpha:{1,3}) {
        Relation r;
        fixture(r, split);
        // The adaptive selector must not fall back globally on this statistic.
        r.distinct_ratio = 1.0;
        SummaryLayoutOptions mixed;
        mixed.per_bucket_bytes=100; mixed.total_bytes=100;
        OriginIndex idx(r,64,alpha,mixed);
        assert(idx.summaryBuckets()==1 && idx.binaryBuckets()==2);
        assert(idx.bucketUsesSummary(0) && !idx.bucketUsesSummary(1) && !idx.bucketUsesSummary(2));
        assert(idx.selectedSummaryBytes()<=100);
        checkQueries(idx,r);
        // Both repeated buckets fit per-bucket, but only the cheap one fits total.
        auto total=mixed; total.per_bucket_bytes=100000;
        OriginIndex capped(r,64,alpha,total);
        assert(capped.summaryBuckets()==1); checkQueries(capped,r);
        auto zero=mixed; zero.total_bytes=0;
        OriginIndex none(r,64,alpha,zero);
        assert(none.summaryBuckets()==0); checkQueries(none,r);
        auto all=mixed; all.per_bucket_bytes=all.total_bytes=100000;
        OriginIndex adaptive(r,64,alpha,all);
        assert(adaptive.summaryBuckets()==2 && adaptive.binaryBuckets()==1);
        checkQueries(adaptive,r);
        r.calculateDistinctRatio();
        for(auto policy:{SummaryLayoutOptions::Policy::Legacy,SummaryLayoutOptions::Policy::Binary}) {
            auto options=all; options.policy=policy;
            OriginIndex other(r,64,alpha,options); checkQueries(other,r);
            if(policy==SummaryLayoutOptions::Policy::Binary) assert(other.summaryBuckets()==0);
            else assert(other.summaryBuckets()==3 && other.binaryBuckets()==0);
        }
    }
    std::cout << "Mixed layout, split/unsplit, budget and four query API checks passed.\n";
}
