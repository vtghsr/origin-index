"""Requested storage for the current static OriginIndex adaptive layout.

Uses exported ABI sizes, constructor-specific cardinalities and the current
3.0 dense/sparse rule. Does not allocate replicated IDs or summary matrices.
"""
import json
import time
from pathlib import Path
import numpy as np

CATEGORIES=('objects','directories','offset_sentinels','offset_values','dense_bits',
            'dense_rank_lut','sparse_positions','summary_entries','group_counters',
            'binary_endpoints','ids')


def load_layout(path):
    raw=json.loads(Path(path).read_text())
    if raw.get('schema_version')!=1 or raw.get('query_stats_enabled')!=0:
        raise ValueError('expected schema 1 layout exported for query_stats_enabled=0')
    sizes={k:v['sizeof'] for k,v in raw['types'].items()}
    # Accept existing server exports while using the public index name internally.
    previous_index = sizes.pop('BI_IDX_ALL', None)
    if 'OriginIndex' not in sizes and previous_index is not None:
        sizes['OriginIndex'] = previous_index
    required=['pointer','RecordId','Timestamp','uint8_t','uint16_t','uint32_t','uint64_t',
              'rank_unique_ptr','OriginIndex','EpOffMeta','CacheOffMeta','CompressSpRangeEntry',
              'StartpointBucket_Simple','StartpointBucket_SimpleSkip','StartpointBucket_FirstBlock_Simple',
              'StartpointBucket_FirstBlock_SimpleSkip','StartpointBucket_FirstBlockTail',
              'StartpointBucket_MidTailCache','StartpointBucket_Agg','StartpointBucket_AggLast',
              'DenseBitvectorAdapter','SparseBitvectorAdapter','BitVector','SparseBitvector']
    if any(not isinstance(sizes.get(k),int) or sizes[k]<=0 for k in required):
        raise ValueError('missing or invalid ABI sizes')
    if any(sizes[k]!=v for k,v in [('RecordId',4),('Timestamp',4),('uint8_t',1),
              ('uint16_t',2),('uint32_t',4),('uint64_t',8),('CompressSpRangeEntry',8)]):
        raise ValueError('current count/layout logic requires the standard 32-bit index types')
    return sizes


def blank():return dict.fromkeys(CATEGORIES,0)


def add_rank(m,counts,widths,z,force_sparse_empty=True):
    # Boundary and mid-tail loops frequently account for just one rank.
    # Integer arithmetic is identical to the vector formula, without allocating
    # several one-element arrays for every bucket.
    if isinstance(counts, (list, tuple)) and len(counts)==1 and np.ndim(widths)==0:
        count=int(counts[0]);words=(int(widths)+63)//64
        dense=(z['BitVector']+words*z['uint64_t']+(words+1)*z['uint32_t']
               <=3*(z['SparseBitvector']+count*z['uint32_t']))
        if force_sparse_empty and count==0:dense=False
        m['objects']+=z['DenseBitvectorAdapter'] if dense else z['SparseBitvectorAdapter']
        if dense:
            m['dense_bits']+=words*z['uint64_t']
            m['dense_rank_lut']+=(words+1)*z['uint32_t']
        else:m['sparse_positions']+=count*z['uint32_t']
        return
    counts=np.atleast_1d(np.asarray(counts,dtype=np.int64))
    words=np.broadcast_to((np.asarray(widths,dtype=np.int64)+63)//64,counts.shape)
    dense=(z['BitVector']+words*z['uint64_t']+(words+1)*z['uint32_t']
           <=3*(z['SparseBitvector']+counts*z['uint32_t']))
    if force_sparse_empty:dense&=counts>0
    nd=int(np.count_nonzero(dense))
    m['objects']+=nd*z['DenseBitvectorAdapter']+(len(counts)-nd)*z['SparseBitvectorAdapter']
    m['dense_bits']+=int(words[dense].sum())*z['uint64_t']
    m['dense_rank_lut']+=int((words[dense]+1).sum())*z['uint32_t']
    m['sparse_positions']+=int(counts[~dense].sum())*z['uint32_t']


class StructuredMemory:
    def __init__(self,starts,ends,sizes):
        started=time.perf_counter()
        self.timing=dict(endpoint_preprocessing_seconds=0.,width_memory_seconds=0.,
                         aggregate_memory_seconds=0.,mid_memory_seconds=0.,
                         width_memory_count=0,candidate_memory_count=0)
        self.z=sizes;self.n=len(starts);self.maximum=int(ends.max());self.max_start=int(starts[-1])
        # For each distinct endpoint e, the smallest start is sufficient to tell
        # which aggregate buckets contain at least one record ending at e.
        order=np.argsort(ends,kind='stable')
        ordered=ends[order]
        boundaries=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
        self.ends=ordered[boundaries].copy()
        del ordered
        self.min_starts=np.minimum.reduceat(starts[order],boundaries)
        self.timing['endpoint_preprocessing_seconds']=time.perf_counter()-started

    def lower_bound(self,w,a,distinct_starts):
        z=self.z;B=self.maximum//w+1;S=self.max_start//w+1;A=self.max_start//(w*a)+1
        # Minimum three start-side pointer directories (unsplit case).
        # One rank adapter per endpoint slot, including empty slots.
        min_rank=min(z['DenseBitvectorAdapter'],z['SparseBitvectorAdapter'])
        min_boundary=min(z[k] for k in ['StartpointBucket_Simple','StartpointBucket_SimpleSkip',
                        'StartpointBucket_FirstBlock_Simple','StartpointBucket_FirstBlock_SimpleSkip',
                        'StartpointBucket_FirstBlockTail'])
        return (z['OriginIndex']+2*self.n*z['RecordId']+
                S*(z['Timestamp']+z['uint8_t']+3*z['pointer'])+
                B*(z['rank_unique_ptr']+z['EpOffMeta']+z['uint32_t']+min_rank)+
                max(0,A-1)*z['pointer']+distinct_starts*z['uint32_t']+
                ((distinct_starts+w-1)//w)*(min_boundary+min_rank))

    def prepare_width(self,starts,ends,w,stats):
        if 'structured_base' in stats:return
        started=time.perf_counter()
        z=self.z;m=blank();B=self.maximum//w+1;S=self.max_start//w+1
        m['objects']=z['OriginIndex']
        m['directories']=S*(z['Timestamp']+z['uint8_t']+(4 if stats['split'] else 3)*z['pointer'])
        m['directories']+=B*(z['rank_unique_ptr']+z['EpOffMeta'])
        ep_counts=np.bincount(self.ends//w,minlength=B)
        add_rank(m,ep_counts,w,z)
        m['offset_values']+=len(self.ends)*z['uint32_t']
        m['offset_sentinels']+=B*z['uint32_t']
        del ep_counts
        for inf,summary in zip(stats['info'],stats['selected']):
            l,r=inf['left'],inf['right'];s,e=starts[l:r],ends[l:r]
            upper=(inf['bucket']+1)*w
            groups=inf['groups'];thresholds=inf['thresholds']
            if groups:
                kind=('StartpointBucket_FirstBlock_' if stats['split'] else 'StartpointBucket_')+('SimpleSkip' if summary else 'Simple')
                m['objects']+=z[kind];add_rank(m,[groups],w,z)
                m['offset_values']+=groups*z['uint32_t'];m['offset_sentinels']+=z['uint32_t']
                if summary:
                    add_rank(m,[thresholds],w,z,force_sparse_empty=False)
                    m['summary_entries']+=inf['summary_entries']*z['CompressSpRangeEntry']
                    m['offset_values']+=thresholds*z['uint32_t'];m['offset_sentinels']+=z['uint32_t']
                    m['group_counters']+=(thresholds+(0 if stats['split'] else groups))*z['uint32_t']
            if stats['split']:
                tail=s[e>=upper]
                tail_groups=0 if not len(tail) else int(np.count_nonzero(tail[1:]!=tail[:-1]))+1
                if tail_groups:
                    m['objects']+=z['StartpointBucket_FirstBlockTail'];add_rank(m,[tail_groups],w,z)
                    m['offset_values']+=tail_groups*z['uint32_t'];m['offset_sentinels']+=z['uint32_t']
        m['binary_endpoints']=stats['binary_bytes']
        stats['structured_base']=m
        self.timing['width_memory_seconds']+=time.perf_counter()-started
        self.timing['width_memory_count']+=1

    def estimate(self,starts,ends,w,a,stats,id_bytes):
        self.prepare_width(starts,ends,w,stats)
        started=time.perf_counter()
        z=self.z;m=stats['structured_base'].copy();g=w*a;A=self.max_start//g+1
        m['ids']=id_bytes;m['directories']+=max(0,A-1)*z['pointer']
        # Union of aggregate-membership ranges, at distinct-endpoint granularity.
        end_group=self.ends//g
        lo=self.min_starts//g+1;hi=np.minimum(A,end_group);valid=lo<=hi
        delta=np.bincount(lo[valid],minlength=A+2)-np.bincount(hi[valid]+1,minlength=A+2)
        active=np.cumsum(delta)[1:A+1]>0
        del delta,hi,valid
        mask=(lo<=end_group)&(end_group>=1)&(end_group<A)
        ordinary_counts=np.bincount(end_group[mask],minlength=A+1)[1:A]
        counts=ordinary_counts[active[:-1]]
        m['objects']+=len(counts)*z['StartpointBucket_Agg'];add_rank(m,counts,g,z)
        m['offset_sentinels']+=len(counts)*z['uint32_t'];m['offset_values']+=int(counts.sum())*z['uint32_t']
        if active[-1]:
            last=(self.ends>=A*g)&(self.min_starts<A*g)
            count=int(np.count_nonzero(last));dense_width=int(self.ends[last][-1])-A*g+1
            m['objects']+=z['StartpointBucket_AggLast'];add_rank(m,[count],dense_width,z)
            m['offset_sentinels']+=z['uint32_t'];m['offset_values']+=count*z['uint32_t']
        del lo,end_group,mask,ordinary_counts,counts,active
        self.timing['aggregate_memory_seconds']+=time.perf_counter()-started
        started=time.perf_counter()
        # Middle buckets index each following block separately; long tails only
        # contribute IDs, not additional rank positions.
        if a>1:
            for inf in stats['info']:
                b=inf['bucket'];blocks=a-1-b%a;upper=(b+1)*w
                if not blocks or inf['maximum']<upper:continue
                e=ends[inf['left']:inf['right']]
                positions=np.unique(e[(e>=upper)&(e<(b//a+1)*g)])
                counts=np.bincount((positions-upper)//w,minlength=blocks)
                m['objects']+=z['StartpointBucket_MidTailCache']
                m['directories']+=blocks*(z['rank_unique_ptr']+z['CacheOffMeta'])
                m['offset_sentinels']+=blocks*z['uint32_t'];m['offset_values']+=len(positions)*z['uint32_t']
                add_rank(m,counts,w,z)
        self.timing['mid_memory_seconds']+=time.perf_counter()-started
        self.timing['candidate_memory_count']+=1
        return m
