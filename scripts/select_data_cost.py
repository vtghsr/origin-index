#!/usr/bin/env python3
"""Data-only parameter selection. No query file, query execution or index construction."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from structured_memory import StructuredMemory, load_layout


class QueryDistribution:
    """Replace mass(lo,hi) to implement another distribution of integer q.end.
    Intervals are half-open. The extent and legal query support belong here.
    """
    def mass(self, lo, hi):
        raise NotImplementedError


class UniformQueries(QueryDistribution):
    def __init__(self, minimum, maximum, extent):
        self.lo = minimum + extent
        self.hi = maximum + 1
        if self.lo >= self.hi:
            raise ValueError('query extent exceeds observed span')

    def mass(self, lo, hi):
        # Most bucket probes have scalar bounds. Avoid three NumPy ufunc
        # dispatches per probe; retain the array path and accumulation order.
        if isinstance(lo, (int, np.integer)) and isinstance(hi, (int, np.integer)):
            return max(0, min(int(hi), self.hi)-max(int(lo), self.lo))/(self.hi-self.lo)
        return np.maximum(0, np.minimum(hi, self.hi)-np.maximum(lo, self.lo))/(self.hi-self.lo)


DEFAULT_COSTS = dict(visit=4.0, rank=8.0, compare=1.0, summary_entry=1.0,
                     emit=2.0, slot=0.25)


def json_scalar(value):
    """Convert NumPy report scalars without turning numbers/bools into strings."""
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def select_layout(entries, thresholds, groups, records, bucket_budget, total_budget):
    sizes = entries*8 + (2*thresholds+1)*4
    eligible = ((records > 0) & (np.maximum(groups, thresholds)*10 <= records)
                & (entries <= 2**32-1) & (sizes <= bucket_budget))
    selected = np.zeros(len(entries), dtype=bool)
    remaining = total_budget
    eligible_ids = np.flatnonzero(eligible)
    for b in eligible_ids[np.argsort(sizes[eligible_ids], kind='stable')]:
        if eligible[b] and sizes[b] <= remaining:
            selected[b] = True
            remaining -= int(sizes[b])
    return selected, sizes


def width_stats(starts, ends, width, distribution, bucket_budget, total_budget, memory_model=None, defer_memory=False):
    bucket = starts//width
    boundaries = np.r_[0, np.flatnonzero(np.diff(bucket))+1, len(starts)]
    ids = bucket[boundaries[:-1]]
    first = ends < (bucket+1)*width
    split = bool(np.count_nonzero(~first)/len(starts) >= .20)
    estimates=[]
    info=[]
    for b,l,r in zip(ids,boundaries[:-1],boundaries[1:]):
        s,e=starts[l:r],ends[l:r]
        upper=int((b+1)*width)
        maximum=int(e.max())
        mask=e<upper if split else np.ones(len(e),dtype=bool)
        ss,ee=s[mask],e[mask]
        thresholds=np.unique(ee[ee<upper])
        pos=np.r_[0,np.flatnonzero(np.diff(ss))+1,len(ss)] if len(ss) else np.array([0])
        gs=ss[pos[:-1]]
        maxima=np.maximum.reduceat(ee,pos[:-1]) if len(ss) else np.array([],dtype=np.int64)
        counts=np.diff(pos)
        entries=int(np.sum(np.searchsorted(thresholds,maxima)-np.searchsorted(thresholds,gs)))
        estimates.append((entries,len(thresholds),len(gs),len(ss)))
        # Group survival is a descriptor proxy. Summary fast paths can merge groups;
        # therefore this is NOT an exact expected descriptor count.
        survival=float(np.sum(distribution.mass(gs,np.minimum(maxima,upper))))
        comparisons=float(np.sum(distribution.mass(gs,min(maximum,upper))*np.log2(counts+1)))
        active=float(distribution.mass(int(s.min()),min(maximum,upper)))
        tail_start=int(s[e>=upper].min()) if np.any(e>=upper) else upper
        tail_probability=float(distribution.mass(tail_start,upper)) if split else 0.
        info.append(dict(bucket=int(b),records=r-l,maximum=maximum,active=active,
                         group_ranges=survival,comparisons=comparisons,
                         tail_probability=tail_probability,groups=len(gs),left=int(l),right=int(r),
                         thresholds=len(thresholds),summary_entries=entries))
    est=np.asarray(estimates,dtype=np.int64)
    selected,sizes=select_layout(est[:,0],est[:,1],est[:,2],est[:,3],bucket_budget,total_budget)
    # Simple uses 16-bit endpoints only when the actual maximum offset fits.
    binary_bytes=sum(int(est[i,3])*(2 if not split and inf['maximum']-inf['bucket']*width<=65535 else 4)
                     for i,inf in enumerate(info) if not selected[i])
    result=dict(bucket=bucket,first=first,split=split,info=info,selected=selected,
                summary_bytes=int(sizes[selected].sum()),binary_bytes=binary_bytes,
                summary_count=int(selected.sum()),binary_count=int(np.count_nonzero((est[:,3]>0)&~selected)),
                group_count=int(est[:,2].sum()))
    if memory_model is not None:
        if not defer_memory:
            memory_model.prepare_width(starts,ends,width,result)
        result['_memory_model']=memory_model
    return result


def evaluate(starts,ends,width,alpha,stats,dist,costs,metadata_factor):
    g=width*alpha
    A=int(starts[-1]//g)+1
    sb=stats['bucket']
    agg_copies=int(np.sum(np.minimum(A,ends//g)-starts//g,dtype=np.int64))
    mid_mask=(sb%alpha != alpha-1)&~stats['first']
    mid_copies=int(np.count_nonzero(mid_mask))
    id_bytes=4*(2*len(starts)+agg_copies+mid_copies)
    rank=2.;visits=1.;ranges=1.;comparisons=0.;entries=0.;slots=0.
    for inf,summary in zip(stats['info'],stats['selected']):
        b=inf['bucket'];p=inf['active']
        visits+=p;rank+=p*(2 if summary else 1)
        ranges+=inf['group_ranges'];comparisons+=0 if summary else inf['comparisons']
        entries+=inf['group_ranges'] if summary else 0
        if stats['split']:
            rank+=inf['tail_probability'];visits+=inf['tail_probability'];ranges+=inf['tail_probability']
        # Each preceding start bucket in the same aggregate group is probed.
        hi=(b//alpha+1)*g
        # Empty start-side directory slots are counted below as well.
        if b%alpha != alpha-1:
            p=float(dist.mass((b+1)*width,min(hi,inf['maximum'])))
            visits+=p;rank+=p;ranges+=p
    # The query loop also probes empty directory slots before its boundary bucket.
    for lo in range(0,int(starts[-1]//width)+1,100000):
        ii=np.arange(lo,min(lo+100000,int(starts[-1]//width)+1),dtype=np.int64)
        slots+=float(np.sum(dist.mass((ii+1)*width,(ii//alpha+1)*g)))
    # Prefix maximum is enough to model whether the aggregate suffix is nonempty.
    ag=starts//g
    boundaries=np.r_[0,np.flatnonzero(np.diff(ag))+1,len(starts)]
    maxima=np.maximum.accumulate(np.maximum.reduceat(ends,boundaries[:-1]))
    groups=ag[boundaries[:-1]]
    for i,(b,mx) in enumerate(zip(groups,maxima)):
        lo=int((b+1)*g)
        hi=int((groups[i+1]+1)*g) if i+1<len(groups) else int(ends.max())+1
        # All covered aggregate cells share this prefix maximum, including empty cells.
        p=float(dist.mass(lo,min(hi,int(mx))))
        visits+=p;rank+=p;ranges+=p
    operations=dict(visit=visits,rank=rank,compare=comparisons,summary_entry=entries,emit=ranges,slot=slots)
    score=sum(costs[k]*v for k,v in operations.items())
    # Explicitly approximate remaining metadata; no claim of an exact budget guarantee.
    # Per-slot conservative object allowance plus payload allowance proportional to IDs.
    B=int(ends.max()//width)+1;S=int(starts[-1]//width)+1
    directory_est=400+80*B+32*S+16*A
    objects_est=len(stats['info'])*(800+alpha*96)+A*192
    variable_est=math.ceil(metadata_factor*id_bytes)+stats['group_count']*16
    other=directory_est+objects_est+variable_est
    extra={}
    if '_memory_model' in stats:
        detail=stats['_memory_model'].estimate(starts,ends,width,alpha,stats,id_bytes)
        other=sum(detail.values())-id_bytes-stats['summary_bytes']-stats['binary_bytes']
        extra=dict(memory_model='structured',memory_breakdown=detail)
    return dict(w=width,a=alpha,score=score,split=stats['split'],summary_buckets=stats['summary_count'],
                binary_buckets=stats['binary_count'],mid_copies=mid_copies,agg_copies=agg_copies,
                id_bytes=id_bytes,summary_bytes=stats['summary_bytes'],binary_endpoint_bytes=stats['binary_bytes'],
                other_metadata_estimate=other,index_bytes_estimate=id_bytes+stats['summary_bytes']+stats['binary_bytes']+other,
                **{'expected_'+k:v for k,v in operations.items()},**extra)


def length_widths(total_length, records, span):
    """ceil(lambda * 2**t), t=-3,-2,...; integer arithmetic avoids rounding drift.

    Keep widths in [1, span], deduplicate, and include span as an upper endpoint.
    For all-stabbing data (lambda=0), use a unit reference length.
    """
    if records <= 0 or total_length < 0 or span < 0:
        raise ValueError('invalid length statistics')
    if span == 0:
        return []
    numerator=total_length if total_length else records
    widths={span}
    exponent=-3
    while True:
        num=numerator*(1 << max(0,exponent))
        den=records*(1 << max(0,-exponent))
        w=max(1,(num+den-1)//den)
        if w>span:
            break
        widths.add(w)
        exponent+=1
    return sorted(widths)


def memory_lower_bound(records, maximum, max_start, width, alpha, metadata_factor, distinct_starts=1):
    """Lower bound on THIS estimator, not a guarantee about actual index bytes.

    Omit all nonnegative copies, summaries, endpoints and group metadata.
    Each width-w bucket holds at most w distinct integer start values. This permits pruning before scanning the data per width.
    """
    base_ids=8*records
    B=maximum//width+1; S=max_start//width+1; A=max_start//(width*alpha)+1
    populated_lower=(distinct_starts+width-1)//width
    return (base_ids+400+80*B+32*S+208*A+math.ceil(metadata_factor*base_ids)
            +populated_lower*(800+96*alpha))


def positive_int(s):
    n=int(s)
    if n<=0:raise argparse.ArgumentTypeError('must be positive')
    return n


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--budget-mib',type=float,required=True)
    p.add_argument('--extent-pct',type=float,default=.1)
    p.add_argument('--widths',type=positive_int,nargs='+',help='explicit widths; still subject to 2*w*a <= observed span')
    p.add_argument('--alphas',type=positive_int,nargs='+',default=list(range(1,17)))
    p.add_argument('--summary-bucket-mib',type=float,default=64)
    p.add_argument('--summary-total-mib',type=float,default=256)
    p.add_argument('--metadata-factor',type=float,default=.15)
    p.add_argument('--layout-json',type=Path,help='enable structural memory accounting with exported ABI sizes')
    p.add_argument('--costs',type=Path,help='JSON overrides for approximate operation weights')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    for name in ['budget_mib','summary_bucket_mib','summary_total_mib','metadata_factor','extent_pct']:
        v=getattr(args,name)
        if not math.isfinite(v) or v<0:p.error(name+' must be finite and nonnegative')
    if args.budget_mib==0 or args.extent_pct>100:p.error('invalid budget or extent')
    if any(a>255 for a in args.alphas):p.error('current index requires a <= 255')
    costs=DEFAULT_COSTS.copy()
    if args.costs:
        overrides=json.loads(args.costs.read_text())
        if set(overrides)-set(costs):p.error('unknown cost coefficient')
        costs.update(overrides)
    if any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in costs.values()):p.error('invalid costs')
    if args.output.resolve()==args.data.resolve() or args.output.with_suffix('.csv').resolve()==args.data.resolve():p.error('output must not overwrite data')
    if args.output.suffix.lower()!='.json':p.error('--output must end with .json')
    data=np.loadtxt(args.data,dtype=np.int64,ndmin=2)
    if data.shape[1]!=2 or not len(data) or np.any(data<0) or np.any(data[:,0]>data[:,1]) or data.max()>=2**31-1:p.error('expected nonempty nonnegative int32 start/end data')
    if len(data)>2**31-1:p.error('record IDs exceed int32')
    order=np.lexsort((data[:,1],data[:,0]));data=data[order];del order
    starts,ends=data[:,0],data[:,1]
    memory_model=StructuredMemory(starts,ends,load_layout(args.layout_json)) if args.layout_json else None
    minimum,maximum=int(starts[0]),int(ends.max());span=maximum-minimum
    extent=int(math.floor(span*args.extent_pct/100+.5));dist=UniformQueries(minimum,maximum,extent)
    total_length=int(np.sum(ends-starts,dtype=np.int64))
    mean_length=total_length/len(starts)
    widths=sorted(set(args.widths)) if args.widths else length_widths(total_length,len(starts),span)
    alphas=sorted(set(args.alphas))
    budget_bytes=args.budget_mib*2**20
    distinct_starts=int(np.count_nonzero(starts[1:]!=starts[:-1]))+1
    results=[];pruned=[]
    print('mean interval length:',mean_length,flush=True)
    print('width grid:',len(widths),'candidates, min',widths[0] if widths else None,
          'max',widths[-1] if widths else None,'; aggregate width limit:',span//2,flush=True)
    for w in widths:
        viable=[]
        for a in alphas:
            if 2*w*a>span:
                pruned.append(dict(w=w,a=a,reason='aggregate_window_exceeds_half_span'))
                continue
            if (maximum//w+1)*w>2**31-1 or (maximum//(w*a)+1)*(w*a)>2**31-1:
                pruned.append(dict(w=w,a=a,reason='coordinate_overflow'))
                continue
            lower=(memory_model.lower_bound(w,a,distinct_starts) if memory_model is not None else
                   memory_lower_bound(len(starts),maximum,int(starts[-1]),w,a,args.metadata_factor,distinct_starts))
            if lower>budget_bytes:
                pruned.append(dict(w=w,a=a,reason='estimated_memory_lower_bound',lower_bound_bytes=lower))
                continue
            viable.append(a)
        if not viable:
            print('skipped width',w,'(aggregate width limit, budget lower bound or coordinate overflow)',flush=True)
            continue
        stats=width_stats(starts,ends,w,dist,int(args.summary_bucket_mib*2**20),int(args.summary_total_mib*2**20),memory_model=memory_model)
        for a in viable:
            r=evaluate(starts,ends,w,a,stats,dist,costs,args.metadata_factor)
            r['estimated_feasible']=r['index_bytes_estimate']<=budget_bytes
            results.append(r)
        print('estimated width',w,flush=True)
    feasible=sorted((r for r in results if r['estimated_feasible']),key=lambda r:(r['score'],r['index_bytes_estimate'],r['w'],r['a']))
    evaluated_widths=sorted({r['w'] for r in results})
    warnings=[]
    if feasible and evaluated_widths[0]>1 and feasible[0]['w']==evaluated_widths[0]:
        warnings.append('Selected width is the smallest evaluated width; inspect the grid boundary and budget pruning.')
    if span<2:warnings.append('No positive integer w,a satisfy 2*w*a <= observed span.')
    if minimum!=0:warnings.append('Coordinates are not normalized; the half-span rule is a search restriction, not a count of populated aggregate windows.')
    search=dict(distinct_starts=distinct_starts,mode='explicit' if args.widths else 'mean_length_doubling',widths=widths,alphas=alphas,
                mean_interval_length=mean_length,total_interval_length=total_length,
                zero_length_fallback=total_length==0 and not args.widths,
                aggregate_width_limit=span//2,aggregate_width_constraint='2*w*a <= observed_span',
                evaluated_widths=evaluated_widths,pruned_candidates=pruned,warnings=warnings)
    report=dict(schema_version=5,memory_model='structured' if memory_model else 'legacy_heuristic',
                layout_json=str(args.layout_json.resolve()) if args.layout_json else None,search=search,data=str(args.data.resolve()),records=len(data),bounds=[minimum,maximum],extent=extent,
                distribution='uniform_integer_query_start',costs=costs,budget_bytes=int(args.budget_mib*2**20),
                metadata_factor=args.metadata_factor,summary_bucket_bytes=int(args.summary_bucket_mib*2**20),
                summary_total_bytes=int(args.summary_total_mib*2**20),selected=feasible[0] if feasible else None,candidates=results,
                limitations=['The mean-length grid and half-span constraint restrict the search; they do not guarantee the global optimum.',
                'Score is relative operation cost, not seconds or QPS.',
                'ID copies and summary table bytes are exact for the current static adaptive layout.',
                ('Structural accounting assumes current constructors, rank rule, and capacity=size/exact reserve; excludes allocator and RSS.' if memory_model else
                 'Other metadata is heuristic; estimated feasibility does not guarantee memory or RSS.'),
                'Summary merging/fast paths and cache effects are approximated; query files are never read.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,default=json_scalar)+'\n')
    with args.output.with_suffix('.csv').open('w',newline='') as f:
        if results:
            writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    for warning in warnings:print('warning:',warning,flush=True)
    print('selected:',json.dumps(report['selected'],default=json_scalar))
    if not feasible:raise SystemExit(2)

if __name__=='__main__':main()
