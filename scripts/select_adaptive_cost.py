#!/usr/bin/env python3
"""Data-only adaptive search; imports the unchanged cost/layout model.

No query execution. Heuristic stops are reported separately from model bounds.
Use --search-mode exhaustive --widths ... for a complete-grid comparison.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
from structured_memory import StructuredMemory, load_layout
from select_data_cost import (DEFAULT_COSTS, UniformQueries, positive_int,
    width_stats, evaluate, memory_lower_bound, json_scalar)


def candidate_key(row):
    return (row['score'],row['index_bytes_estimate'],row['w'],row['a'])


def boundary_cost_lower_bound(stats,costs):
    # Fixed baseline + endpoint comparisons/summary entries are independent of a.
    # Omit other nonnegative contributions; do NOT extrapolate to other widths.
    value=costs['visit']+2*costs['rank']+costs['emit']
    for inf,summary in zip(stats['info'],stats['selected']):
        value += (costs['summary_entry']*inf['group_ranges'] if summary
                  else costs['compare']*inf['comparisons'])
    return float(value)


def width_grid(seed,maximum):
    if maximum<1:return []
    seed=min(maximum,max(1,seed)); widths={seed,maximum}
    w=seed
    while w>1:
        w=(w+1)//2; widths.add(w)
    w=seed
    while w<maximum:
        w=min(maximum,w*2); widths.add(w)
    return sorted(widths)


class DataEvaluator:
    def __init__(self,starts,ends,dist,costs,args):
        self.starts=starts;self.ends=ends;self.dist=dist;self.costs=costs;self.args=args
        self.maximum=int(ends.max());self.max_start=int(starts[-1])
        self.span=self.maximum-int(starts[0]);self.budget=args.budget_mib*2**20
        self.distinct=int(np.count_nonzero(starts[1:]!=starts[:-1]))+1
        layout_path=getattr(args,'layout_json',None)
        self.memory_model=StructuredMemory(starts,ends,load_layout(layout_path)) if layout_path else None
        self.alphas=sorted(set(args.alphas));self.rows=[];self.pruned=[]
        self.attempts={};self.best=None;self.stats_count=0
        self.stats_seconds=0.;self.candidate_seconds=0.

    def memory_bound(self,w,a):
        if self.memory_model is not None:return self.memory_model.lower_bound(w,a,self.distinct)
        return memory_lower_bound(len(self.starts),self.maximum,self.max_start,w,a,
                                  self.args.metadata_factor,self.distinct)

    def all_memory_bounds_fail(self,w):
        # Includes ALL configured alphas, even ones excluded at this width by wa.
        # Each lower bound is nondecreasing as w decreases, so a downward stop
        # is safe within the existing (heuristic) memory model.
        return all(self.memory_bound(w,a)>self.budget for a in self.alphas)

    def build_width_stats(self,w):
        return width_stats(self.starts,self.ends,w,self.dist,
                int(self.args.summary_bucket_mib*2**20),int(self.args.summary_total_mib*2**20),
                memory_model=self.memory_model,defer_memory=True)

    def cost_bound(self,stats):
        return boundary_cost_lower_bound(stats,self.costs)

    def evaluate_candidate(self,w,a,stats):
        return evaluate(self.starts,self.ends,w,a,stats,self.dist,self.costs,self.args.metadata_factor)

    def __call__(self,w):
        if w in self.attempts:return self.attempts[w]
        before=time.perf_counter();local=[];viable=[]
        for a in self.alphas:
            reason=None;extra={}
            if 2*w*a>self.span:reason='aggregate_window_exceeds_half_span'
            elif (self.maximum//w+1)*w>2**31-1 or (self.maximum//(w*a)+1)*(w*a)>2**31-1:
                reason='coordinate_overflow'
            else:
                lower=self.memory_bound(w,a)
                if lower>self.budget:
                    reason='estimated_memory_lower_bound';extra['lower_bound_bytes']=lower
            if reason:self.pruned.append(dict(w=w,a=a,reason=reason,heuristic=False,**extra))
            else:viable.append(a)
        lower_cost=None
        if viable:
            start=time.perf_counter()
            stats=self.build_width_stats(w)
            self.stats_seconds+=time.perf_counter()-start;self.stats_count+=1
            lower_cost=self.cost_bound(stats)
            # Exhaustive mode keeps every feasible-under-memory-bound candidate's score.
            cutoff=(self.args.search_mode=='adaptive' and self.best is not None and
                    lower_cost>self.best['score']+1e-10*max(1.,abs(self.best['score'])))
            if cutoff:
                for a in viable:self.pruned.append(dict(w=w,a=a,reason='cost_lower_bound',
                        heuristic=False,lower_bound_score=lower_cost,incumbent_score=self.best['score']))
            else:
                for i,a in enumerate(viable):
                    start=time.perf_counter()
                    row=self.evaluate_candidate(w,a,stats)
                    self.candidate_seconds+=time.perf_counter()-start
                    row['estimated_feasible']=bool(row['index_bytes_estimate']<=self.budget)
                    self.rows.append(row);local.append(row)
                    if row['estimated_feasible']:
                        if self.best is None or candidate_key(row)<candidate_key(self.best):self.best=row
                        if self.args.search_mode=='adaptive' and self.args.alpha_policy=='first-feasible':
                            for rest in viable[i+1:]:self.pruned.append(dict(w=w,a=rest,
                                reason='first_feasible_alpha',heuristic=True,first_feasible_alpha=a))
                            break
            # Do not retain O(N) arrays for multiple widths.
            del stats
        local_best=min((r for r in local if r['estimated_feasible']),key=candidate_key,default=None)
        result=dict(w=w,best=local_best,cost_lower_bound=lower_cost,
                    all_memory_bounds_fail=self.all_memory_bounds_fail(w),
                    elapsed_seconds=time.perf_counter()-before)
        self.attempts[w]=result
        print('evaluated width',w,'local best',None if local_best is None else
              (local_best['a'],round(local_best['score'],6)),flush=True)
        return result


def adaptive_width_search(evaluator,seed,maximum,max_evals=24,patience=2,refine_rounds=2):
    """Alternating dyadic expansion with one farther audit after a stale streak.

    Trend stops/finite effort are heuristic. A memory-bound downward stop is
    model-safe. An injected evaluator makes the search independently testable.
    """
    events=[];visited=set();best=None
    if maximum<1:return dict(events=[dict(reason='empty_search_domain',heuristic=False)],widths=[])
    seed=min(maximum,max(1,seed))
    def probe(w,phase):
        nonlocal best
        if w not in visited:
            if len(visited)>=max_evals:return None
            visited.add(w)
        result=evaluator(w)
        row=result['best']
        improved=row is not None and (best is None or candidate_key(row)<candidate_key(best))
        if improved:best=row
        events.append(dict(w=w,phase=phase,improved=improved,
                           local_score=None if row is None else row['score']))
        return result,improved
    initial=probe(seed,'seed')
    states={-1:dict(w=seed,stale=0,audit=False,active=seed>1),
             1:dict(w=seed,stale=0,audit=False,active=seed<maximum)}
    if initial[0]['all_memory_bounds_fail']:
        states[-1]['active']=False
        events.append(dict(direction='down',reason='all_alpha_memory_lower_bounds',heuristic=False))
    while any(s['active'] for s in states.values()) and len(visited)<max_evals:
        for direction,state in states.items():
            if not state['active'] or len(visited)>=max_evals:continue
            factor=4 if state['audit'] else 2
            w=max(1,(state['w']+factor-1)//factor) if direction<0 else min(maximum,state['w']*factor)
            if w==state['w']:
                state['active']=False;continue
            result=probe(w,'audit_down' if direction<0 and state['audit'] else
                         'audit_up' if state['audit'] else 'down' if direction<0 else 'up')
            if result is None:break
            info,improved=result;state['w']=w
            if direction<0 and info['all_memory_bounds_fail']:
                state['active']=False
                events.append(dict(w=w,direction='down',reason='all_alpha_memory_lower_bounds',heuristic=False))
            elif state['audit']:
                if improved:state['stale']=0;state['audit']=False
                else:
                    state['active']=False
                    events.append(dict(w=w,direction='down' if direction<0 else 'up',
                                       reason='trend_stop_after_audit',heuristic=True))
            elif best is not None:
                state['stale']=0 if improved else state['stale']+1
                if state['stale']>=patience:state['audit']=True
            if w in (1,maximum):state['active']=False
    # Refine both adjacent gaps around the current best, including gaps left by audits.
    for _ in range(refine_rounds):
        if best is None or len(visited)>=max_evals:break
        w=best['w'];lower=max((x for x in visited if x<w),default=None)
        upper=min((x for x in visited if x>w),default=None)
        todo=[]
        for left,right in [(lower,w),(w,upper)]:
            if left is not None and right is not None and right-left>1:
                mid=max(left+1,min(right-1,math.isqrt(left*right)))
                if mid not in visited:todo.append(mid)
        if not todo:break
        for w in todo:
            if probe(w,'refine') is None:break
    if len(visited)>=max_evals:
        events.append(dict(reason='width_evaluation_limit',heuristic=True,limit=max_evals))
    return dict(events=events,widths=sorted(visited))


def main():
    started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget-mib',type=float,required=True);p.add_argument('--extent-pct',type=float,default=.1)
    p.add_argument('--widths',type=positive_int,nargs='+',help='evaluate every specified width; no width-trend stop')
    p.add_argument('--alphas',type=positive_int,nargs='+',default=list(range(1,17)))
    p.add_argument('--search-mode',choices=['adaptive','exhaustive'],default='adaptive')
    p.add_argument('--alpha-policy',choices=['first-feasible','all'],default='first-feasible',
                   help='adaptive only; exhaustive always evaluates all alphas')
    p.add_argument('--max-width-evals',type=positive_int,default=24,help='automatic adaptive search only')
    p.add_argument('--patience',type=positive_int,default=2)
    p.add_argument('--refine-rounds',type=int,default=2)
    p.add_argument('--summary-bucket-mib',type=float,default=64)
    p.add_argument('--summary-total-mib',type=float,default=256)
    p.add_argument('--layout-json',type=Path,help='structural memory model using exported ABI sizes; ignores metadata-factor')
    p.add_argument('--metadata-factor',type=float,default=.15);p.add_argument('--costs',type=Path)
    args=p.parse_args()
    for name in ['budget_mib','extent_pct','summary_bucket_mib','summary_total_mib','metadata_factor']:
        value=getattr(args,name)
        if not math.isfinite(value) or value<0:p.error(name+' must be finite and nonnegative')
    if not args.budget_mib or args.extent_pct>100 or args.refine_rounds<0:p.error('invalid budget, extent or refinement count')
    if any(a>255 for a in args.alphas):p.error('a must be <= 255')
    if args.output.suffix.lower()!='.json':p.error('--output must end with .json')
    if args.data.resolve() in [args.output.resolve(),args.output.with_suffix('.csv').resolve()]:p.error('output must not overwrite data')
    costs=DEFAULT_COSTS.copy()
    if args.costs:
        overrides=json.loads(args.costs.read_text())
        if not isinstance(overrides,dict) or set(overrides)-set(costs):p.error('invalid cost keys')
        costs.update(overrides)
    if any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in costs.values()):p.error('invalid cost values')
    data=np.loadtxt(args.data,dtype=np.int64,ndmin=2)
    if not len(data) or data.shape[1]!=2 or np.any(data<0) or np.any(data[:,0]>data[:,1]) or data.max()>=2**31-1 or len(data)>2**31-1:
        p.error('expected nonempty nonnegative int32 start/end data')
    order=np.lexsort((data[:,1],data[:,0]));data=data[order];del order
    starts,ends=data[:,0],data[:,1];minimum=int(starts[0]);maximum=int(ends.max());span=maximum-minimum
    length_sum=int(np.sum(ends-starts,dtype=np.int64));mean=length_sum/len(data)
    seed=max(1,(length_sum+8*len(data)-1)//(8*len(data)))
    max_width=span//(2*min(args.alphas))
    extent=int(math.floor(span*args.extent_pct/100+.5))
    evaluator=DataEvaluator(starts,ends,UniformQueries(minimum,maximum,extent),costs,args)
    preprocessing_seconds=time.perf_counter()-started
    if args.widths or args.search_mode=='exhaustive':
        widths=sorted(set(args.widths)) if args.widths else width_grid(seed,max_width)
        trace=dict(widths=widths,events=[])
        for w in widths:evaluator(w)
    else:
        trace=adaptive_width_search(evaluator,seed,max_width,args.max_width_evals,args.patience,args.refine_rounds)
    warnings=[]
    if args.search_mode=='adaptive':warnings.append('Adaptive search uses heuristic stops; it does not guarantee the grid/global optimum.')
    if evaluator.best is None:warnings.append('No estimated feasible configuration found in the searched candidates; this is not proof none exists elsewhere.')
    if minimum!=0:warnings.append('Coordinates are not normalized; 2*w*a<=span is a search restriction, not a populated-window guarantee.')
    if evaluator.best and evaluator.best['w']==min(evaluator.attempts) and evaluator.best['w']>1:
        warnings.append('Selected width is the smallest attempted width; inspect stop reasons or extend the comparison grid.')
    report=dict(schema_version=5,memory_model='structured' if evaluator.memory_model else 'legacy_heuristic',
        layout_json=str(args.layout_json.resolve()) if args.layout_json else None,data=str(args.data.resolve()),records=len(data),bounds=[minimum,maximum],extent=extent,
        distribution='uniform_integer_query_start',budget_bytes=int(evaluator.budget),costs=costs,
        metadata_factor=args.metadata_factor,summary_bucket_bytes=int(args.summary_bucket_mib*2**20),
        summary_total_bytes=int(args.summary_total_mib*2**20),selected=evaluator.best,candidates=evaluator.rows,
        search=dict(mode=args.search_mode,alpha_policy='all' if args.search_mode=='exhaustive' else args.alpha_policy,
                    explicit_widths=bool(args.widths),alphas=evaluator.alphas,mean_interval_length=mean,
                    distinct_starts=evaluator.distinct,seed_width=seed,aggregate_width_constraint='2*w*a <= observed_span',
                    max_width_evals=args.max_width_evals if not args.widths and args.search_mode=='adaptive' else None,
                    **trace,attempts=list(evaluator.attempts.values()),pruned_candidates=evaluator.pruned,warnings=warnings),
        timing=dict(preprocessing_seconds=preprocessing_seconds,width_stats_seconds=evaluator.stats_seconds,
                    structured_memory=evaluator.memory_model.timing if evaluator.memory_model else None,
                    candidate_evaluation_seconds=evaluator.candidate_seconds,total_seconds=time.perf_counter()-started,
                    width_stats_count=evaluator.stats_count,candidate_evaluation_count=len(evaluator.rows)),
        limitations=['Costs and memory formulas are imported unchanged from select_data_cost.py.',
                     ('Structural storage follows current constructors and rank rule; assumes exact reserve/capacity=size, excludes allocator/RSS.' if evaluator.memory_model else 'Memory feasibility is estimated, not a strict actual-memory guarantee.'),
                     'Model score is not measured latency; no queries or candidate indexes are executed.',
                     'First-feasible alpha and trend stops are heuristics; use exhaustive on an explicit grid to audit.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,default=json_scalar)+'\n')
    with args.output.with_suffix('.csv').open('w',newline='') as f:
        if evaluator.rows:
            writer=csv.DictWriter(f,fieldnames=list(evaluator.rows[0]));writer.writeheader();writer.writerows(evaluator.rows)
    for warning in warnings:print('warning:',warning)
    print('selected:',json.dumps(evaluator.best,default=json_scalar))
    if evaluator.best is None:raise SystemExit(2)

if __name__=='__main__':main()
