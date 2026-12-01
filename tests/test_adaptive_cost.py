import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from types import SimpleNamespace
import numpy as np
from select_data_cost import UniformQueries,width_stats,evaluate,DEFAULT_COSTS
from select_adaptive_cost import (DataEvaluator,adaptive_width_search,width_grid,
                                 candidate_key,boundary_cost_lower_bound)


def options(**overrides):
    args=dict(budget_mib=1.,alphas=[1,2,4,8,16],metadata_factor=.15,
              summary_bucket_mib=64.,summary_total_mib=256.,
              search_mode='adaptive',alpha_policy='first-feasible')
    args.update(overrides)
    return SimpleNamespace(**args)


class Tests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(73)
        s=np.sort(rng.integers(0,300,600));s[0]=0
        e=s+rng.integers(1,100,600);e[-1]=400
        return s,e

    def test_cost_bound_and_exhaustive_agree_with_original(self):
        s,e=self.fixture();dist=UniformQueries(0,400,1)
        ev=DataEvaluator(s,e,dist,DEFAULT_COSTS,options(search_mode='exhaustive'))
        expected=[]
        for w in [4,13,50,100]:
            st=width_stats(s,e,w,dist,64*2**20,256*2**20)
            for a in [1,2,4,8,16]:
                if 2*w*a>400:continue
                row=evaluate(s,e,w,a,st,dist,DEFAULT_COSTS,.15)
                row['estimated_feasible']=True
                self.assertLessEqual(boundary_cost_lower_bound(st,DEFAULT_COSTS),row['score']+1e-9)
                expected.append(row)
            with contextlib.redirect_stdout(io.StringIO()):ev(w)
        self.assertEqual(ev.rows,expected)
        self.assertEqual(ev.best,min(expected,key=candidate_key))

    def test_first_feasible_alpha_and_no_duplicate_width_scan(self):
        s,e=self.fixture();ev=DataEvaluator(s,e,UniformQueries(0,400,1),DEFAULT_COSTS,options())
        with contextlib.redirect_stdout(io.StringIO()):
            first=ev(10);second=ev(10)
        self.assertIs(first,second);self.assertEqual(ev.stats_count,1)
        self.assertEqual([r['a'] for r in ev.rows],[1])
        self.assertTrue(all(r['reason']=='first_feasible_alpha' and r['heuristic'] for r in ev.pruned))

    def test_cost_bound_prunes_only_current_width(self):
        s,e=self.fixture();ev=DataEvaluator(s,e,UniformQueries(0,400,1),DEFAULT_COSTS,options())
        ev.best=dict(w=1,a=1,score=0.,index_bytes_estimate=0)
        with contextlib.redirect_stdout(io.StringIO()):ev(10)
        self.assertEqual(ev.rows,[])
        self.assertTrue(all(r['reason']=='cost_lower_bound' and not r['heuristic'] for r in ev.pruned))

    def test_adaptive_expands_below_seed_and_refines(self):
        def evaluator(w):
            row=dict(w=w,a=1,score=abs(w-21)+10,index_bytes_estimate=100)
            return dict(best=row,all_memory_bounds_fail=False)
        trace=adaptive_width_search(evaluator,128,1024,max_evals=24)
        self.assertTrue(any(w<128 for w in trace['widths']))
        self.assertTrue(any(x.get('phase')=='refine' for x in trace['events']))
        self.assertLessEqual(min(abs(w-21) for w in trace['widths']),3)
        self.assertLessEqual(len(trace['widths']),24)

    def test_far_audit_can_recover_later_improvement(self):
        def evaluator(w):
            score=1 if w==256 else 10 if w==16 else 20
            return dict(best=dict(w=w,a=1,score=score,index_bytes_estimate=1),all_memory_bounds_fail=False)
        trace=adaptive_width_search(evaluator,16,1024,max_evals=24,refine_rounds=0)
        self.assertTrue(any(e.get('phase')=='audit_up' and e['w']==256 and e['improved'] for e in trace['events']))

    def test_memory_stop_and_effort_limit(self):
        def evaluator(w):
            return dict(best=None,all_memory_bounds_fail=w<=32)
        trace=adaptive_width_search(evaluator,32,1000,max_evals=3)
        self.assertEqual(trace['widths'],[32,64,128])
        self.assertTrue(any(e.get('reason')=='all_alpha_memory_lower_bounds' for e in trace['events']))
        self.assertTrue(any(e.get('reason')=='width_evaluation_limit' for e in trace['events']))
        self.assertEqual(width_grid(4,16),[1,2,4,8,16])

    def test_cli_export_and_empty_domain(self):
        for span in [100,0]:
            with self.subTest(span=span),tempfile.TemporaryDirectory() as tmp:
                data=Path(tmp)/'data.dat';out=Path(tmp)/'report.json'
                data.write_text(f'0 {span}\n')
                run=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1] / 'scripts' / 'select_adaptive_cost.py'),
                                    str(data),'--budget-mib','1','--output',str(out)],capture_output=True,text=True)
                self.assertEqual(run.returncode,0 if span else 2,run.stderr)
                report=json.loads(out.read_text())
                self.assertTrue(out.with_suffix('.csv').exists())
                self.assertLessEqual(len(report['search']['widths']),24)
                for row in report['candidates']:self.assertLessEqual(2*row['w']*row['a'],span)
                if not span:self.assertIsNone(report['selected'])

if __name__=='__main__':unittest.main()
