import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from select_data_cost import UniformQueries,width_stats,evaluate,DEFAULT_COSTS,json_scalar,length_widths,memory_lower_bound

class Tests(unittest.TestCase):
    def test_mean_length_grid(self):
        self.assertEqual(length_widths(80,10,100),[1,2,4,8,16,32,64,100])
        self.assertEqual(length_widths(800,10,1000),[10,20,40,80,160,320,640,1000])
        self.assertEqual(length_widths(9,2,20),[1,2,3,5,9,18,20])
        self.assertEqual(length_widths(0,10,9),[1,2,4,8,9])
        self.assertEqual(length_widths(0,10,0),[])
        self.assertEqual(length_widths(0,10,1),[1])

    def test_numpy_report_scalars(self):
        report = dict(selected=dict(split=np.bool_(True),
                                    estimated_feasible=np.bool_(False),
                                    id_bytes=np.int64(123),score=np.float32(1.5)))
        decoded=json.loads(json.dumps(report,default=json_scalar))
        self.assertIs(decoded['selected']['split'],True)
        self.assertIs(decoded['selected']['estimated_feasible'],False)
        self.assertEqual(decoded['selected']['id_bytes'],123)
        self.assertEqual(decoded['selected']['score'],1.5)
        with self.assertRaises(TypeError):
            json.dumps({'unsupported':object()},default=json_scalar)

    def test_cli_default_grid_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data.dat'
            output=Path(tmp)/'selection.json'
            data.write_text('0 1000\n'+'10 20\n'*100+'500 600\n'*100)
            completed=subprocess.run([sys.executable,
                str(Path(__file__).resolve().parents[1] / 'scripts' / 'select_data_cost.py'),str(data),
                '--budget-mib','140','--extent-pct','0.1',
                '--summary-bucket-mib','64','--summary-total-mib','256',
                '--output',str(output)],capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            report=json.loads(output.read_text())
            self.assertIsNotNone(report['selected'])
            self.assertEqual(report['search']['widths'],[8,15,30,60,120,239,478,956,1000])
            self.assertEqual(report['search']['mode'],'mean_length_doubling')
            self.assertEqual(report['search']['alphas'],list(range(1,17)))
            self.assertTrue(output.with_suffix('.csv').is_file())
            selected=json.loads(completed.stdout.split('selected: ',1)[1])
            self.assertEqual(selected,report['selected'])
            for candidate in report['candidates']:
                self.assertLessEqual(2*candidate['w']*candidate['a'],1000)
                self.assertIs(type(candidate['split']),bool)
                self.assertIs(type(candidate['estimated_feasible']),bool)

    def test_cli_prunes_impossible_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/'data.dat';output=Path(tmp)/'selection.json'
            data.write_text('0 1000000000\n999999990 1000000000\n')
            completed=subprocess.run([sys.executable,
                str(Path(__file__).resolve().parents[1] / 'scripts' / 'select_data_cost.py'),str(data),
                '--budget-mib','0.0001','--widths','1','1000000001',
                '--alphas','1','--output',str(output)],capture_output=True,text=True)
            self.assertEqual(completed.returncode,2,completed.stderr)
            report=json.loads(output.read_text())
            self.assertIsNone(report['selected'])
            self.assertEqual(report['candidates'],[])
            self.assertEqual(len(report['search']['pruned_candidates']),2)
            self.assertEqual([r['reason'] for r in report['search']['pruned_candidates']],
                             ['estimated_memory_lower_bound','aggregate_window_exceeds_half_span'])

    def test_cli_half_span_constraint(self):
        for origin,span in [(0,100),(1000,100),(0,101),(0,1),(0,0)]:
            with self.subTest(origin=origin,span=span), tempfile.TemporaryDirectory() as tmp:
                data=Path(tmp)/'data.dat';output=Path(tmp)/'selection.json'
                data.write_text(f'{origin} {origin+span}\n')
                completed=subprocess.run([sys.executable,
                    str(Path(__file__).resolve().parents[1] / 'scripts' / 'select_data_cost.py'),str(data),
                    '--budget-mib','140','--widths','1','25','50','51','100',
                    '--alphas','1','2','3','--output',str(output)],capture_output=True,text=True)
                self.assertEqual(completed.returncode,0 if span>=2 else 2,completed.stderr)
                report=json.loads(output.read_text())
                actual={(r['w'],r['a']) for r in report['candidates']}
                expected={(w,a) for w in [1,25,50,51,100] for a in [1,2,3] if 2*w*a<=span}
                self.assertEqual(actual,expected)
                self.assertTrue(all(r['reason']=='aggregate_window_exceeds_half_span'
                                    for r in report['search']['pruned_candidates']))

    def test_probability(self):
        d=UniformQueries(10,20,3)
        self.assertEqual(d.mass(0,100),1)
        self.assertEqual(d.mass(13,14),1/8)
        self.assertEqual(d.mass(0,13),0)
        self.assertEqual(UniformQueries(10,20,10).mass(20,21),1)

    def test_exact_counts_against_enumeration(self):
        rng=np.random.default_rng(32)
        for split in [False,True]:
            s=rng.choice([0,2,10,20,75,80,190],2000)
            e=s+rng.integers(0,200 if split else 8,len(s))
            order=np.lexsort((e,s));s=s[order];e=e[order]
            for w in [32,64,125]:
                d=UniformQueries(0,int(e.max()),5)
                st=width_stats(s,e,w,d,64*2**20,256*2**20)
                for a in [1,2,4]:
                    r=evaluate(s,e,w,a,st,d,DEFAULT_COSTS,.15)
                    lower=memory_lower_bound(len(s),int(e.max()),int(s[-1]),w,a,.15,len(np.unique(s)))
                    self.assertLessEqual(lower,r['index_bytes_estimate'])
                    A=int(s.max()//(w*a))+1
                    agg=sum(sum(1 for j in range(A) if ss//(w*a)<=j<ee//(w*a)) for ss,ee in zip(s,e))
                    mid=sum(1 for ss,ee in zip(s,e) if (ss//w)%a!=a-1 and ee>=(ss//w+1)*w)
                    self.assertEqual(r['agg_copies'],agg)
                    self.assertEqual(r['mid_copies'],mid)
                # Independently enumerate summary rows and eligible start groups.
                total=0
                for inf,selected in zip(st['info'],st['selected']):
                    if not selected:continue
                    b=inf['bucket'];mask=s//w==b
                    if st['split']:mask&=e<(b+1)*w
                    ss,ee=s[mask],e[mask];thresholds=np.unique(ee[ee<(b+1)*w])
                    count=sum(1 for t in thresholds for start in np.unique(ss) if start<=t and np.any(ee[ss==start]>t))
                    total+=count*8+(2*len(thresholds)+1)*4
                self.assertEqual(st['summary_bytes'],total)

    def test_layout_budget(self):
        from select_data_cost import select_layout
        args=[np.array([10,30]),np.array([4,5]),np.array([2,3]),np.array([100,100])]
        selected,sizes=select_layout(*args,1000,120)
        self.assertEqual(selected.tolist(),[True,False])
        self.assertFalse(select_layout(*args,0,0)[0].any())

if __name__=='__main__':unittest.main()
