"""Compare predicted categories against actual OriginIndex allocations on small fixtures.
Usage: python3 test_structured_memory.py --layout layout.json --probe /tmp/memory_probe
"""
import argparse,json,subprocess,tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from structured_memory import StructuredMemory,load_layout
from select_data_cost import width_stats,evaluate,UniformQueries,DEFAULT_COSTS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',required=True);p.add_argument('--probe',required=True)
    args=p.parse_args();sizes=load_layout(args.layout);rng=np.random.default_rng(123)
    fixtures=[]
    for repeated in [False,True]:
        for long in [False,True]:
            s=rng.choice([0,3,10,190,255,500],1000) if repeated else rng.integers(0,1200,1000)
            e=s+rng.integers(0,400 if long else 5,len(s));fixtures.append((s,e))
    # Mixed summary/binary, empty directories, compact16 boundary, empty summary rank.
    fixtures.append((np.r_[np.tile([2,3],250),np.arange(128,628)],np.r_[np.full(500,10),np.arange(160,660)]))
    fixtures.append((np.array([100,100,150,70000]),np.array([101,80000,150,70000])))
    fixtures.append((np.r_[np.zeros(100,dtype=int),np.ones(1000,dtype=int)*10],
                     np.r_[np.ones(100,dtype=int)*100,np.ones(1000,dtype=int)*10]))
    fixtures.append((np.array([0]),np.array([0])))
    checked=0
    with tempfile.TemporaryDirectory() as tmp:
        for f,(s,e) in enumerate(fixtures):
            order=np.lexsort((e,s));s=s[order];e=e[order]
            ctx=StructuredMemory(s,e,sizes);path=Path(tmp)/'fixture.dat';np.savetxt(path,np.c_[s,e],fmt='%d')
            dist=UniformQueries(int(s[0]),int(e.max()),0)
            for w in [1,32,64,125,65536]:
                for budget in [0,128,256*2**20]:
                    stats=width_stats(s,e,w,dist,budget,budget,memory_model=ctx)
                    legacy_stats=width_stats(s,e,w,dist,budget,budget)
                    for a in [1,3,6]:
                        result=evaluate(s,e,w,a,stats,dist,DEFAULT_COSTS,.15)
                        legacy=evaluate(s,e,w,a,legacy_stats,dist,DEFAULT_COSTS,.15)
                        assert result['score']==legacy['score']
                        assert ctx.lower_bound(w,a,len(np.unique(s)))<=result['index_bytes_estimate']
                        actual=json.loads(subprocess.check_output([args.probe,str(path),str(w),str(a),str(budget),str(budget)],text=True))
                        diff={k:(v,actual[k]) for k,v in result['memory_breakdown'].items() if v!=actual[k]}
                        assert not diff,(f,w,a,budget,diff)
                        assert result['index_bytes_estimate']==sum(actual.values())
                        checked+=1
    print(f'{checked} configurations match all 11 C++ memory categories; scores unchanged; lower bounds valid.')

if __name__=='__main__':main()
