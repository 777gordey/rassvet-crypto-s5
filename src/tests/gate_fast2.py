from pathlib import Path
import ctypes
import os
import time
import json
import random
import shutil
import sys
import warnings
warnings.filterwarnings("ignore",category=FutureWarning)
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np
import pandas as pd

ROOT=Path("D:/CRYPTO/fast_track")
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from inputs_fast2 import make_inputs
import signals


def disk_gate(label,log_dir=None):
    import ctypes as C
    class Value(C.Structure):
        _fields_=[("status",C.c_uint32),("value",C.c_double)]
    pdh=C.WinDLL("pdh")
    for attempt in range(31):
        if shutil.disk_usage(ROOT).free<170*1024**3:raise RuntimeError("D: free space floor")
        q=C.c_void_p()
        if pdh.PdhOpenQueryW(None,0,C.byref(q)):raise OSError("PDH open")
        try:
            counters=[]
            for metric in ("% Idle Time","Avg. Disk Queue Length"):
                c=C.c_void_p()
                if pdh.PdhAddEnglishCounterW(q,"\\LogicalDisk(D:)\\"+metric,0,C.byref(c)):raise OSError("PDH counter")
                counters.append(c)
            if pdh.PdhCollectQueryData(q):raise OSError("PDH first")
            time.sleep(30)
            if pdh.PdhCollectQueryData(q):raise OSError("PDH second")
            values=[]
            for c in counters:
                val=Value()
                if pdh.PdhGetFormattedCounterValue(c,0x200,None,C.byref(val)) or val.status>1:raise OSError("PDH value")
                values.append(val.value)
        finally:pdh.PdhCloseQuery(q)
        busy,queue=100-values[0],values[1]
        with ((log_dir or ROOT/"results")/"disk_fast2.jsonl").open("a") as out:
            print(json.dumps(dict(label=label,attempt=attempt,busy=busy,queue=queue)),file=out)
        if busy<=90 and queue<=4:return False
        if attempt==30:return True
        time.sleep(60+random.uniform(0,60))


def masks(inp,side):
    b,d,ctx,f=inp
    for family,key,entry,exit_rule in signals.signal_set(b,d,side,ctx,f):
        yield (family,key),np.packbits(entry.fillna(False).to_numpy(dtype=bool)),np.packbits(exit_rule.fillna(False).to_numpy(dtype=bool))


def compare(ref,inp,n,side):
    keys=set()
    errors=set()
    for key,en,ex in masks(inp,side):
        keys.add(key)
        for actual,expected in zip((en,ex),ref[key]):
            length,tail=divmod(n,8)
            if not np.array_equal(actual[:length],expected[:length]) or (tail and int(actual[length])>>(8-tail)!=int(expected[length])>>(8-tail)):
                errors.add(key[0])
    if keys!=set(ref):raise ValueError("variant coverage")
    return errors


def prefix(inp,t):
    b,d,ctx,f=inp
    return b.loc[:t],d.loc[:t],{k:v.loc[:t] for k,v in ctx.items()},f.loc[:t]


def noisy(inp,t,rng):
    b,d,ctx,f=inp
    def perturb(x):
        y=x.astype(float).copy()
        after=y.index>t
        if after.any(): y.loc[after]=x.loc[after]*rng.uniform(.5,1.5,size=x.loc[after].shape)
        return y
    return perturb(b),perturb(d),{k:perturb(v) for k,v in ctx.items()},perturb(f)


def run(coin,frame):
    from inputs_fast2 import manifests
    rows=[r for r in manifests()[0] if r["coin"]==coin]
    start=min(r["first_ms"] for r in rows)
    # First 100 listed days. All recomputations begin at the same listing boundary.
    end=min(start+100*86400000,max(r["last_ms"] for r in rows))
    disk_gate("S4 "+coin+" "+str(frame))
    inp=make_inputs(coin,frame,end)
    b,d,ctx,f=inp
    rng=np.random.default_rng(20261201+frame)
    points=np.sort(rng.choice(np.arange(20,len(b)-2),size=200,replace=False))
    result=dict(coin=coin,frame=frame,seed=20261201+frame,first_ms=start,last_ms=end,side_results={})
    for side in (1,-1):
        ref={key:(en,ex) for key,en,ex in masks(inp,side)}
        fail=set()
        counts={}
        for (family,key),(en,ex) in ref.items():
            mask=np.unpackbits(en,count=len(b)).astype(bool)
            entries=np.flatnonzero(mask[:-1])+1
            shifted=np.flatnonzero(np.r_[False,mask[:-1]][:-1])+1
            if not np.array_equal(shifted,(entries+1)[entries+1<len(b)]):fail.add(family)
            counts[family]=counts.get(family,0)+len(entries)
        noise_point=int(points[len(points)//2])
        fail.update(compare(ref,noisy(inp,b.index[noise_point],rng),noise_point+1,side))
        for i,n in enumerate(points):
            fail.update(compare(ref,prefix(inp,b.index[n]),n+1,side))
            if (i+1)%10==0:print(coin,frame,side,i+1,"/200",sorted(fail),flush=True)
        result["side_results"][side]=dict(prefix_points=200,future_noise=True,shift=True,events=counts,fail=sorted(fail),variants=len(ref))
    out=ROOT/"results"/f"gate_{coin}_{frame}.json"
    with out.open("x") as f:json.dump(result,f)


if __name__=="__main__":
    if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000):raise OSError("priority")
    for coin in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        for frame in (1,5):
            if not (ROOT/"results"/f"gate_{coin}_{frame}.json").exists():run(coin,frame)
