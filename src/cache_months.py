"""Make one audited compact columnar shard for each verified pre-cutoff coin/month.
The manifest is append-only; a shard becomes eligible only after its SHA has a receipt.
"""
import ctypes
import csv
import io
import json
import time
import zipfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from acquire import ROOT,COINS,gate,digest,allowed,log
END=(pd.Timestamp("2025-11-14",tz="UTC")+pd.Timedelta(days=1)).value//10**6
def make_shard(coin,month,entries):
    gate(coin+" "+month+" minute cache")
    fields=["t","open","high","low","close","volume","end","quote","trades","buy","buyquote","ignore"]
    tables=[]
    for key,(path,sha) in sorted(entries.items()):
        if not allowed(key) or not sha or digest(path)!=sha:raise ValueError("unverified input")
        with zipfile.ZipFile(path) as z:
            if z.namelist()!=[Path(key).stem+".csv"]:raise ValueError("archive contents")
            with z.open(z.namelist()[0]) as f:
                first=f.readline().decode("utf-8-sig").split(",")[0]
            with z.open(z.namelist()[0]) as f:
                t=pd.read_csv(f,header=None,skiprows=int(first=="open_time"),names=fields,usecols=fields[:-1])
        start=pd.Timestamp(month,tz="UTC"); end=min(start+pd.offsets.MonthBegin(),(pd.Timestamp("2025-11-14",tz="UTC")+pd.Timedelta(days=1)))
        if "/daily/" in key:
            start=pd.Timestamp(Path(key).stem[-10:],tz="UTC");end=start+pd.Timedelta(days=1)
        ms=t.t.to_numpy(dtype=np.int64)
        if len(ms)==0 or (ms%60000).any() or (np.diff(ms)<=0).any() or ms.min()<start.value//10**6 or ms.max()+60000>min(end.value//10**6,END):raise ValueError("period or cadence")
        if (t.end!=ms+59999).any() or not np.isfinite(t).all().all():raise ValueError("bar closure/schema")
        if ((t.low<=0)|(t.low>t[["open","close"]].min(axis=1))|(t.high<t[["open","close"]].max(axis=1))|(t.volume<0)|(t.buy>t.volume)|(t.buyquote>t.quote)).any():raise ValueError("invalid prices/flow")
        tables.append(t)
    t=pd.concat(tables,ignore_index=True)
    if (t.t.diff()<=0).any():raise ValueError("cross-file ordering")
    out=ROOT/"bars"/coin
    out.mkdir(parents=True,exist_ok=True)
    name=out/(month+".npz")
    if name.exists():name=out/(month+"."+str(time.time_ns())+".npz")
    with name.open("xb") as f:np.savez_compressed(f,**{c:t[c].to_numpy() for c in t})
    start=pd.Timestamp(month,tz="UTC"); stop=min(start+pd.offsets.MonthBegin(),(pd.Timestamp("2025-11-14",tz="UTC")+pd.Timedelta(days=1)))
    return dict(coin=coin,month=month,path=str(name),sha256=digest(name),rows=len(t),expected_calendar_minutes=int((stop-start).total_seconds()/60),internal_missing_minutes=int((t.t.diff().dropna()/60000-1).sum()),first_ms=int(t.t.min()),last_ms=int(t.end.max()),inputs=[(k,s) for k,(_,s) in sorted(entries.items())])
def objects(p):
    if p.exists():
        with p.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.endswith("\n"):yield json.loads(line)
def run():
    receipts=ROOT/"month_cache.jsonl"
    done={(r["coin"],r["month"]):r["inputs"] for r in objects(receipts)}
    failed=set()
    while True:
        groups={};finished=set()
        for r in objects(ROOT/"acquisition.jsonl"):
            if r["event"]=="coin_finished":finished.add(r["coin"])
            if r["event"]!="verified" or "/klines/" not in r["key"]:continue
            k=r["key"]; c=k.split("/")[5];m=k.split("-1m-")[-1][:7]
            groups.setdefault((c,m),{})[k]=(Path(r["path"]),r["sha256"])
        for (coin,m),files in sorted(groups.items(),key=lambda pair:(COINS.index(pair[0][0]),pair[0][1])):
            if m=="2025-11" and len(files)<14 and coin not in finished:continue
            sig=[[k,s] for k,(_,s) in sorted(files.items())]
            if done.get((coin,m))==sig or (coin,m) in failed:continue
            try:
                r=make_shard(coin,m,files)
                with receipts.open("a",encoding="utf8") as f:print(json.dumps(r),file=f)
                done[coin,m]=sig
            except (ValueError,OSError,zipfile.BadZipFile) as exc:
                log("D_month_cache",coin=coin,month=m,error=str(exc));failed.add((coin,m))
        if len(finished)==len(COINS):break
        time.sleep(20)
if __name__=="__main__":
    if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000):raise OSError("BelowNormal")
    run()
