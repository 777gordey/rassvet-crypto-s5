"""One low-priority worker. Immutable per-coin/coverage partitions of forward results."""
from pathlib import Path
import os,sys,json,time,sqlite3,zlib,ctypes
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import numpy as np
import pandas as pd
ROOT=Path("D:/CRYPTO/fast_track")
sys.path[:0]=[str(ROOT),str(ROOT/"tests"),str(ROOT/"results")]
import signals
import inference as inf
from inputs_coverage import make_inputs,bars,rates,manifests,CUTOFF
from gate_fast2 import disk_gate
from outcomes_fast2 import millis,vol_groups
from control_pool import ControlPool,prepared_pools
from fast_arrays import MinuteBook as Execution,fast_controls as controls,candidate_bound
DAY=86400000
SLIPS=(0,2,5,10)
HORIZONS=(1,5,15,30,60,240,1440)
CONTROL=[(mode,k) for mode in ("hour","vol") for k in (5,10,20)]


from functools import lru_cache


@lru_cache(maxsize=367)
def bootstrap_weights(n):
    rng=inf.stable_rng("day resampling",n)
    weights=rng.multinomial(n,np.full(n,1/n),size=4096)
    if weights.max()>255:raise ArithmeticError("bootstrap multiplicity outside uint8 range")
    return weights.astype("uint8")


def day_stats(t,net,control):
    days,ind=np.unique(t//DAY,return_inverse=True)
    count=np.bincount(ind)
    total=np.bincount(ind,weights=net)
    diffs=net[:,None]-control
    complete=np.isfinite(diffs).all(axis=0)
    sums=np.stack([np.bincount(ind,weights=np.nan_to_num(d),minlength=len(days)) for d in diffs.T],axis=1)
    stats=dict(n=len(t),mean=net.mean(),excess=np.where(complete,np.nan_to_num(diffs).mean(axis=0),np.nan).tolist(),ci=[np.nan,np.nan],elo=[np.nan]*6)
    if len(days)>1:
        # Resampling calendar-day clusters gives a trade-weighted mean in each replicate.
        draws=bootstrap_weights(len(days))@np.column_stack([count,total,sums])
        quantiles=np.quantile(draws[:,1:]/draws[:,:1],[.025,.975],axis=0)
        stats.update(ci=quantiles[:,0].tolist(),elo=np.where(complete,quantiles[0,1:],np.nan).tolist())
    return stats


def summarize(t,z,net,ctrl):
    years=pd.to_datetime(t,unit="ms",utc=True).year.to_numpy()
    result={}
    for year in np.unique(years):
        ok=years==year
        m=day_stats(t[ok],net[ok],ctrl[ok])
        order=np.argsort(z[ok],kind="stable")
        dd=[]
        for slip in SLIPS:
            returns=net[ok][order]-2*slip/10000
            if (returns<=-1).any():
                dd.append(100.)
            else:
                log_nav=np.r_[0.,np.cumsum(np.log1p(returns))]
                dd.append(float(100*np.max(-np.expm1(log_nav-np.maximum.accumulate(log_nav)))))
        m['dd']=dd
        result[int(year)]=m
    return result


def pack(a):
    return zlib.compress(np.ascontiguousarray(a,dtype="<f8").tobytes(),1)


def init(db):
    db.executescript("""
    CREATE TABLE fixed(family TEXT,k TEXT,side INTEGER,frame INTEGER,h INTEGER,wf TEXT,years TEXT,days BLOB,counts BLOB,totals BLOB,lb REAL,n INTEGER,PRIMARY KEY(family,k,side,frame,h,wf));
    CREATE TABLE picked(family TEXT,side INTEGER,wf TEXT,fold INTEGER,rank REAL,tie TEXT,tapes BLOB,PRIMARY KEY(family,side,wf,fold));
    CREATE TABLE selection(family TEXT,side INTEGER,wf TEXT,years TEXT,days BLOB,counts BLOB,totals BLOB);
    CREATE TABLE version(key TEXT PRIMARY KEY,value TEXT);
    """)


def raw_coverage(coin,clean):
    raw=bars(coin,CUTOFF-1,drop_short=clean,columns=("open",))
    return raw


def gated_ids():
    witnessed=set()
    failed=set()
    for c in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        for frame in (1,5):
            p=ROOT/"results"/f"gate_{c}_{frame}.json"
            if not p.exists():raise RuntimeError("S4 incomplete")
            gate=json.loads(p.read_text())
            for side in gate["side_results"].values():
                assert side["prefix_points"]==200 and side["shift"] and side["future_noise"]
                witnessed.update(k for k,v in side["events"].items() if v>0)
                failed.update(side["fail"])
    for coin in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        with (ROOT/"results"/f"cross_gate_{coin}.json").open() as f:
            for row in json.load(f):failed.update(row["fail"])
    for coin in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        with (ROOT/"results"/f"raw_gate_{coin}.json").open() as f:
            if json.load(f)["failed"]:raise RuntimeError("raw-bar gate failed")
    for coin in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        for frame in (1,5):
            with (ROOT/"results"/f"history_gate_{coin}_{frame}.json").open() as f:
                record=json.load(f)
            if record["points"]!=200:raise RuntimeError("full-history gate incomplete")
            for side in record["side"].values():failed.update(side["failed"])
    for coin in ("BTCUSDT","ETHUSDT","SOLUSDT"):
        with (ROOT/"results"/f"runtime_gate_{coin}.json").open() as source:
            evidence=json.load(source)
        if {(r["side"],r["frame"]) for r in evidence}!={(1,1),(1,5),(-1,1),(-1,5)}:
            raise RuntimeError("final execution-shift gate incomplete")
        for r in evidence:
            failed.update(r["fail"])
            witnessed.update(r["witnessed"])
    return witnessed-failed


def prepare_folds(clock, vol, folds):
    by_fold=[]
    hour=(clock//3600000)%24
    for fold,(start,bound,end) in enumerate(folds):
        a,b,c=np.searchsorted(clock,[start,bound,end])
        finite=vol[a:b][np.isfinite(vol[a:b])]
        cuts=np.quantile(finite,np.arange(1,10)/10) if len(finite) else []
        local=vol[b:c]
        group=np.where(np.isfinite(local),hour[b:c]*10+np.searchsorted(cuts,local),-1) if len(cuts) else np.full(c-b,-1)
        by_fold.append((fold,a,b,c,bound,end,hour[b:c],group))
    return by_fold


def fit_and_measure(db,clock,entries,net,stop,vol,folds,family,key,side,frame,horizon,wf,coin):
    entries=entries[np.isfinite(net[entries])]
    if folds and not isinstance(folds[0][-1],ControlPool):folds=prepared_pools(folds,net,stop)
    forward=[]
    all_controls=[]
    for fold,a,b,c,bound,end,hour,volgroup in folds:
        i,j,k=np.searchsorted(entries,[a,b,c])
        tr_idx=entries[i:j]
        tr_idx=tr_idx[stop[tr_idx]<bound]
        ev=entries[j:k]
        ev=ev[stop[ev]<end]
        if len(ev):
            ctr=np.column_stack([g.means(ev-b,net[b:c],("ctrl",coin,wf,fold,frame,horizon,mode)) for mode,g in zip(("hour","vol"),(hour,volgroup))])
            forward.append(ev)
            all_controls.append(ctr)
        else:ctr=np.empty((0,6))
        if not len(tr_idx):continue
        score=float(net[tr_idx].mean())
        tie=f"{key}|m{frame}|h{horizon}"
        rec=db.execute("SELECT rank,tie FROM picked WHERE family=? AND side=? AND wf=? AND fold=?",(family,side,wf,fold)).fetchone()
        if rec is None or (-score,tie)<(-rec[0],rec[1]):
            tape=np.column_stack([clock[ev],stop[ev],net[ev],ctr])
            db.execute("INSERT OR REPLACE INTO picked VALUES(?,?,?,?,?,?,?)",(family,side,wf,fold,score,tie,pack(tape)))
    ev=np.concatenate(forward) if forward else np.empty(0,dtype=int)
    ctr=np.concatenate(all_controls) if forward else np.empty((0,6))
    t=clock[ev]
    day,ind=np.unique(t//DAY,return_inverse=True)
    count=np.bincount(ind)
    total=np.bincount(ind,weights=net[ev])
    ys=summarize(t,stop[ev],net[ev],ctr)
    lb=candidate_bound(t,net[ev],inf.stable_rng("candidate",coin,key,horizon)) if wf=="A" and len(ev) else np.nan
    db.execute("INSERT INTO fixed VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(family,key,side,frame,horizon,wf,json.dumps(ys),pack(day),pack(count),pack(total),float(lb),len(ev)))


def partition(coin,clean,dest,zero_funding=False,disk_checked=False):
    import hashlib
    out=dest/f"{coin}_{'clean' if clean else 'observed'}.sqlite"
    if zero_funding:out=dest/f"{coin}_Nov_funding_zero.sqlite"
    srcs=[ROOT/"signals.py",ROOT/"inference.py",ROOT/"tests"/"inputs_coverage.py",ROOT/"results"/"fast_arrays.py",ROOT/"results"/"control_pool.py",Path(__file__)]
    identity=hashlib.sha256(b"".join(p.read_bytes() for p in srcs)).hexdigest()
    existing=out.exists()
    if existing:
        with sqlite3.connect(f"file:{out.as_posix()}?mode=ro",uri=True) as db:
            if db.execute("SELECT value FROM version WHERE key='source'").fetchone()!=(identity,):raise RuntimeError("immutable partition uses different source")
            if db.execute("SELECT value FROM version WHERE key='complete'").fetchone()==('1',):return
    allowed=gated_ids()
    if not disk_checked:disk_gate("S5 "+coin+" "+str(clean),dest)
    ds=raw_coverage(coin,clean)
    tick=pd.Series(ds.open.to_numpy(),index=pd.to_datetime(ds.t,unit="ms",utc=True))
    book=Execution(tick,rates(coin))
    period=manifests()[0]
    start=min(r["first_ms"] for r in period if r["coin"]==coin)
    ff={w:list(inf.folds(start,CUTOFF-1,a,b)) for w,a,b in [('A',12,3),('B',6,1)]}
    with sqlite3.connect(out) as db:
        if not existing:
            init(db)
            db.execute("INSERT INTO version VALUES('source',?)",(identity,))
            db.commit()
        for frame in (1,5):
            inp=make_inputs(coin,frame,CUTOFF-1,drop_short=clean)
            b,d,ctx,f=inp
            clock=millis(b.index)
            vol=b.close.pct_change(fill_method=None).rolling(60).std().to_numpy()
            folded={w:prepare_folds(clock,vol,folds) for w,folds in ff.items()}
            complete_bars=b.close.notna().to_numpy()
            for side in (1,-1):
                exit_groups={}
                for family,key,en,ex in signals.signal_set(b,d,side,ctx,f):
                    if family not in allowed:continue
                    completed=db.execute("SELECT COUNT(*) FROM fixed WHERE family=? AND k=? AND side=? AND frame=?",(family,key,side,frame)).fetchone()[0]
                    if completed==2*len(HORIZONS):continue
                    if completed:raise RuntimeError("partial variant transaction")
                    events=np.flatnonzero(en.fillna(False).to_numpy()&complete_bars).astype(np.int32)
                    bits=np.packbits(ex.fillna(False).to_numpy()).tobytes()
                    exit_groups.setdefault(bits,[]).append((family,key,events))
                for bits,variants in exit_groups.items():
                    exit_mask=np.unpackbits(np.frombuffer(bits,dtype=np.uint8),count=len(clock)).astype(bool)
                    for h in HORIZONS:
                        stop,net,_,_,_,_=book.outcomes(clock,exit_mask,h,side)
                        net[~complete_bars]=np.nan
                        if not clean and not zero_funding:net[stop>=1761955200000]=np.nan
                        for w,folds in folded.items():
                            pools=prepared_pools(folds,net,stop)
                            for family,key,entries in variants:
                                fit_and_measure(db,clock,entries,net,stop,vol,pools,family,key,side,frame,h,w,coin)
                    db.commit()
                    print(coin,clean,frame,side,"exit group",len(variants),"settings",variants[0][:2],flush=True)
        for family,side,w in db.execute("SELECT DISTINCT family,side,wf FROM picked").fetchall():
            tapes=[np.frombuffer(zlib.decompress(row[0]),dtype="<f8").reshape(-1,9) for row in db.execute("SELECT tapes FROM picked WHERE family=? AND side=? AND wf=? ORDER BY fold",(family,side,w))]
            v=np.concatenate(tapes)
            t=v[:,0].astype("i8")
            days,ind=np.unique(t//DAY,return_inverse=True)
            ys=summarize(t,v[:,1],v[:,2],v[:,3:])
            db.execute("INSERT INTO selection VALUES(?,?,?,?,?,?,?)",(family,side,w,json.dumps(ys),pack(days),pack(np.bincount(ind)),pack(np.bincount(ind,weights=v[:,2]))))
        db.execute("INSERT INTO version VALUES('complete','1')")
    print("partition complete",out,flush=True)
