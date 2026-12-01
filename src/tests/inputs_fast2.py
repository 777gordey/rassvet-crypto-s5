from pathlib import Path
import json
import re
import hashlib
import functools
import zipfile
import numpy as np
import pandas as pd
import signals

ROOT=Path("D:/CRYPTO/fast_track")
CUTOFF=1763164799999 + 1
FIELDS=("open","high","low","close","volume","quote","buy","buyquote")


@functools.lru_cache(maxsize=1)
def manifests():
    def records(name):
        with (ROOT/name).open(encoding="utf-8-sig") as f:
            return [json.loads(line) for line in f if line.strip()]
    return records("month_cache.jsonl"), [r for r in records("acquisition.jsonl") if r.get("event")=="verified" and "/fundingRate/" in r.get("key","")]


def bars(coin, upto_ms, start_ms=0, drop_short=False, columns=FIELDS):
    manifest,_=manifests()
    pieces=[]
    for r in manifest:
        if r["coin"]!=coin or r["first_ms"]>upto_ms or r["last_ms"]<start_ms:continue
        if r["last_ms"]>=CUTOFF or r["month"]>"2025-11":raise ValueError("unsafe receipt")
        if drop_short and r["rows"]!=r["expected_calendar_minutes"]:continue
        p=ROOT/"bars"/coin/(r["month"]+".npz")
        if p.resolve()!=Path(r["path"]).resolve():raise ValueError("unexpected path")
        with np.load(p,allow_pickle=False) as archive:
            times=archive["t"]
            mask=(times+59999<=upto_ms)&(times>=start_ms)
            if np.any(mask):
                pieces.append(pd.DataFrame({"t":times[mask],**{c:archive[c][mask] for c in columns}}))
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=["t",*columns])


@functools.lru_cache(maxsize=16)
def rates(coin):
    _,receipts=manifests()
    tables=[]
    for r in receipts:
        key=r["key"]
        if not re.fullmatch(r"data/futures/um/monthly/fundingRate/"+re.escape(coin)+"/"+re.escape(coin)+r"-fundingRate-\d{4}-\d{2}\.zip",key):continue
        if key[-11:-4]>="2025-11":continue
        path=Path(r["path"])
        with zipfile.ZipFile(path) as z, z.open(path.stem+".csv") as stream:
            df=pd.read_csv(stream)
        if not df.empty:
            ts=pd.to_datetime(df.calc_time,unit="ms",utc=True)
            tables.append(pd.Series(df.last_funding_rate.to_numpy(),index=ts))
    if not tables:return pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
    result=pd.concat(tables).sort_index()
    if result.index.has_duplicates:raise ValueError("duplicate funding timestamp")
    return result


def make_inputs(coin,frame_minutes,upto_ms,start_ms=0,drop_short=False):
    if upto_ms>=CUTOFF or frame_minutes not in (1,5):raise ValueError("outside supported FAST period or frame")
    raw=bars(coin,upto_ms,start_ms,drop_short)
    b=signals.closed(raw,frame_minutes)
    b.attrs["coin"]=coin
    day=signals.closed(raw,1440)
    ctx={}
    for frame in (15,60,240,1440):
        c=signals.closed(raw,frame).close
        ctx[str(frame)]=c.diff()
    # Universe with full manifest coverage, fixed ex ante by owner period rule.
    # An incomplete month/day is an explicit hole, never forward-filled across an outage.
    obs=manifests()[0]
    universe=[s for s in sorted({r["coin"] for r in obs}) if sum(r["coin"]==s for r in obs)==71]
    panel={}
    for symbol in universe:
        if symbol==coin:
            panel[symbol]=b.close
        else:
            peer=bars(symbol,upto_ms,start_ms,drop_short,columns=("close",))
            if peer.empty:continue
            ser=pd.Series(peer.close.to_numpy(),index=pd.to_datetime(peer.t,unit="ms",utc=True))
            g=ser.resample(f"{frame_minutes}min",origin="epoch",label="right",closed="left")
            panel[symbol]=g.last().where(g.count()==frame_minutes).reindex(b.index)
    ctx["cross_prices"]=pd.DataFrame(panel,index=b.index)
    f=rates(coin)
    f=f.loc[f.index<=pd.Timestamp(upto_ms,unit="ms",tz="UTC")]
    return b,day,ctx,f


def build_inputs(coin,frame_minutes,upto_ms):
    return make_inputs(coin,frame_minutes,upto_ms)
