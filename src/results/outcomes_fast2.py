"""Aligned trade outcomes for FAST-2. No live or network dependencies."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
ROOT=Path("D:/CRYPTO/fast_track")
sys.path.insert(0,str(ROOT))
import inference as inf


def millis(index):
    return index.to_numpy(dtype="datetime64[ms]").view("i8")


class Execution:
    def __init__(self,minute_open,settlements):
        self.t=millis(minute_open.index)
        self.p=minute_open.to_numpy(dtype=float)
        self.breaks=np.cumsum(np.r_[False,np.diff(self.t)!=60000])
        self.ft=millis(settlements.index)
        self.cum=np.r_[0.,np.cumsum(settlements.to_numpy(dtype=float))]

    def outcomes(self,clock,exit_mask,horizon,side):
        # clock is the boundary at which a completed signal first permits entry.
        # A rule exit needs a fresh completed signal bar after entry.
        exits=clock[exit_mask]
        after=np.searchsorted(exits,clock,side="right")
        stop=clock+horizon*60000
        use=after<len(exits)
        stop[use]=np.minimum(stop[use],exits[after[use]])
        a=np.searchsorted(self.t,clock)
        z=np.searchsorted(self.t,stop)
        ok=(a<len(self.t))&(z<len(self.t))
        ai=np.minimum(a,len(self.t)-1)
        zi=np.minimum(z,len(self.t)-1)
        ok&=(self.t[ai]==clock)&(self.t[zi]==stop)&(self.breaks[ai]==self.breaks[zi])
        # Receive/pay settlements strictly after the entry and through the exit boundary.
        fund=self.cum[np.searchsorted(self.ft,stop,side="right")]-self.cum[np.searchsorted(self.ft,clock,side="right")]
        gross=side*(self.p[zi]/self.p[ai]-1)
        net=inf.costs(self.p[ai],self.p[zi],side,fund,0)
        return stop,np.where(ok,net,np.nan),fund,gross,ai,zi


def controls(entry,eligible,groups,returns,seed):
    """Uniform within the eligible fold, excluding self. Nested k draws reuse their prefixes."""
    result=np.full((len(entry),3),np.nan)
    rng=inf.stable_rng(*seed)
    for group in np.unique(groups[entry]):
        if group<0:continue
        pos=np.flatnonzero(groups[entry]==group)
        pool=eligible[groups[eligible]==group]
        if not len(pool):continue
        ix=np.searchsorted(pool,entry[pos])
        member=pool[np.minimum(ix,len(pool)-1)]==entry[pos]
        size=len(pool)-member.astype(int)
        keep=size>0
        pos,ix,member,size=pos[keep],ix[keep],member[keep],size[keep]
        for offset in range(0,len(pos),4096):
            sl=slice(offset,offset+4096)
            picks=rng.integers(0,size[sl,None],size=(len(pos[sl]),20))
            picks += member[sl,None]&(picks>=ix[sl,None])
            sums=np.cumsum(returns[pool[picks]],axis=1)
            result[pos[sl]]=sums[:,[4,9,19]]/[5,10,20]
    return result


def vol_groups(clock,vol,train):
    hour=(clock//3600000)%24
    sample=vol[train & np.isfinite(vol)]
    if not len(sample):return hour,np.full(len(clock),-1)
    cuts=np.quantile(sample,np.arange(1,10)/10)
    return hour,np.where(np.isfinite(vol),hour*10+np.searchsorted(cuts,vol),-1)


def yearly_stats(clock,stop,net,ctrl):
    """Observed outcomes in chronological exit order. Empty control matches stay missing."""
    day=clock//86400000
    dd=[]
    order=np.argsort(stop,kind="stable")
    for slip in (0,2,5,10):
        nav=np.r_[1.,np.cumprod(1+net[order]-2*slip/10000)]
        dd.append(100*np.max(1-nav/np.maximum.accumulate(nav)))
    interval=inf.daily_interval(day,net,inf.stable_rng("net",int(day[0])),draws=4096)
    excess=[]
    for col in ctrl.T:
        mask=np.isfinite(col)
        if not mask.all():
            excess.append((np.nan,np.nan,np.nan))
            continue
        diff=net-col
        low,high=inf.daily_interval(day,diff,inf.stable_rng("excess",int(day[0])))
        excess.append((float(diff.mean()),low,high))
    return dd,interval,excess
