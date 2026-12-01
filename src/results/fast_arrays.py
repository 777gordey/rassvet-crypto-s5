from pathlib import Path
import numpy as np


class MinuteBook:
    def __init__(self,minute_open,settlements):
        t=minute_open.index.to_numpy(dtype="datetime64[ms]").view("i8")
        self.first=int(t[0])
        slots=(t-self.first)//60000
        assert np.all(t==self.first+60000*slots)
        self.p=np.full(int(slots[-1])+1,np.nan)
        self.p[slots]=minute_open.to_numpy()
        self.gaps=np.cumsum(~np.isfinite(self.p),dtype=np.int32)
        ft=settlements.index.to_numpy(dtype="datetime64[ms]").view("i8")
        cash=np.r_[0.,np.cumsum(settlements.to_numpy())]
        ticks=self.first+60000*np.arange(len(self.p),dtype="i8")
        self.sum=cash[np.searchsorted(ft,ticks,side="right")]
        self.plan_key=None

    def prepare(self,clock,exit_mask):
        self.clock=clock
        self.a=(clock-self.first)//60000
        self.ai=np.clip(self.a,0,len(self.p)-1)
        self.entry_ok=(self.a==self.ai)&np.isfinite(self.p[self.ai])
        oriented=np.where(exit_mask,self.a,len(self.p)+10000)
        self.next_exit=np.r_[np.minimum.accumulate(oriented[::-1])[::-1][1:],len(self.p)+10000]

    def outcomes(self,clock,exit_mask,horizon,side):
        if self.plan_key is not exit_mask or self.clock is not clock:
            self.prepare(clock,exit_mask)
            self.plan_key=exit_mask
        z=np.minimum(self.a+horizon,self.next_exit)
        zi=np.clip(z,0,len(self.p)-1)
        ok=self.entry_ok&(z==zi)&np.isfinite(self.p[zi])&(self.gaps[self.ai]==self.gaps[zi])
        fund=self.sum[zi]-self.sum[self.ai]
        gross=side*(self.p[zi]/self.p[self.ai]-1)
        net=np.where(ok,gross-side*fund-.0016,np.nan)
        return self.first+z*60000,net,fund,gross,self.ai,zi


def fast_controls(entry,eligible,groups,returns,seed):
    import inference as inf
    out=np.full((len(entry),3),np.nan)
    if not len(entry) or not len(eligible):return out
    viable=eligible[groups[eligible]>=0]
    if not len(viable):return out
    order=np.argsort(groups[viable],kind='stable')
    pool=viable[order]
    counts=np.bincount(groups[pool],minlength=int(groups.max())+1)
    starts=np.r_[0,np.cumsum(counts)[:-1]]
    invert=np.empty(len(order),dtype=np.int64)
    invert[order]=np.arange(len(order))
    rng=inf.stable_rng(*seed)
    for offset in range(0,len(entry),4096):
        loc=np.arange(offset,min(offset+4096,len(entry)))
        loc=loc[groups[entry[loc]]>=0]
        if not len(loc):continue
        g=groups[entry[loc]]
        idx=np.searchsorted(viable,entry[loc])
        member=viable[np.minimum(idx,len(viable)-1)]==entry[loc]
        size=counts[g]-member
        ok=size>0
        loc,g,idx,member,size=loc[ok],g[ok],idx[ok],member[ok],size[ok]
        if not len(loc):continue
        own=invert[np.minimum(idx,len(invert)-1)]-starts[g]
        sample=rng.integers(0,size[:,None],size=(len(loc),20))
        sample+=member[:,None]&(sample>=own[:,None])
        sample+=starts[g,None]
        pts=np.cumsum(returns[pool[sample]],axis=1)
        out[loc]=pts[:,[4,9,19]]/[5,10,20]
    return out


def candidate_bound(t,values,rng):
    if not len(t):return np.nan
    ds,idx=np.unique(t//86400000,return_inverse=True)
    if len(ds)<2:return np.nan
    sums=np.bincount(idx,weights=values)
    counts=np.bincount(idx)
    means=[];negative=0
    for _ in range(64):
        pick=rng.integers(0,len(ds),size=(64,len(ds)))
        block=sums[pick].sum(axis=1)/counts[pick].sum(axis=1)-.001
        negative+=np.sum(block<=0)
        if negative>=104:
            # At least 104 nonpositive replicates force both order statistics for q=.025 below zero.
            return np.nan
        means.append(block)
    return float(np.quantile(np.concatenate(means),.025))
