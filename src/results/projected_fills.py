"""Grid-only fill projection. The lab uses the reference path when it exports each column."""
import time
import numpy as np
from numba import njit
from fast_arrays import MinuteBook

@njit
def project(first,prices,gaps,cash,slots,entry_idx,entry_ok,next_rule,horizon,side):
    n=len(slots);stop_ms=np.empty(n,np.int64);net=np.empty(n,np.float64)
    for i in range(n):
        begin=entry_idx[i]
        end=min(slots[i]+horizon,next_rule[i])
        stop_ms[i]=first+end*60000
        if entry_ok[i] and 0<=end<len(prices) and np.isfinite(prices[end]) and gaps[begin]==gaps[end]:
            gross=side*(prices[end]/prices[begin]-1.)
            fund=cash[end]-cash[begin]
            net[i]=gross-side*fund-.0016
        else:net[i]=np.nan
    return stop_ms,net

class ProjectedBook(MinuteBook):
    def outcomes(self,clock,exit_mask,horizon,side):
        if self.plan_key is not exit_mask or self.clock is not clock:
            self.prepare(clock,exit_mask);self.plan_key=exit_mask
        stop,net=project(self.first,self.p,self.gaps,self.sum,self.a,self.ai,self.entry_ok,self.next_exit,horizon,side)
        return stop,net,None,None,None,None

def check():
    import pandas as pd
    rng=np.random.default_rng(625)
    n=175200
    tick=60000*np.arange(n,dtype='i8')
    no_gap=np.ones(n,dtype=bool);no_gap[300:410]=False;no_gap[50000:50900]=False
    minute=pd.Series(rng.uniform(80,120,n)[no_gap],index=pd.to_datetime(tick[no_gap],unit='ms',utc=True))
    rates=pd.Series(rng.normal(0,.0001,len(tick[::240])),index=pd.to_datetime(tick[::240]+17,unit='ms',utc=True))
    ref,alt=MinuteBook(minute,rates),ProjectedBook(minute,rates)
    clock=np.r_[tick,tick[-1]+60000];signal=rng.random(len(clock))<.03
    alt.outcomes(clock,signal,1,1)
    elapsed=[0.,0.];tested=0
    for side in (-1,1):
        for h in (1,5,15,30,60,240,1440):
            outputs=[]
            for j,book in enumerate((ref,alt)):
                t=time.perf_counter();a=book.outcomes(clock,signal,h,side);elapsed[j]+=time.perf_counter()-t
                outputs.append(a[:2])
            for a,b in zip(*outputs):np.testing.assert_array_equal(a,b);tested+=a.size
    return dict(compared_values=tested,reference_seconds=elapsed[0],projected_seconds=elapsed[1],speedup=elapsed[0]/elapsed[1])
