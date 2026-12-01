"""Walk-forward and cost primitives; times are UTC milliseconds, returns per unit entry notional."""
import hashlib
import itertools
import math
import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew
DAY=86_400_000
def stable_rng(*parts):
    h=hashlib.sha256(repr(parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16],"big"))
def folds(first,last,train,test):
    begin=np.datetime64(first,"ms").astype("datetime64[M]")
    if np.datetime64(first,"ms")>begin:begin+=np.timedelta64(1,"M")
    cursor=begin+np.timedelta64(train,"M")
    endpoint=np.datetime64(last,"ms")+np.timedelta64(1,"ms")
    while cursor<endpoint:
        bounds=(cursor-np.timedelta64(train,"M"),cursor,min(cursor+np.timedelta64(test,"M"),endpoint))
        yield tuple(int(t.astype("datetime64[ms]").astype("int64")) for t in bounds)
        cursor+=np.timedelta64(test,"M")
def daily_interval(day,nets,rng,draws=4096):
    if not len(nets):return (float("nan"),)*2
    days,index=np.unique(day,return_inverse=True)
    if len(days)<2:return (float("nan"),)*2
    total=np.bincount(index,weights=nets);n=np.bincount(index)
    means=[]
    for batch in range(0,draws,64):
        sel=rng.integers(0,len(days),size=(min(64,draws-batch),len(days)))
        means.extend(total[sel].sum(axis=1)/n[sel].sum(axis=1))
    return tuple(np.quantile(means,[.025,.975]))
def costs(entry_price,exit_price,direction,funding,slip_bp):
    # funding is signed, raw sum of published settlement rates held, long payer positive.
    return direction*(exit_price/entry_price-1-funding)-.0016-2*slip_bp/10000
def matched_controls(entry,eligible,time,vol,training_vol,net_for_entries,mode,k,rng):
    eligible=np.unique(eligible)  # searchsorted requires ordered unique entry positions.
    if mode=="vol" and not np.isfinite(training_vol).any():return np.full(len(entry),np.nan)
    cuts=np.quantile(training_vol[np.isfinite(training_vol)],np.arange(1,10)/10) if mode=="vol" else []
    groups=(time//3_600_000)%24
    if mode=="vol":
        groups=groups*10+np.searchsorted(cuts,vol)
        eligible=eligible[np.isfinite(vol[eligible])]
    output=np.full(len(entry),np.nan)
    for group in np.unique(groups[entry]):
        mask=groups[entry]==group
        if mode=="vol":mask &= np.isfinite(vol[entry])
        positions=np.flatnonzero(mask)
        pool=eligible[groups[eligible]==group]
        if not len(pool):continue
        # Uniform with replacement. If the actual time is in the pool, sample its complement.
        for i in positions:
            actual=entry[i];idx=np.searchsorted(pool,actual)
            member=idx<len(pool) and pool[idx]==actual
            if len(pool)==int(member):continue
            picks=rng.integers(0,len(pool)-int(member),size=k)
            if member:picks+=picks>=idx
            controls=net_for_entries[pool[picks]]
            if np.isfinite(controls).all():output[i]=np.mean(controls)
    return output
def select_train(candidates):
    # Each candidate is (key, finite, strictly in-train completed returns). Stable tie order.
    viable=[(str(key),key,np.mean(pnl)) for key,pnl in candidates if len(pnl) and np.all(np.isfinite(pnl))]
    if not viable:return None
    return sorted(viable,key=lambda r:(-r[2],r[0]))[0][1]
def deflated_sharpe(daily,trial_sharpe_sd,total_trials):
    if len(daily)<4 or total_trials<2 or np.std(daily,ddof=1)==0:return np.nan
    sr=np.mean(daily)/np.std(daily,ddof=1)
    gamma=.5772156649015329
    expected=trial_sharpe_sd*((1-gamma)*norm.isf(1/total_trials)+gamma*norm.isf(1/(math.e*total_trials)))
    var=1-skew(daily,bias=False)*sr+(kurtosis(daily,fisher=False,bias=False)-1)*sr*sr/4
    if var<=0:return np.nan
    return norm.cdf((sr-expected)*np.sqrt(len(daily)-1)/np.sqrt(var))
def pbo(returns,splits):
    """CSCV, common complete daily observations x strategies, no gaps filled with zero."""
    if splits%2 or min(returns.shape)<2 or len(returns)<2*splits:return np.nan
    if not np.isfinite(returns).all():return np.nan
    partitions=np.array_split(np.arange(len(returns)),splits)
    losses=[]
    for pick in itertools.combinations(range(splits),splits//2):
        a=returns[np.concatenate([partitions[i] for i in pick])]
        b=returns[np.concatenate([partitions[i] for i in range(splits) if i not in pick])]
        sd_a=a.std(axis=0,ddof=1);sd_b=b.std(axis=0,ddof=1)
        keep=(sd_a>0)&(sd_b>0)
        if not keep.all():return np.nan
        fit=a.mean(axis=0)/sd_a; oos=b.mean(axis=0)/sd_b
        winners=fit==fit.max();ranks=rankdata(oos)/(len(oos)+1)
        losses.append(np.mean(ranks[winners]<=.5))
    return np.mean(losses)

