"""Predeclared OHLCV/funding branches; every emitted mask is evaluated separately.
Bar index is its UTC CLOSE boundary. Entry is at the following bar's open.
"""
import itertools
try:
    from numba import njit
except ImportError:
    def njit(function):
        return function

import numpy as np
import pandas as pd
def cross(condition):
    return condition & ~condition.shift(1,fill_value=False)
def closed(raw,m):
    r=raw.set_index(pd.to_datetime(raw.t,unit="ms",utc=True))
    # Input timestamps denote opens. Label each bin by its exclusive right edge.
    g=r.resample(f"{m}min",label="right",closed="left",origin="epoch")
    x=g.agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum","quote":"sum","buy":"sum","buyquote":"sum"})
    return x.where(g.size()==m)
def wilder(s,n):
    # Restart after gaps. First value uses the simple mean over n complete observations.
    x=np.array(s,dtype=float);out=np.full(len(x),np.nan)
    return pd.Series(wilder_values(x,out,n),index=s.index)

@njit
def wilder_values(x,out,n):
    nvalid=0;total=0.;v=np.nan
    for i,a in enumerate(x):
        if not np.isfinite(a):
            nvalid=0;total=0.;v=np.nan;continue
        if nvalid<n:
            total+=a;nvalid+=1
            if nvalid==n:v=total/n
        else:v+=(a-v)/n
        out[i]=v
    return out
def original_set(b,day,side,ctx,spot_funding=None):
    o,h,l,c,v,q,bu,bq=[b[k] for k in ("open","high","low","close","volume","quote","buy","buyquote")]
    # Direction-normalized prices allow exactly mirrored inequalities.
    p=side*c; hi=h if side==1 else -l;lo=l if side==1 else -h
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(c.notna())
    at=wilder(tr,14).shift()
    d=day.reindex(b.index,method="ffill")
    prior_low=(d.low if side==1 else -d.high);prior_high=(d.high if side==1 else -d.low)
    for n in [10,20,40]:
        lower=lo.shift().rolling(n).min();upper=hi.shift().rolling(n).max()
        mid=(upper+lower)/2.;ma=p.rolling(n).mean()
        for k in [.125,.25,.5]:
            touch=(lo<=lower+k*at)&(p>=lower+k*at)&(p<mid)
            yield "H-060",f"flat_n{n}_touch_reclaim{k}",cross(touch),p>=mid
            reclaim=(lo<lower-k*at)&(p>lower)
            yield "H-061",f"samebar_n{n}_depth{k}",cross(reclaim),p>=mid
            brk=(p>upper+k*at)
            yield "H-063",f"close_n{n}_buffer{k}",cross(brk),p<lower
        ma_trend=(p>ma)&(ma>ma.shift())
        pull=(lo<=ma)&(p>ma)&ma_trend
        yield "H-062",f"ma_touch_reclaim_n{n}",cross(pull),p<ma
        buyshare=(2*bq.rolling(n).sum()/q.rolling(n).sum()-1)*side
        for threshold in [.1,.2,.4]:
            for how,sgn in [("follow",1),("fade",-1)]:
                yield "H-076",f"{how}_quote_{n}_{threshold}",cross(sgn*buyshare>=threshold),sgn*buyshare<=0
        for k in [1,2,4]:
            # Rolling VWAP exact for mean using quote/base; variance is bar-volume typical-price approximation.
            typ=(h+l+c)/3;vol=v.rolling(n).sum()
            wmean=(typ*v).rolling(n).sum()/vol
            var=((v*typ**2).rolling(n).sum()/vol-wmean**2).clip(lower=0)
            z=side*(c-wmean)/np.sqrt(var.where(var>0))
            yield "H-065",f"rolling_typical_n{n}_z{k}",cross(z < -k),z>=0
            mean=c.rolling(n).mean();sd=c.rolling(n).std(ddof=0)
            width=2*k*sd/mean
            squeeze=width<width.shift().rolling(n*5).quantile(.2)
            outside=side*(c-mean)>k*sd
            yield "H-064",f"bb_{n}_{k}_q20_1close",squeeze.shift(1,fill_value=False)&cross(outside),side*(c-mean)<0
        prior_ret=side*c.pct_change(n,fill_method=None)
        weekend=pd.Series(b.index.weekday>=5,index=b.index)
        for sign,how in [(1,"follow"),(-1,"fade")]:
            yield "H-072",f"weekend_utc_{how}_{n}",cross(weekend&(prior_ret*sign>0)),prior_ret*sign<0
        for threshold in ([.125,.25,.5] if n==20 else []):
            yield "H-073",f"utc_samebar_atr{threshold}",cross((lo<prior_low-threshold*at)&(p>=prior_low+threshold*at)),p>prior_high
        if spot_funding is not None:
            rank=spot_funding.dropna().rolling(n).rank(pct=True)
            f=rank.reindex(b.index,method="ffill")
            extreme=(f<=.10) if side==1 else (f>=.90)
            reset=(f>.50) if side==1 else (f<.50)
            yield "H-068",f"settled_rank_{n}_10pct",cross(extreme),reset
        for label,trnd in ctx.items():
            trend_up=side*trnd.reindex(b.index,method="ffill")>0
            yield "H-085",f"htf_{label}_ma{n}_continuation",cross(trend_up&ma_trend),~trend_up|(p<ma)
    # Published price/volume detector settings. Minutes are converted into completed bars.
    frame_minutes=int((b.index[1]-b.index[0]).total_seconds()/60) if len(b)>1 else int(b.attrs.get("frame_minutes",1))
    for hours,vm,pm in [(12,1.25,.03),(24,5,.10),(12,4,.05)]:
        n=hours*60//frame_minutes;av=c.shift().rolling(n).mean()
        vol=v.shift().rolling(n).mean()
        hit=((hi-side*av)/av>pm)&(v>vm*vol)
        yield "H-086",f"published_{hours}h_{vm}_{pm}",cross(hit),side*(c-av)<0



def turns(price, distance):
    """Confirmed directional changes. The turning extremum is never backdated."""
    values = price.to_numpy()
    sizes = distance.to_numpy()
    return pd.Series(turn_values(values,sizes),index=price.index)

@njit
def turn_values(values,sizes):
    state = np.zeros(len(values), dtype=np.int8)
    direction = 0
    peak = trough = np.nan
    for i, (value, threshold) in enumerate(zip(values, sizes)):
        if not np.isfinite(value) or not np.isfinite(threshold) or threshold <= 0:
            direction = 0
            peak = trough = np.nan
            continue
        if not np.isfinite(peak):
            peak = trough = value
        peak = max(peak, value)
        trough = min(trough, value)
        if direction <= 0 and value >= trough + threshold:
            direction, peak = 1, value
        elif direction >= 0 and value <= peak - threshold:
            direction, trough = -1, value
        state[i] = direction
    return state


def additional(b, day, side, ctx, spot_funding):
    c, h, l = b.close, b.high, b.low
    signed = side*c
    hi, lo = (h,l) if side==1 else (-l,-h)
    true_range = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(c.notna())
    atr = wilder(true_range,14)
    panel = ctx.get("cross_prices")
    coin = b.attrs.get("coin")
    prior = day.reindex(b.index,method="ffill")
    day_low = prior.low if side==1 else -prior.high
    day_high = prior.high if side==1 else -prior.low
    for scale in [.5,1.,2.]:
        n = int(20*scale)
        if panel is not None and coin in panel and 'BTCUSDT' in panel and coin != 'BTCUSDT':
            btc = panel.BTCUSDT.reindex(b.index)
            momentum = side*btc.pct_change(n,fill_method=None)
            for lag in (0,1,2):
                trigger = cross(momentum>=.005*scale).shift(lag,fill_value=False)
                yield 'H-070',f'btc_move_{n}_lag{lag}',trigger & momentum.gt(0),momentum.lt(0)
        if panel is not None and coin in panel and len(panel.columns)>=2:
            returns = panel.pct_change(n,fill_method=None)
            ranks = returns.rank(axis=1,ascending=side<0,method='min')
            complete = returns.notna().all(axis=1)
            for cut in (1,2):
                if cut>=len(panel.columns):continue
                for direction in ('strength','reversal'):
                    chosen = ranks[coin]<=cut if direction=='strength' else ranks[coin]>len(panel.columns)-cut
                    hit=(chosen&complete).reindex(b.index,fill_value=False)
                    yield 'H-078',f'rank_{n}_{cut}_{direction}',cross(hit),~hit
        if spot_funding is not None:
            settlements = spot_funding.index
            # At the first completed bar since the exact publication, including millisecond offsets.
            counts = settlements.searchsorted(b.index,side='right')
            delta=b.index[1]-b.index[0] if len(b)>1 else pd.Timedelta(minutes=b.attrs.get("frame_minutes",1))
            before = settlements.searchsorted(b.index-delta,side='right')
            event = pd.Series(counts>before,index=b.index)
            for direction in (1,-1):
                move=side*direction*c.pct_change(n,fill_method=None)
                yield 'H-071',f'settled_{n}_{direction}',event & move.gt(0),move.lt(0)
        high = hi.shift().rolling(n).max()
        low = lo.shift().rolling(n).min()
        move = signed.diff()
        prior_move = move.shift().rolling(n).std()
        fast_up = cross(move>prior_move*2)
        fast_down = cross(move<-prior_move*2)
        breakout = cross(signed>high)
        breakdown = cross(signed<low)
        volume_jump = cross(b.volume>b.volume.shift().rolling(n).median()*2)
        vote = (fast_up.astype(int)-fast_down.astype(int)+breakout.astype(int)-breakdown.astype(int)+volume_jump.astype(int)*np.sign(move)).rolling(n).sum()
        yield 'H-080',f'closed_price_volume_events_{n}',cross(vote>=3),vote<=0
        for label, small in [('atr',atr.shift()*scale),('pct',c.shift()*.005*scale)]:
            major = turns(c,small*4)*side
            minor = turns(c,small)*side
            yield 'H-081',f'resume_{label}_{scale}',(major==1)&(minor.shift()==-1)&(minor==1), (minor<0)|(major<0)
            yield 'H-082',f'counter_{label}_{scale}',(major==-1)&(minor.shift()==-1)&(minor==1), (minor<0)|(major>0)
        # Kline-only source branch of the stop-pool family: two confirmed lows at a common level.
        pivot = lo.shift(2).where((lo.shift(2)<lo.shift(4))&(lo.shift(2)<lo.shift(3))&(lo.shift(2)<lo.shift())&(lo.shift(2)<lo))
        last = pivot.ffill().shift()
        equal = pivot.where((pivot-last).abs()<=atr*.125*scale).ffill().shift()
        yield 'H-084',f'equal_level_fade_{scale}',cross((lo<equal)&(signed>equal)),signed<equal
        top = hi.shift(2).where((hi.shift(2)>hi.shift(4))&(hi.shift(2)>hi.shift(3))&(hi.shift(2)>hi.shift())&(hi.shift(2)>hi))
        upper_equal = top.where((top-top.ffill().shift()).abs()<=atr*.125*scale).ffill().shift()
        yield 'H-084',f'equal_level_follow_{scale}',cross(signed>upper_equal),signed<upper_equal
        med=b.volume.shift().rolling(n).median()
        yield 'H-087',f'L01.1_prior_day_{scale}',cross((lo<day_low-.25*scale*atr)&(signed>=day_low+.125*scale*atr)&(b.volume>=med*1.5)),signed<day_low
        dr=side*day.close
        trend=(dr>dr.rolling(n).mean())&(dr.rolling(n).mean()>dr.rolling(2*n).mean())
        tr=trend.reindex(b.index,method='ffill')
        change=signed.diff()
        gain=wilder(change.clip(lower=0),14)
        loss=wilder(-change.clip(upper=0),14)
        rsi=100*gain/(gain+loss)
        yield 'H-087',f'L04.1_daily_rsi_{n}',tr&cross(rsi>30),rsi<30
        ma=signed.rolling(n).mean()
        yield 'H-087',f'L07.1_daily_pullback_{n}',cross(tr&(lo<=ma)&(signed>=ma+.125*atr)),signed<ma
        er=(signed-signed.shift(n)).abs()/signed.diff().abs().rolling(n).sum()
        channel=hi.shift().rolling(n).max()
        midpoint=(channel+low)/2
        hit=(er.shift()<=.3)&(lo<=low+.125*scale*atr)&(signed>=low+.125*scale*atr)&(signed<midpoint)
        yield 'H-087',f'L06.1_range_{scale}',cross(hit),(er>.5)|(signed<low)|(signed>=midpoint)
        width=c.rolling(n).std()/c.rolling(n).mean()
        narrow=width<width.shift().rolling(n).median()*.75
        hit=(narrow.shift().rolling(3).sum()==3)&(signed>high+.125*scale*atr)&(b.volume>1.5*med)
        frozen=high.where(cross(hit)).ffill()
        yield 'H-087',f'L06.2_squeeze_{scale}',cross(hit),signed<frozen
        # Retest after a prior-day break, using only observations from the current UTC day.
        dates=b.index.normalize()
        crosses=(signed>day_high+.125*scale*atr)&(signed.shift()<=day_high)
        invalid=(signed<day_high-.125*scale*atr)
        order=pd.Series(np.arange(len(b)),index=b.index)
        last_break=order.where(crosses).groupby(dates).ffill().shift().where(dates==pd.Series(dates,index=b.index).shift())
        last_invalid=order.where(invalid).groupby(dates).ffill().fillna(-1)
        retest=(order-last_break<=n)&(last_break>last_invalid)&((lo-day_high).abs()<=.125*scale*atr)&(signed>day_high+.125*scale*atr)
        yield 'H-087',f'L03.1_retest_{scale}',cross(retest),signed<day_high
        # L02 pivot state from completed daily bars; a centre becomes visible two bars later.
        hh=day.high if side==-1 else -day.low
        ll=day.low if side==-1 else -day.high
        hp=hh.shift(2).where((hh.shift(2)>hh.shift(3))&(hh.shift(2)>hh.shift(4))&(hh.shift(2)>hh.shift())&(hh.shift(2)>hh))
        lp=ll.shift(2).where((ll.shift(2)<ll.shift(3))&(ll.shift(2)<ll.shift(4))&(ll.shift(2)<ll.shift())&(ll.shift(2)<ll))
        rising_high=(hp>hp.ffill().shift()).where(hp.notna()).ffill()
        rising_low=(lp>lp.ffill().shift()).where(lp.notna()).ffill()
        rising=((rising_high==True)&(rising_low==True)).reindex(b.index,method='ffill')
        boundary=-lp.ffill().reindex(b.index,method='ffill')
        hit=rising&(signed.shift()<=boundary)&(signed>=boundary+.125*scale*atr)
        yield 'H-087',f'L02.1_daily_break_{scale}',cross(hit),signed<boundary



def signal_set(b,day,side,ctx,spot_funding=None,setup_id=None,variant=None):
    """A specific setup and variant can be replayed using the same generator as the grid."""
    if b.empty:return
    local_ctx={k:v for k,v in ctx.items() if k!='cross_prices'}
    for family,key,entry,exit_rule in itertools.chain(
        original_set(b,day,side,local_ctx,spot_funding),
        additional(b,day,side,ctx,spot_funding)
    ):
        if (setup_id is None or setup_id==family) and (variant is None or variant==key):
            yield family,key,entry,exit_rule
