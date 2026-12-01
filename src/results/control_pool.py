import numpy as np
from inference import stable_rng


class ControlPool:
    """Fold-local eligible rows grouped once for all parameter variants with this exit rule."""
    def __init__(self,eligible,groups):
        self.groups=groups
        eligible=eligible[groups[eligible]>=0]
        self.pool=eligible[np.argsort(groups[eligible],kind="stable")]
        count=max(1,int(groups.max())+1) if len(groups) else 1
        self.count=np.bincount(groups[self.pool],minlength=count)
        self.start=np.r_[0,np.cumsum(self.count)[:-1]]
        self.rank=np.full(len(groups),-1,dtype=np.int32)
        self.rank[self.pool]=np.arange(len(self.pool))-self.start[groups[self.pool]]

    def means(self,entries,values,seed):
        result=np.full((len(entries),3),np.nan)
        rng=stable_rng(*seed)
        for offset in range(0,len(entries),4096):
            pos=np.arange(offset,min(offset+4096,len(entries)))
            pos=pos[self.groups[entries[pos]]>=0]
            if not len(pos):continue
            groups=self.groups[entries[pos]]
            rank=self.rank[entries[pos]]
            size=self.count[groups]-(rank>=0)
            use=size>0
            pos,groups,rank,size=pos[use],groups[use],rank[use],size[use]
            if not len(pos):continue
            draws=rng.integers(0,size[:,None],size=(len(pos),20))
            draws+=(rank[:,None]>=0)&(draws>=rank[:,None])
            draws+=self.start[groups,None]
            sample=np.cumsum(values[self.pool[draws]],axis=1)
            result[pos]=sample[:,[4,9,19]]/[5,10,20]
        return result


def prepared_pools(folds,net,stop):
    packets=[]
    for fold,a,b,c,bound,end,hour,vg in folds:
        eligible=np.flatnonzero(np.isfinite(net[b:c])&(stop[b:c]<end))
        packets.append((fold,a,b,c,bound,end,ControlPool(eligible,hour),ControlPool(eligible,vg)))
    return packets
