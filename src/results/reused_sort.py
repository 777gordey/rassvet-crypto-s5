"""Preserve original stable control order and RNG while reusing fold-local sorting."""
from collections import OrderedDict
import numpy as np
from control_pool import ControlPool

class FilteredRank:
    def __init__(self, base, valid, removed, starts):
        self.base = base
        self.valid = valid
        self.removed = removed
        self.starts = starts

    def __getitem__(self, index):
        group = self.base.groups[index]
        group_safe = group.clip(min=0)
        orig = self.base.start[group_safe] + self.base.rank[index]
        rank = orig - np.searchsorted(self.removed, orig) - self.starts[group_safe]
        return np.where(self.valid[index] & (group >= 0), rank, -1)

class SortedFold:
    def __init__(self, groups):
        self.base = ControlPool(np.arange(len(groups)), groups)
        self.last = None

    def filter(self, valid, invalid_indices):
        base = self.base
        negative = invalid_indices[base.groups[invalid_indices] >= 0]
        if not len(negative):
            return base
        if self.last is not None and np.array_equal(negative, self.last[0]):
            return self.last[1]
        dead_groups = base.groups[negative]
        removed = np.sort(base.start[dead_groups] + base.rank[negative])
        result = ControlPool.__new__(ControlPool)
        result.groups = base.groups
        result.count = base.count - np.bincount(dead_groups, minlength=len(base.count))
        result.start = np.r_[0, np.cumsum(result.count)[:-1]]
        result.pool = base.pool[valid[base.pool]]
        result.rank = FilteredRank(base, valid, removed, result.start)
        self.last = (negative, result)
        return result

class ReusedPools:
    def __init__(self):
        self.by_schedule = OrderedDict()

    def __call__(self, folds, net, stop):
        key = id(folds)
        if key not in self.by_schedule:
            if len(self.by_schedule) >= 2:
                self.by_schedule.popitem(last=False)
            self.by_schedule[key] = (folds, [(SortedFold(hour), SortedFold(vol)) for _,_,_,_,_,_,hour,vol in folds])
        self.by_schedule.move_to_end(key)
        source, bases = self.by_schedule[key]
        assert source is folds
        packets = []
        for (f,a,b,c,bound,end,hour,vol), (hbase,vbase) in zip(folds,bases):
            valid = np.isfinite(net[b:c]) & (stop[b:c] < end)
            missing = np.flatnonzero(~valid)
            packets.append((f,a,b,c,bound,end,hbase.filter(valid,missing),vbase.filter(valid,missing)))
        return packets
