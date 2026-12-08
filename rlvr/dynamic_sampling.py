"""Online Dynamic Sampling planner."""
import math
def _finite(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def is_signal_group(rewards,tol=1e-6):
    if not isinstance(rewards,list) or len(rewards)<2 or any(not _finite(x) for x in rewards) or not _finite(tol) or tol<0: raise ValueError("invalid group")
    return max(rewards)-min(rewards)>tol
class DynamicSampler:
    def __init__(self,need,max_rounds=3,tol=1e-6):
        if isinstance(need,bool) or not isinstance(need,int) or need<=0 or isinstance(max_rounds,bool) or not isinstance(max_rounds,int) or max_rounds<=0 or not _finite(tol) or tol<0: raise ValueError("invalid sampler")
        self.need,self.max_rounds,self.tol=need,max_rounds,tol; self.rounds=0; self.groups_generated=0; self._kept=[]; self._spare=[]
    def done(self): return len(self._kept)>=self.need or self.rounds>=self.max_rounds
    def missing(self): return max(0,self.need-len(self._kept))
    def offer(self,group_rewards):
        if self.done(): raise RuntimeError("sampling already done")
        if not isinstance(group_rewards,list): raise ValueError("groups must be list")
        kept=[]; base=self.groups_generated
        for i,g in enumerate(group_rewards):
            signal=is_signal_group(g,self.tol); idx=base+i
            if signal and len(self._kept)<self.need: self._kept.append(idx); kept.append(idx)
            elif not signal: self._spare.append(idx)
        self.rounds+=1; self.groups_generated+=len(group_rewards); return kept
    def take(self):
        if not self.done(): raise RuntimeError("sampling not done")
        return {"kept":list(self._kept[:self.need]),"filled":list(self._spare[:max(0,self.need-len(self._kept))]),"rounds":self.rounds,"groups_generated":self.groups_generated,"need":self.need,"signal_rate":len(self._kept[:self.need])/self.need}
