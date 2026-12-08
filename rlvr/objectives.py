"""Scalar exercises for grouped policy objectives."""
import math
def _num(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def _std(xs):
    if len(xs)<2:return 0.0
    m=sum(xs)/len(xs); return math.sqrt(sum((x-m)**2 for x in xs)/(len(xs)-1))
def group_advantages(rewards,G,scale="group",eps=1e-4):
    if isinstance(G,bool) or not isinstance(G,int) or G<=0 or not isinstance(rewards,list) or len(rewards)%G or any(not _num(x) for x in rewards) or not _num(eps) or eps<0 or scale not in ("group","batch","none"): raise ValueError("invalid arguments")
    if not rewards:return [],0.0
    bs=_std(rewards); out=[]; zero=0; ng=0
    for i in range(0,len(rewards),G):
        g=rewards[i:i+G]; mean=sum(g)/G; sg=_std(g); denom=sg if scale!="batch" else bs; zero+=denom<=1e-8; ng+=1
        d=1.0 if scale=="none" else denom+eps
        out.extend([(x-mean)/d if d else 0.0 for x in g])
    return out,zero/ng
def clipped_token_loss(ratio,adv,eps_low=.2,eps_high=None):
    if not _num(ratio) or ratio<0 or not _num(adv) or not _num(eps_low) or eps_low<0 or (eps_high is not None and (not _num(eps_high) or eps_high<0)): raise ValueError("invalid arguments")
    hi=eps_low if eps_high is None else eps_high; cr=min(max(ratio,1-eps_low),1+hi); return -min(ratio*adv,cr*adv)
def aggregate_loss(per_token,mask,loss_type):
    if loss_type not in ("grpo","dapo") or not isinstance(per_token,list) or not isinstance(mask,list) or len(per_token)!=len(mask): raise ValueError("invalid batch")
    sums=[]; vals=[]
    for losses,masks in zip(per_token,mask):
        if not isinstance(losses,list) or not isinstance(masks,list) or len(losses)!=len(masks) or any(not _num(x) for x in losses) or any(type(m) is not int or m not in (0,1) for m in masks): raise ValueError("invalid row")
        kept=[x for x,m in zip(losses,masks) if m]; sums.append(sum(kept)/len(kept) if kept else 0.0); vals.extend(kept)
    return sum(sums)/len(sums) if loss_type=="grpo" and sums else (sum(vals)/len(vals) if vals else 0.0)
