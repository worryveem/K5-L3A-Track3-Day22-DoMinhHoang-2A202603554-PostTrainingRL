"""Conversational reward callbacks for TRL."""
import math
from rlvr.verifiers import verify_final_line, parse_final_line, is_truncated
def _content(c):
    if not isinstance(c,list) or len(c)!=1 or not isinstance(c[0],dict) or not isinstance(c[0].get("content"),str): raise ValueError("invalid completion")
    return c[0]["content"]
def correctness_reward(completions,answer,completion_ids,**kwargs):
    if not all(isinstance(x,list) for x in (completions,answer,completion_ids)) or not(len(completions)==len(answer)==len(completion_ids)): raise ValueError("batch lengths differ")
    max_len=kwargs.get("max_len",128); eos=set()
    if isinstance(max_len,bool) or not isinstance(max_len,int) or max_len<=0: raise ValueError("invalid max_len")
    e=kwargs.get("eos_token_id"); es=kwargs.get("eos_token_ids")
    if e is not None: eos.add(e)
    if es is not None:
        if not isinstance(es,list): raise ValueError("invalid eos ids")
        eos.update(x for x in es if x is not None)
    out=[]
    for c,a,ids in zip(completions,answer,completion_ids):
        text=_content(c)
        if not isinstance(a,str) or not isinstance(ids,list): raise ValueError("invalid row")
        trunc=len(ids)>=max_len and not any(x in eos for x in ids)
        if any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in ids) or any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in eos): raise ValueError("invalid token id")
        out.append(verify_final_line(text,a,trunc))
    return out
def format_reward(completions,**kwargs): return [float(parse_final_line(_content(c)) is not None) * .1 for c in completions]
def overlong_penalty(completion_ids,max_len=128,cache=16,**kwargs):
    if isinstance(max_len,bool) or not isinstance(max_len,int) or isinstance(cache,bool) or not isinstance(cache,int) or max_len<1 or not 1<=cache<=max_len or not isinstance(completion_ids,list): raise ValueError("invalid parameters")
    start=max_len-cache; out=[]
    for ids in completion_ids:
        if not isinstance(ids,list) or any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in ids): raise ValueError("invalid token ids")
        L=len(ids); out.append(0.0 if L<=start else max(-1.0,-(L-start)/cache))
    return out
