"""Split tasks and calibrate offline group sampling."""


import ast, hashlib, json, math, re
from rlvr.prompting import prompt_hash

def expr_fingerprint(expr: str) -> str:
    if not isinstance(expr, str): raise TypeError("expr must be str")
    try: node=ast.parse(expr, mode="eval").body
    except (SyntaxError, ValueError): raise ValueError("invalid expression")
    def canon(n):
        if isinstance(n, ast.Constant) and type(n.value) is int: return str(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant) and type(n.operand.value) is int: return str(-n.operand.value)
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult):
            op={ast.Add:"+",ast.Sub:"-",ast.Mult:"*"}[type(n.op)]; a,b=canon(n.left),canon(n.right)
            if op in "+*": a,b=sorted((a,b))
            return f"({a}{op}{b})"
        raise ValueError("unsupported expression")
    return canon(node)

def build_splits(rows, heldout_families):
    if not isinstance(rows,list) or not isinstance(heldout_families,(tuple,list)) or any(not isinstance(x,str) or not x for x in heldout_families): raise ValueError("invalid input")
    out={k:[] for k in ("train_pool","dev","heldout")}; seen_id=set(); seen_prompt=set(); seen_expr=set()
    def valid(r):
        return isinstance(r,dict) and all(isinstance(r.get(k),str) and r[k] for k in ("id","family","expr")) and isinstance(r.get("prompt"),list) and r.get("split") in ("train_pool","dev","heldout")
    if any(not valid(r) for r in rows): raise ValueError("invalid row")
    ordered=sorted(rows,key=lambda r:(r['id'], {"heldout":0,"dev":1,"train_pool":2}.get("heldout" if r['family'] in heldout_families else r['split'],3),json.dumps(r,ensure_ascii=False,sort_keys=True)))
    for r in ordered:
        sp="heldout" if r['family'] in heldout_families else r['split']
        ph=prompt_hash(r['prompt']); ef=expr_fingerprint(r['expr'])
        if r['id'] in seen_id or ph in seen_prompt or ef in seen_expr: continue
        out[sp].append(dict(r)); seen_id.add(r['id']); seen_prompt.add(ph); seen_expr.add(ef)
    return out

def zero_std_prob(p,G):
    if isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 or isinstance(G,bool) or not isinstance(G,int) or G<1: raise ValueError("invalid p or G")
    return p**G+(1-p)**G

def _valid_passrates(rows):
    if not isinstance(rows,list): raise ValueError("passrates must be list")
    seen=set()
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('id'),str) or not r['id'] or not isinstance(r.get('family'),str) or not r['family'] or isinstance(r.get('c'),bool) or not isinstance(r.get('c'),int) or not 0<=r['c']<=8 or ('n' in r and (isinstance(r['n'],bool) or r['n']!=8)): raise ValueError("invalid passrate")
        if r['id'] in seen: raise ValueError("duplicate id")
        seen.add(r['id'])

def select_training_ids(passrates,n=240,lo=1,hi=7,per_family=True):
    if any(isinstance(x,bool) or not isinstance(x,int) for x in (n,lo,hi)) or n<0 or not 0<=lo<=hi<=8 or not isinstance(per_family,bool): raise ValueError("invalid arguments")
    _valid_passrates(passrates); eligible=[r for r in passrates if lo<=r['c']<=hi]
    if len(eligible)<n: raise ValueError("not enough eligible rows")
    eligible.sort(key=lambda r:(abs(r['c']-4),r['id']))
    if not per_family: return [r['id'] for r in eligible[:n]]
    fam={}
    for r in eligible: fam.setdefault(r['family'],[]).append(r['id'])
    result=[]
    while len(result)<n:
        progressed=False
        for f in sorted(fam):
            if fam[f]: result.append(fam[f].pop(0)); progressed=True
            if len(result)==n: break
        if not progressed: break
    return result

def predict_zero_std(passrates,ids,G=8):
    _valid_passrates(passrates)
    if not isinstance(ids,list) or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=len(ids): raise ValueError("invalid ids")
    m={r['id']:r['c'] for r in passrates}
    if any(i not in m for i in ids): raise ValueError("missing id")
    if not ids: return 0.0
    return sum(zero_std_prob(m[i]/8,G) for i in ids)/len(ids)
