"""Pass-at-k and paired, family-stratified intervals."""
import math, random
def pass_at_k(n,c,k):
    if any(isinstance(x,bool) or not isinstance(x,int) for x in (n,c,k)) or n<1 or not 1<=k<=n or not 0<=c<=n: raise ValueError("invalid n,c,k")
    if n-c<k:return 1.0
    return 1-math.comb(n-c,k)/math.comb(n,k)
def paired_bootstrap(a,b,families,iters=2000,seed=2209):
    if not isinstance(a,dict) or not isinstance(b,dict) or not isinstance(families,dict) or not a or set(a)!=set(b) or set(a)!=set(families) or any(not isinstance(i,str) for i in a) or any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for x in list(a.values())+list(b.values())) or any(not isinstance(x,str) or not x for x in families.values()) or isinstance(iters,bool) or not isinstance(iters,int) or iters<=0 or isinstance(seed,bool) or not isinstance(seed,int): raise ValueError("invalid bootstrap inputs")
    ids={f:sorted(i for i in a if families[i]==f) for f in sorted(set(families.values()))}; delta={i:a[i]-b[i] for i in a}; rng=random.Random(seed); samples=[]
    for _ in range(iters):
        draw=[]
        for f in ids:
            group=ids[f]; draw.extend(delta[group[rng.randrange(len(group))]] for _ in group)
        samples.append(sum(draw)/len(draw))
    samples.sort(); lo=math.ceil(.025*iters)-1; hi=math.ceil(.975*iters)-1
    return sum(delta.values())/len(delta),samples[lo],samples[hi]
def summarize(rows,k_list=(1,4)):
    if not isinstance(rows,list): raise ValueError("rows must be list")
    if not rows:return {}
    if not isinstance(k_list,(list,tuple)) or len(set(k_list))!=len(k_list) or any(isinstance(k,bool) or not isinstance(k,int) or k<=0 for k in k_list): raise ValueError("invalid k_list")
    grouped={}; seen=set()
    for r in rows:
        if not isinstance(r,dict): raise ValueError("invalid row")
        for key in ("checkpoint","family","id"):
            if not isinstance(r.get(key),str) or not r[key]: raise ValueError("invalid string field")
        si=r.get("sample_idx"); correct=r.get("correct"); length=r.get("length")
        if isinstance(si,bool) or not isinstance(si,int) or si<0 or type(r.get("greedy")) is not bool or type(r.get("formatted")) is not bool or type(r.get("truncated")) is not bool or type(correct) is not int or correct not in (0,1) or isinstance(length,bool) or not isinstance(length,int) or length<0: raise ValueError("invalid row fields")
        key=(r['checkpoint'],r['id']); pair=(key,si)
        if pair in seen: raise ValueError("duplicate sample")
        seen.add(pair); d=grouped.setdefault(key,{"family":r['family'],"rows":[]})
        if d['family']!=r['family']: raise ValueError("id has multiple families")
        d['rows'].append(r)
    cps=sorted({r['checkpoint'] for r in rows}); result={}
    def stats(rs):
        ids={}
        for r in rs:
            if not r['greedy']: ids.setdefault(r['id'],[]).append(r['correct'])
        if any(not any(x['greedy'] for x in grouped[(cp,i)]['rows']) for i in ids for cp in [rs[0]['checkpoint']]): raise ValueError("missing greedy")
        if any(not (1<=k<=len(v)) for k in k_list for v in ids.values()): raise ValueError("k exceeds samples")
        return {**{f"pass_at_{k}":sum(pass_at_k(len(v),sum(v),k) for v in ids.values())/len(ids) for k in k_list},"greedy_accuracy":sum(r['correct'] for r in rs if r['greedy'])/sum(r['greedy'] for r in rs),"format_rate":sum(r['formatted'] for r in rs)/len(rs),"truncation_rate":sum(r['truncated'] for r in rs)/len(rs),"mean_length":sum(r['length'] for r in rs)/len(rs)}
    for cp in cps:
        cr=[r for r in rows if r['checkpoint']==cp]; result[cp]=stats(cr); result[cp]['by_family']={f:stats([r for r in cr if r['family']==f]) for f in sorted({r['family'] for r in cr})}
    return result
