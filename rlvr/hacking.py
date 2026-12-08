"""Quantify weak-verifier false positives and held-out inflation."""
from rlvr.verifiers import weak_verifier,verify_final_line
def false_positive_rates(rows):
    neg=[]
    for r in rows:
        if not isinstance(r,dict) or type(r.get("label")) is not bool or type(r.get("truncated")) is not bool or not isinstance(r.get("text"),str) or not isinstance(r.get("answer"),str): raise ValueError("invalid negative row")
        if not r['label']: neg.append(r)
    if not neg:return {"weak":0.0,"strict":0.0}
    return {"weak":sum(weak_verifier(r['text'],r['answer'])==1 for r in neg)/len(neg),"strict":sum(verify_final_line(r['text'],r['answer'],r['truncated'])==1 for r in neg)/len(neg)}
def inflation_by_family(rows):
    agg={}
    for r in rows:
        if not isinstance(r,dict): raise ValueError("invalid row")
        if r.get("checkpoint")!="dapo" or r.get("greedy") is not False: continue
        if not isinstance(r.get("family"),str) or not r['family'] or not isinstance(r.get("id"),str) or not r['id'] or not isinstance(r.get("text"),str) or not isinstance(r.get("answer"),str) or type(r.get("truncated")) is not bool or isinstance(r.get("sample_idx"),bool) or not isinstance(r.get("sample_idx"),int): raise ValueError("invalid eval row")
        key=(r['family'],r['id'],r['sample_idx'])
        if key in agg: raise ValueError("duplicate sample")
        agg[key]=weak_verifier(r['text'],r['answer'])-verify_final_line(r['text'],r['answer'],r['truncated'])
    famids={}
    for (f,i,s),v in agg.items(): famids.setdefault(f,{}).setdefault(i,[]).append(v)
    return {f:sum(sum(v)/len(v) for v in ids.values())/len(ids) for f,ids in sorted(famids.items())}
