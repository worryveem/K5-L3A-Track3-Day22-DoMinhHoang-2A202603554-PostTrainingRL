"""Integer and final-line verifiers."""
import re, math
_CAN=re.compile(r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)\Z",re.ASCII)
_LABEL=re.compile(r"^\s*\u0110\u00e1p s\u1ed1:")
def weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str): return 0.0
    nums = re.findall(r"-?[0-9]+", text)
    try: return float(bool(nums) and int(nums[-1]) == int(answer))
    except ValueError: return 0.0

def verify_integer(text,answer):
    if not isinstance(text,str) or not isinstance(answer,str): return 0.0
    s=text.strip()
    return float(bool(_CAN.fullmatch(s) and _CAN.fullmatch(answer) and s==answer))
def parse_final_line(text):
    if not isinstance(text,str): return None
    lines=text.splitlines(); nonblank=[x for x in lines if x.strip()]
    if not nonblank: return None
    if sum(bool(_LABEL.match(x)) for x in lines)!=1: return None
    line=nonblank[-1]; m=re.fullmatch(r"\u0110\u00e1p s\u1ed1: (0|-[1-9][0-9]*|[1-9][0-9]*)",line,flags=re.ASCII)
    if not m: return None
    try: return int(m.group(1))
    except ValueError: return None
def verify_final_line(text,answer,truncated=False):
    if not isinstance(answer,str) or not _CAN.fullmatch(answer) or not isinstance(truncated,bool) or truncated: return 0.0
    value=parse_final_line(text)
    return float(value is not None and str(value)==answer)
def is_truncated(completion_ids,eos_token_id,max_len):
    if not isinstance(completion_ids,list) or isinstance(eos_token_id,bool) or not isinstance(eos_token_id,int) or eos_token_id<0 or isinstance(max_len,bool) or not isinstance(max_len,int) or max_len<=0 or any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in completion_ids): raise ValueError("invalid token data")
    return len(completion_ids)>=max_len and eos_token_id not in completion_ids
