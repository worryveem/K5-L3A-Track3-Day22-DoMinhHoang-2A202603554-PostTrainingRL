"""Build default GRPO and DAPO trainer configuration."""
import json
from pathlib import Path
def build_profile(name,out_dir,seed=22):
    if name not in ("grpo","dapo") or not isinstance(out_dir,str) or not out_dir or isinstance(seed,bool) or not isinstance(seed,int) or seed<0: raise ValueError("invalid profile")
    fields=json.loads(Path("tests/fixtures/cp3/profile_fields.json").read_text(encoding="utf-8")); cfg=dict(fields,output_dir=out_dir,seed=seed,fp16=False,bf16=False)
    cfg.update(loss_type="grpo" if name=="grpo" else "dapo",epsilon=.2,epsilon_high=.2 if name=="grpo" else .28,mask_truncated_completions=name=="dapo")
    return cfg
def reward_setup(name):
    if name not in ("grpo","dapo"): raise ValueError("invalid profile")
    names=["correctness_reward","format_reward"] + (["overlong_penalty"] if name=="dapo" else [])
    return names,[1.0]*len(names)
