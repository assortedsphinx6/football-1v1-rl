"""Single-use official CLI harness. Each fit gets a separate interaction receipt."""
import sys
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import gymnasium as gym
from stable_baselines3 import PPO,SAC
from football_rl import offline_learning as learning
from football_rl.env import FootballEnv,Scenario
from football_rl.offline_data import write_json,file_hash,load_frozen
from football_rl.ppo_actions import TransformedPPO

ROOT=Path("artifacts/m4-mixed-paired-v1")
DATA=ROOT/"dataset-01"
OUT=ROOT/"official-fits-01"
MAN="1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b"
def execute():
    _,m=load_frozen(DATA,MAN)
    assert m["array_sha256"]=="6639203c371447b114540ed91bcb2e6633a4827d7ddc26584a05d2a03592d450"
    assert m["partition_hashes"]==dict(train="84371926b97bd2aa36d3d1f8ae773d0cd93b9ead74cd8be5ee5f68620c6abad9",validation="e16f15b32e276fdc4b8133ff03d57497504b7702d278442a32ca6242bd80109a")
    assert file_hash(DATA/"transitions.npz")=="9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2"
    OUT.mkdir(exist_ok=False)
    for seed in range(3):
        for method in ("bc","iql"):
            name=f"{method}-s{seed}"
            counts={}
            def trap(obj,attr):
                key=obj.__name__+"."+attr
                counts[key]=0
                def forbidden(*args,**kwargs):
                    counts[key]+=1
                    raise RuntimeError(key)
                stack.enter_context(patch.object(obj,attr,forbidden))
            start=perf_counter()
            try:
                with ExitStack() as stack:
                    for obj,attrs in [(FootballEnv,("__init__","reset","step")),(Scenario,("__init__","from_id")),(gym,("make","make_vec")),(gym.envs.registration,("make","make_vec")),(PPO,("learn","train")),(SAC,("learn","train")),(TransformedPPO,("learn","train"))]:
                        for a in attrs:trap(obj,a)
                    for mod in ["evaluation","training","official","offline_collect","behavior_diagnostics","action_profiles"]:
                        module=import_module("football_rl."+mod)
                        for a in ("evaluate","rollout","collect","train_run","train_cell","final_evaluation","baseline_development","profile"):
                            if hasattr(module,a):trap(module,a)
                    learning.main(["--authorize-official-fit","--dataset",str(DATA),"--manifest-sha256",MAN,"--method",method,"--seed",str(seed),"--output",str(OUT/name)])
                    assert not any(counts.values())
            finally:
                write_json(OUT/(name+"-isolation.json"),dict(name=name,seconds=perf_counter()-start,calls=counts))
            print(name,flush=True)
if __name__=="__main__" and sys.argv[1:]==["--authorize-six-official-fits"]:
    execute()
