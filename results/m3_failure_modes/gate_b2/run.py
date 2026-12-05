"""Gate B2. Run once in a fresh scratch cwd, passing a fresh output path and official-01 ZIP root."""
import base64
import csv
import hashlib
import io
import json
import os
import platform
import resource
import shlex
import signal
import sys
import time
import zipfile
from contextlib import ExitStack
from importlib.metadata import distribution, version
from pathlib import Path
from unittest.mock import patch

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[3]
OUT, ZIP_ROOT = (Path(arg).resolve() for arg in sys.argv[1:])
DATA = ROOT / "results/m4_dataset"
OFFICIAL = ROOT / "results/m3_official"
N, K, BATCH = 9245, 8, 512
SEED = 3316507
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"
os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", MPLCONFIGDIR=str(Path.cwd()/"mpl"))
sys.path.insert(0, str(ROOT / "src"))
counters = dict(endpoint_loads=0, deterministic_rows=0, mirror_rows=0, stochastic_draws=0,
                ppo_value_rows=0, sac_recorded_q_pairs=0, sac_sampled_q_pairs=0,
                fresh_ids=0, validation_rows=0, final_bank_rows=0)
checks = dict(status="in progress", counts=counters, forbidden_calls={}, endpoints={})
provenance = dict(command=shlex.join(sys.orig_argv), cwd=str(Path.cwd()), executable=sys.executable,
                  platform=platform.platform(), python=platform.python_version(),
                  section_I_commit="86b8d09d66433b784c3b7de793a7778e1032d868",
                  accepted_B1="a5a0eca886d70e7cf4ac2955f12b09e99036c721",
                  inputs_before={}, generator_seed=SEED, draw_shape=[N,K,2],
                  draws_order="CPU torch.randn, contiguous float32 [ascending row, draw, component]",
                  batch_rows=BATCH, limits=dict(workers=1, threads=1, seconds=900, rss_bytes=2**31))
files = {}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def limits(*_):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    checks.update(peak_rss_bytes=rss, elapsed_seconds=time.monotonic()-START)
    need(rss < 2**31 and checks["elapsed_seconds"] < 900, "resource cap")


def receipt():
    for name, obj in (("checks", checks), ("provenance", provenance)):
        tmp = OUT / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(OUT / (name + ".json"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def auth(path, expected, label=None):
    key = label or str(path.relative_to(ROOT))
    actual = digest(path.read_bytes())
    provenance["inputs_before"][key] = actual
    files[key] = path
    need(actual == expected, "digest " + key)


def read(path):
    return json.loads(path.read_bytes())


def authenticate():
    auth(OFFICIAL/"set.json", "26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a")
    catalog = read(OFFICIAL/"set.json")
    auth(OFFICIAL/"provenance.json", catalog["provenance_sha256"])
    m3 = read(OFFICIAL/"provenance.json")
    for key, h in m3["source_sha256"].items():
        auth(ROOT/key, h)
    auth(DATA/"manifest.json", "1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b")
    m4 = read(DATA/"manifest.json")
    for key, h in m4["files"].items():
        auth(DATA/key, h)
    auth(ROOT/"src/football_rl/offline_data.py", m4["provenance"]["source_hashes"]["offline_data.py"])
    records = {}
    for name, h in sorted(catalog["runs"].items()):
        auth(OFFICIAL/name/"run.json", h)
        r = read(OFFICIAL/name/"run.json")
        key = "official-01/" + name + "/" + r["checkpoint"]
        auth(ZIP_ROOT/name/r["checkpoint"], r["checkpoint_sha256"], key)
        records[name] = r
    need(len(records)==6, "six official endpoints")
    sb3 = distribution("stable-baselines3")
    wheel = {str(p):p for p in sb3.files}
    record_key = next(k for k in wheel if k.endswith(".dist-info/RECORD"))
    auth(sb3.locate_file(record_key), "63c7c6778457a626b691c15292de632da5093d9022657cb99d94dff9451693d0",
         "site-packages/"+record_key)
    for k,p in wheel.items():
        if k.startswith("stable_baselines3/") and k.endswith(".py"):
            h = base64.urlsafe_b64decode(p.hash.value+"==").hex()
            auth(sb3.locate_file(p), h, "site-packages/"+k)
    need(sum(k.startswith("site-packages/stable_baselines3/") for k in files)==64, "SB3 source inventory")
    versions = {k:version(k) for k in m4["provenance"]["versions"]}
    need(versions == m4["provenance"]["versions"] and sys.version_info[:2]==(3,11), "pinned runtime")
    provenance.update(versions=versions, script_sha256=digest(Path(__file__).read_bytes()),
                      official_zip_root=str(ZIP_ROOT), thread_environment={k:os.environ[k] for k in THREADS})
    return read(ROOT/"configs/m3_official.json"), records


def dataset(cfg):
    from football_rl.offline_data import array_hash, BEHAVIORS
    with np.load(DATA/"transitions.npz", allow_pickle=False) as bank:
        split = bank["split"]
        rows = np.flatnonzero(split==0)
        ids = bank["scenario_id"]
        parts = dict(read(DATA/"partition.json"))
        need(all(parts[int(s)]==p for s,p in zip(ids,split,strict=True)), "split crossing")
        d = {k:bank[k][rows] for k in bank.files}
    train_hash = array_hash(d)
    need(train_hash == "84371926b97bd2aa36d3d1f8ae773d0cd93b9ead74cd8be5ee5f68620c6abad9", "train digest")
    row_hash = digest(rows.astype("<i8").tobytes())
    need(row_hash == "98b2160d681296290953e13787f8549e2b787b34a799b7eed5c7245e124730a1", "row order")
    need(len(rows)==N and len(np.unique(d["scenario_id"]))==96 and len(np.unique(d["episode"]))==240,
         "train dimensions")
    ep = [e for e in read(DATA/"episodes.json") if e["split"]=="train"]
    need(len(ep)==240 and all((d["episode"]==e["episode"]).sum()==e["rows"] for e in ep), "episode lengths")
    obs = d["obs"]
    phase = obs[:,12]
    need(np.array_equal(np.bincount(phase.astype(int)), [7990,1255]), "incoming phases")
    fields = cfg["observation"]["fields"]
    scales = cfg["observation"]["scales"]
    need(scales == [25,12,6,6,25,12,4.5,4.5,25,12,25,25,1,8] and
         fields[4:10] == ["keeper_x","keeper_y","keeper_vx","keeper_vy","ball_x","ball_y"]
         and [i for i,f in enumerate(fields) if f.endswith(("_y","_vy"))]==[1,3,5,7,9,11]
         and cfg["pitch"]["keeper_speed"]==4.5, "physical geometry")
    physical = obs.astype(float)*scales
    delta = physical[:,8:10]-physical[:,4:6]
    length = np.linalg.norm(delta,axis=1)
    direction = np.zeros_like(delta)
    valid = length>0
    direction[valid] = delta[valid]/length[valid,None]
    resets = d["step"]==0
    need(np.allclose(physical[resets,4:6],cfg["pitch"]["keeper_start"],atol=1e-5,rtol=0)
         and (physical[resets,6:8]==0).all() and np.allclose(np.linalg.norm(direction[valid],axis=1),1),
         "coordinate reconstruction")
    common = [np.flatnonzero(resets & (d["scenario_id"]==s)) for s in np.unique(d["scenario_id"])]
    common = [ix for ix in common if len(ix)==4]
    need(len(common)==48 and all((obs[ix]==obs[ix[0]]).all() for ix in common), "control reset identities")
    phases = {f"phase{p}":phase==p for p in (0,1)}
    beh = {b:d["behavior"]==i for i,b in enumerate(BEHAVIORS)}
    cells = {b+"/"+p:bm&pm for b,bm in beh.items() for p,pm in phases.items()}
    groups = {"all":np.ones(N,bool), **phases, **beh, **cells}
    for family in (phases,beh,cells):
        need((sum(m.astype(int) for m in family.values())==1).all(),"group row reconciliation")
    provenance.update(train_array_sha256=train_hash, row_index_le_i64_sha256=row_hash,
                      rows=N, episodes=len(ep), starts=96, groups={g:int(m.sum()) for g,m in groups.items()},
                      observation_fields=fields, observation_scales=scales)
    checks["undefined_closing_directions"] = int((~valid).sum())
    return (torch.from_numpy(obs), torch.from_numpy(d["action"]), direction, valid,
            physical[:,6:8], groups, common)


def guards(stack):
    import gymnasium as gym
    from football_rl.env import FootballEnv, Scenario
    from football_rl import offline_data
    from stable_baselines3 import PPO,SAC
    for obj, names in ((FootballEnv, ("__init__","reset","step")), (Scenario, ("__init__","from_id")),
                       (gym, ("make","make_vec")), (gym.envs.registration, ("make","make_vec")),
                       (offline_data, ("schedule",)), (torch.autograd, ("grad","backward")),
                       (torch.Tensor, ("backward",)), (torch.optim.Adam, ("step","__init__")),
                       (PPO, ("load","learn","train")), (SAC, ("load","learn","train")), (torch, ("save",))):
        for method in names:
            key = obj.__name__+"."+method
            checks["forbidden_calls"][key] = 0
            def forbidden(*args, _key=key, **kwargs):
                checks["forbidden_calls"][_key] += 1
                raise RuntimeError("forbidden call "+_key)
            stack.enter_context(patch.object(obj,method,forbidden))


def state_digest(policy, extra):
    h = hashlib.sha256()
    for tensor in [*policy.state_dict().values(),*extra]:
        need(torch.isfinite(tensor).all(),"nonfinite parameter")
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_policy(name, r, cfg, audit):
    from gymnasium.spaces import Box
    from football_rl.ppo_actions import TransformedPolicy
    from stable_baselines3.sac.policies import SACPolicy
    method, seed = name.split("-s")
    ppo = method=="ppo"
    obs_space = Box(np.array(cfg["observation"]["low"],np.float32),np.ones(14,np.float32))
    action_space = Box(-1.,1.,shape=(2,),dtype=np.float32)
    kwargs = dict(cfg[method]["policy_kwargs"])
    with zipfile.ZipFile(ZIP_ROOT/name/r["checkpoint"]) as z:
        meta = json.loads(z.read("data"))
        need(meta["seed"]==int(seed)==r["policy_seed"] and meta["num_timesteps"]==204800
             and not meta["use_sde"] and meta["policy_kwargs"] in (kwargs, {**kwargs,"use_sde":False})
             and z.read("_stable_baselines3_version").decode().strip()=="2.7.1", "ZIP metadata")
        def tensors(member):
            return torch.load(io.BytesIO(z.read(member)), map_location="cpu", weights_only=True)
        weights = tensors("policy.pth")
        extra = [] if ppo else [tensors("pytorch_variables.pth")["log_ent_coef"]]
    # Native policy builders request an optimizer handle. No optimizer is needed for inference.
    policy = (TransformedPolicy if ppo else SACPolicy)(
        obs_space,action_space,lambda _:0.,optimizer_class=lambda *a, **k:None, **kwargs)
    target = policy.state_dict()
    need(target.keys()==weights.keys() and all(v.shape==target[k].shape and v.dtype==target[k].dtype
                                               for k,v in weights.items()), "strict parameter schema")
    policy.load_state_dict(weights,strict=True)
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    audit["state_before"] = state_digest(policy,extra)
    need(audit["state_before"]==r["reloaded_parameters_sha256"],"archived learner-state parity")
    counters["endpoint_loads"] += 1
    return policy,extra


def mirror(s):
    out = s.clone()
    out[:,[1,3,5,7,9,11]] *= -1
    return out


def flip(a):
    return a*np.array([1.,-1.])


def native_dist(policy, obs, ppo):
    if ppo:
        return policy.get_distribution(obs)
    mu, log_std, kwargs = policy.actor.get_action_dist_params(obs)
    return policy.actor.action_dist.proba_distribution(mu,log_std,**kwargs)


def submitted(policy, box):
    a = box.numpy()
    return policy.unscale_action(a) if policy.squash_output else np.clip(a,-1,1)


def project(a):
    # Call the production scalar actuator on every submitted vector; no environment instance.
    from football_rl.env import bounded_action
    return np.stack([bounded_action(row) for row in a.reshape(-1,2)]).reshape(a.shape)


def geometry(latent, a, proj, direction):
    norm = np.linalg.norm(a.astype(float),axis=-1)
    velocity = 4.5*proj
    return dict(latent_x=latent[...,0],latent_y=latent[...,1],submitted_x=a[...,0],submitted_y=a[...,1],
                submitted_norm=norm, radial_projection=norm>1, x_abs_ge_099=abs(a[...,0])>=.99,
                y_abs_ge_099=abs(a[...,1])>=.99, any_abs_ge_099=(abs(a)>=.99).any(axis=-1),
                projected_x=proj[...,0],projected_y=proj[...,1], desired_vx=velocity[...,0],
                desired_vy=velocity[...,1], desired_speed=np.linalg.norm(velocity,axis=-1),
                closing_mps=(velocity*direction).sum(axis=-1))


def spread(a):
    # Per-state RMS Euclidean distance from the centroid of its eight draws.
    a = a.astype(float)
    return np.sqrt(((a-a.mean(axis=1,keepdims=True))**2).sum(axis=-1).mean(axis=1))


def append_values(store, mode, values):
    for key,x in values.items():
        x = np.asarray(x)
        need(np.isfinite(x).all(), "nonfinite "+mode+"/"+key)
        store.setdefault((mode,key),[]).append(x)


def q_summary(q):
    a,b = (t.flatten().numpy() for t in q)
    return dict(soft_q1=a,soft_q2=b,min_soft_q=np.minimum(a,b),abs_twin_gap=abs(a-b))


def measure(policy, name, data, noise, audit):
    from football_rl.ppo_actions import TanhNormal
    from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
    s, actions, direction, valid, velocity, groups, common = data
    ppo = name.startswith("ppo")
    # Independent repeated reset rows permit a network-level involution check within the row cap.
    controls = np.concatenate([ix[1:] for ix in common])
    original = s.clone()
    original[controls] = mirror(mirror(s[controls]))
    reflected = mirror(s)
    need(torch.equal(original,s) and torch.equal(mirror(reflected),s), "observation involution")
    buckets = {}
    deterministic = []
    for start in range(0,N,BATCH):
        limits()
        ix = slice(start,start+BATCH)
        x = original[ix]
        n = len(x)
        need(counters["deterministic_rows"]+n<=6*N and counters["mirror_rows"]+n<=6*N
             and counters["stochastic_draws"]+n*K<=6*N*K,"forward caps")
        need(torch.is_inference_mode_enabled() and not torch.is_grad_enabled(), "inference guard")
        dist = native_dist(policy,x,ppo)
        need(type(dist) is (TanhNormal if ppo else SquashedDiagGaussianDistribution), "native density")
        mu, sigma = dist.distribution.mean,dist.distribution.stddev
        native = dist.mode()
        need(torch.equal(native,mu.tanh()), "native mode parity")
        a = submitted(policy,native)
        proj = project(a)
        deterministic.append(a)
        counters["deterministic_rows"] += n
        v = geometry(mu.numpy(),a,proj,direction[ix])
        v.update(latent_sd_x=sigma[:,0].numpy(),latent_sd_y=sigma[:,1].numpy())
        append_values(buckets,"deterministic",v)
        append_values(buckets,"recorded_velocity",dict(
            actual_vx=velocity[ix,0],actual_vy=velocity[ix,1],
            actual_speed=np.linalg.norm(velocity[ix],axis=1),closing_mps=(velocity[ix]*direction[ix]).sum(1)))
        latent = mu[:,None,:]+sigma[:,None,:]*noise[ix]
        native_samples = torch.tanh(latent)
        # Pass each native draw and its exact preimage as (batch,2) to the fitted density.
        surprisals = torch.stack([-dist.log_prob(native_samples[:,j],latent[:,j]) for j in range(K)],dim=1)
        samples = submitted(policy,native_samples)
        projected = project(samples)
        counters["stochastic_draws"] += n*K
        sv = geometry(latent.numpy(),samples,projected,direction[ix,None,:])
        sv["sampled_neg_log_density_nats"] = surprisals.numpy()
        append_values(buckets,"stochastic",sv)
        append_values(buckets,"within_row",dict(latent_rms_spread=spread(latent.numpy()),
                      submitted_rms_spread=spread(samples), projected_rms_spread=spread(projected),
                      desired_rms_spread_mps=4.5*spread(projected)))
        if ppo:
            append_values(buckets,"entropy",{"quadrature_nats":dist.entropy().numpy()})
            append_values(buckets,"external_value",{"ppo_v":policy.predict_values(x).flatten().numpy()})
            counters["ppo_value_rows"] += n
        else:
            recorded = torch.from_numpy(policy.scale_action(actions[ix].numpy()))
            append_values(buckets,"recorded_action",q_summary(policy.critic(x,recorded)))
            drawn_q = q_summary(policy.critic(x.repeat_interleave(K,dim=0),native_samples.reshape(-1,2)))
            append_values(buckets,"sampled_action",{k:v.reshape(n,K) for k,v in drawn_q.items()})
            counters["sac_recorded_q_pairs"] += n
            counters["sac_sampled_q_pairs"] += n*K
        mirrored_dist = native_dist(policy,reflected[ix],ppo)
        back = flip(submitted(policy,mirrored_dist.mode()))
        back_proj = project(back)
        counters["mirror_rows"] += n
        diff = back-a
        pdiff = back_proj-proj
        append_values(buckets,"reflection",dict(submitted_dx=diff[:,0],submitted_dy=diff[:,1],
                      submitted_l2=np.linalg.norm(diff,axis=1), projected_l2=np.linalg.norm(pdiff,axis=1),
                      desired_error_mps=4.5*np.linalg.norm(pdiff,axis=1),
                      closing_difference_mps=4.5*(pdiff*direction[ix]).sum(1)))
        need((np.abs(samples)<=1).all() and (np.abs(a)<=1).all()
             and np.linalg.norm(projected,axis=-1).max()<=1+1e-12 and
             np.all(spread(projected)<=spread(samples)+1e-12),"action/projection bounds")
    direct = np.concatenate(deterministic)
    all_error = float(abs(flip(flip(direct))-direct).max())
    duplicate_error = max(float(abs(flip(flip(direct[ix[1:]]))-direct[ix[0]]).max()) for ix in common)
    audit.update(double_mirror_input_max_abs_error=0.,double_mirror_action_max_abs_error=all_error,
                 independent_duplicate_control_rows=len(controls), duplicate_control_max_abs_error=duplicate_error)
    need(all_error==0 and duplicate_error<=2e-6, "same-architecture double-mirror control")
    return {k:np.concatenate(v) for k,v in buckets.items()}


def csv_append(filename, rows):
    path = OUT/filename
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]),lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def summarize(name, values, groups, valid, audit):
    outputs = {}
    max_error = 0.
    for (mode,metric), arr in values.items():
        dest = {"reflection":"reflection.csv","recorded_action":"critic_disagreement.csv",
                "sampled_action":"critic_disagreement.csv","external_value":"critic_disagreement.csv"}.get(
                    mode,"action_phase.csv")
        sums, counts = {}, {}
        use_direction = metric in ("closing_mps","closing_difference_mps","paired_closing_delta_mps")
        for g,mask in groups.items():
            selected = arr[mask & valid if use_direction else mask].astype(float).reshape(-1)
            rows = int(mask.sum())
            means = dict(mean=None,p10=None,p50=None,p90=None)
            if selected.size:
                lo,med,hi = np.quantile(selected,[.1,.5,.9])
                means.update(mean=float(selected.mean()),p10=float(lo),p50=float(med),p90=float(hi))
            sums[g],counts[g] = float(selected.sum()),selected.size
            outputs.setdefault(dest,[]).append(dict(endpoint=name,group=g,mode=mode,metric=metric,
                                                    rows=rows,values=selected.size,**means))
        for family in (["phase0","phase1"],["greedy","rush","angle","random"],[g for g in groups if "/" in g]):
            need(sum(counts[g] for g in family)==counts["all"],"summary counts")
            error = abs(sum(sums[g] for g in family)-sums["all"])
            need(error<=1e-6*max(1,abs(sums["all"])), "summary reconciliation")
            max_error = max(error,max_error)
    for dest, rows in outputs.items():
        csv_append(dest,rows)
    audit["max_partition_sum_abs_error"] = max_error


def execute():
    global np,torch
    cfg,records = authenticate()
    receipt()
    import numpy as np
    import torch
    import football_rl
    import stable_baselines3
    need(Path(football_rl.__file__).resolve()==ROOT/"src/football_rl/__init__.py"
         and Path(stable_baselines3.__file__).resolve()==files["site-packages/stable_baselines3/__init__.py"],
         "authenticated imports")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    provenance["parallel_info"] = torch.__config__.parallel_info()
    expected = dict(endpoint_loads=6,deterministic_rows=6*N,mirror_rows=6*N,stochastic_draws=6*N*K,
                    ppo_value_rows=3*N,sac_recorded_q_pairs=3*N,sac_sampled_q_pairs=3*N*K,
                    fresh_ids=0,validation_rows=0,final_bank_rows=0)
    checks["expected_counts"] = expected
    closings = {}
    with ExitStack() as stack, torch.inference_mode():
        guards(stack)
        data = dataset(cfg)
        valid, groups = data[3],data[5]
        noise = torch.randn((N,K,2),generator=torch.Generator(device="cpu").manual_seed(SEED),
                            device="cpu",dtype=torch.float32)
        normal_hash = digest(noise.numpy().tobytes())
        provenance["common_normal_sha256"] = normal_hash
        receipt()
        for name,r in records.items():
            tick = time.monotonic()
            audit = checks["endpoints"][name] = {}
            before = counters.copy()
            policy,extra = load_policy(name,r,cfg,audit)
            values = measure(policy,name,data,noise,audit)
            summarize(name,values,groups,valid,audit)
            closings[name] = values["deterministic","closing_mps"]
            audit["state_after"] = state_digest(policy,extra)
            audit["common_normal_sha256"] = digest(noise.numpy().tobytes())
            audit["counts"] = {k:v-before[k] for k,v in counters.items()}
            need(audit["state_before"]==audit["state_after"] and audit["common_normal_sha256"]==normal_hash
                 and all(p.grad is None and not p.requires_grad for p in policy.parameters()),"immutable state")
            need(audit["counts"]["deterministic_rows"]==audit["counts"]["mirror_rows"]==N and
                 audit["counts"]["stochastic_draws"]==N*K, "endpoint accounting")
            audit["seconds"] = time.monotonic()-tick
            limits()
            receipt()
        pairs = [(f"sac-s{i}",f"ppo-s{i}") for i in range(3)]+[("sac-s1","sac-s0"),("sac-s1","sac-s2")]
        for left,right in pairs:
            contrast = {("paired","paired_closing_delta_mps"):closings[left]-closings[right]}
            label = left+" minus "+right
            summarize(label,contrast,groups,valid,checks.setdefault("contrasts",{}).setdefault(label,{}))
    provenance["inputs_after"] = {key:digest(p.read_bytes()) for key,p in files.items()}
    need(provenance["inputs_after"]==provenance["inputs_before"], "changed source or checkpoint")
    need(counters==expected and not any(checks["forbidden_calls"].values()),"final execution counters")
    limits()
    checks["status"] = "passed"


if __name__=="__main__":
    OUT.mkdir(exist_ok=False)
    signal.signal(signal.SIGALRM, limits)
    signal.setitimer(signal.ITIMER_REAL,.25,.25)
    try:
        execute()
    except BaseException as exc:
        checks.update(status="stopped",failure=repr(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        receipt()
