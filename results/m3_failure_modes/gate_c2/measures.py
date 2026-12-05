import hashlib
import struct
import numpy as np
import torch


def noise_seed(sid, step):
    key = struct.pack("<3Q", 3316509, sid, step)
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (1 << 63)


def action(policy, obs, sac, stochastic, sid, step):
    x = torch.from_numpy(obs[None])
    if sac:
        mean, log_std, kwargs = policy.actor.get_action_dist_params(x)
        dist = policy.actor.action_dist.proba_distribution(mean, log_std, **kwargs)
    else:
        dist = policy.get_distribution(x)
    if stochastic:
        generator = torch.Generator(device="cpu").manual_seed(noise_seed(sid, step))
        eps = torch.randn((1, 2), generator=generator, dtype=torch.float32)
        a = torch.tanh(dist.distribution.mean + dist.distribution.stddev * eps)
    else:
        a = dist.mode()
    raw = a.detach().numpy()
    submitted = (policy.unscale_action(raw) if policy.squash_output else np.clip(raw,-1,1))[0]
    if not stochastic:
        predicted = policy.predict(obs, deterministic=True)[0]
        if not np.array_equal(submitted, predicted):
            raise ValueError("native deterministic mode")
        return predicted
    return submitted


def interval(before, after, projected, vmax, streak):
    r = before.ball - before.keeper
    dr = after.ball - after.keeper - r
    closest = np.clip(-np.dot(r, dr)/np.dot(dr,dr), 0, 1) if dr.any() else 0
    gap = float(np.linalg.norm(r + closest*dr))
    dt = after.time - before.time
    length = np.linalg.norm(r)
    if not np.isfinite([gap,dt,length]).all() or dt < 0:
        raise ValueError("invalid physical interval")
    desired = float(vmax * np.dot(projected,r)/length) if length else None
    realized = float(np.dot(after.keeper-before.keeper,r)/(dt*length)) if dt and length else None
    eligible = not after.shot
    streak = streak + dt if eligible and realized is not None and realized >= 1 else 0.
    return dict(dt=dt,gap=gap,desired=desired,realized=realized,streak=streak,eligible=eligible,
                zero_separation=bool(length==0))


def analysis(durations, rng, reps=20000):
    # ID (ascending, even first), learner, deployment
    n, learners, modes = durations.shape
    if n % 2 or learners != 6 or modes != 2 or not np.isfinite(durations).all():
        raise ValueError("paired duration cube")
    draws = np.concatenate([2*rng.integers(n//2,size=(reps,n//2))+i for i in range(2)],axis=1)
    contrasts = np.diff(np.median(durations,axis=0),axis=-1).ravel()
    replicates = np.diff(np.median(durations[draws],axis=1),axis=-1)[...,0]
    def interval(x):
        return np.quantile(x,[.025,.975],axis=0).tolist()
    return dict(primary=float(contrasts[:3].mean()), ci=interval(replicates[:,:3].mean(axis=1)),
                per_endpoint=contrasts.tolist(), per_endpoint_ci=interval(replicates),
                median_paired_difference=np.median(np.diff(durations,axis=-1),axis=0).ravel().tolist())
