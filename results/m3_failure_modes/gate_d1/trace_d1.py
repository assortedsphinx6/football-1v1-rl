"""Observers for the single-environment, one-gradient-step SB3 2.7.1 SAC recipe."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.sac.policies import Actor


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def array(t):
    return t.detach().cpu().numpy()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda:f.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


# No wrap occurs before the 40,960-step limit. Row offset is the slot and generation is zero.
INSERT = np.dtype([("sid","<i8"),("phase","u1"),("outcome","u1"),("done","u1"),("timeout","u1"),
                   ("obs","<f4",14),("next_obs","<f4",14),("action","<f4",2),
                   ("submitted","<f4",2),("reward","<f4")])
OUTCOMES = ("ongoing","interception","save","goal","miss","truncated")
BATCH = np.dtype([("slot","<i4"),("env","u1"),("phase","u1"),("outcome","u1"),("age","<i4"),
                  ("done","u1"),("timeout","u1"),("reward","<f4"),
                  *((n,"<f4",2) for n in ("mu","log_std","actions_pi","next_actions")),
                  *((n,"<f4") for n in ("log_pi","next_log_pi","target_min_q","next_entropy_bonus",
                                        "bootstrap","y","q1","q2","td1","td2","min_q_pi","alpha_log_pi"))])


class WitnessReplay(ReplayBuffer):
    def __init__(self,*args,folder,paired_warmup=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.folder=Path(folder)
        self.entries=np.zeros(40960,dtype=INSERT)
        self.paired_warmup=paired_warmup

    def add(self,obs,next_obs,action,reward,done,infos):
        slot=self.pos
        require(not self.full and slot<len(self.entries) and self.n_envs==1,"insertion cap")
        super().add(obs,next_obs,action,reward,done,infos)
        info=infos[0]
        row=self.entries[slot]
        row["sid"],row["outcome"]=info["scenario_id"],OUTCOMES.index(info["outcome"])
        row["obs"],row["phase"]=self.observations[slot,0],obs[0,12]
        row["next_obs"],row["action"]=self.next_observations[slot,0],self.actions[slot,0]
        row["reward"],row["submitted"]=self.rewards[slot,0],info["submitted"]
        row["done"],row["timeout"]=self.dones[slot,0],self.timeouts[slot,0]
        require(not row["timeout"],"unexpected timeout")
        if row["done"]:
            np.testing.assert_array_equal(row["next_obs"],info["terminal_observation"])
        with (self.folder/"insertions.bin").open("ab") as f:
            f.write(row.tobytes())
        if slot==511:
            h=sha_file(self.folder/"insertions.bin")
            if self.paired_warmup is not None:
                require(h==self.paired_warmup,"paired warm-up witnesses")
            (self.folder/"warmup.sha256").write_text(h+"\n")


def pack_batch(entries,slots,envs,pos,local,params,target):
    data=local["replay_data"]
    require(len(slots)==len(data.dones) and (slots>=0).all() and (slots<pos).all() and
            (envs==0).all(),"actual replay indices")
    selected=entries[slots]
    rows=np.zeros(len(slots),dtype=BATCH)
    rows["slot"],rows["env"],rows["age"]=slots,envs,pos-1-slots
    for field in ("phase","outcome","timeout","reward"):
        rows[field]=selected[field]
    for field,t in (("obs",data.observations),("next_obs",data.next_observations),("action",data.actions)):
        np.testing.assert_array_equal(selected[field],array(t))
    rows["done"]=array(data.dones).ravel()
    np.testing.assert_array_equal(rows["done"],selected["done"]*(1-selected["timeout"]))
    np.testing.assert_array_equal(rows["reward"],array(data.rewards).ravel())
    rows["mu"],rows["log_std"]=map(array,params)
    for key in ("actions_pi","next_actions"):
        rows[key]=array(local[key])
    for field,key in (("log_pi","log_prob"),("next_log_pi","next_log_prob"),("y","target_q_values"),
                      ("min_q_pi","min_qf_pi")):
        rows[field]=array(local[key]).ravel()
    alpha=local["ent_coef"].item()
    rows["target_min_q"]=np.minimum(*[array(q).ravel() for q in target])
    rows["next_entropy_bonus"]=-alpha*rows["next_log_pi"]
    rows["alpha_log_pi"]=alpha*rows["log_pi"]
    rows["bootstrap"]=(1-rows["done"])*local["discounts"]*(rows["target_min_q"]+rows["next_entropy_bonus"])
    for i,q in enumerate(local["current_q_values"],1):
        rows[f"q{i}"]=array(q).ravel()
        rows[f"td{i}"]=rows[f"q{i}"]-rows["y"]
    np.testing.assert_allclose(rows["reward"]+rows["bootstrap"],rows["y"],atol=1e-5,rtol=1e-5)
    for field in rows.dtype.names:
        require(np.isfinite(rows[field]).all(),field)
    return rows


class ObservedSAC(SAC):
    def train(self,gradient_steps,batch_size=64):
        require(gradient_steps==1 and batch_size==64 and self.target_entropy==-2 and
                sys.getprofile() is None,"pinned update recipe")
        observed={}
        def observe(frame,event,value):
            if event!="return":
                return
            code=frame.f_code
            if code is ReplayBuffer._get_samples.__code__:
                observed["indices"]=frame.f_locals["batch_inds"],frame.f_locals["env_indices"]
            elif code is Actor.get_action_dist_params.__code__ and "params" not in observed:
                observed["params"]=value[:2]
            elif code is ContinuousCritic.forward.__code__ and frame.f_locals["self"] is self.critic_target:
                observed["target"]=value
            elif code is SAC.train.__code__:
                observed["update"]=frame.f_locals.copy()
        before=self.log_ent_coef.item()
        modules=(self.actor,self.critic,self.critic_target)
        before_params=[[p.detach().clone() for p in m.parameters()] for m in modules]
        sys.setprofile(observe)
        try:
            super().train(gradient_steps,batch_size)
        finally:
            sys.setprofile(None)
        local=observed["update"]
        buffer=self.replay_buffer
        rows=pack_batch(buffer.entries,*observed["indices"],buffer.pos,local,observed["params"],observed["target"])
        np.testing.assert_allclose(.5*(np.mean(rows["td1"]**2)+np.mean(rows["td2"]**2)),
                                   local["critic_loss"].item(),atol=1e-5,rtol=1e-5)
        np.testing.assert_allclose(np.mean(rows["alpha_log_pi"]-rows["min_q_pi"]),
                                   local["actor_loss"].item(),atol=1e-5,rtol=1e-5)
        np.testing.assert_allclose(-before*np.mean(rows["log_pi"]+self.target_entropy),
                                   local["ent_coef_loss"].item(),atol=1e-5,rtol=1e-5)
        expected=self.num_timesteps-512
        opts=(self.actor.optimizer,self.critic.optimizer,self.ent_coef_optimizer)
        for opt in opts:
            require({int(s["step"].item()) for s in opt.state.values()}=={expected},"Adam step")
        require(expected==self._n_updates and buffer.pos==self.num_timesteps,"counters")
        with (buffer.folder/"minibatches.bin").open("ab") as f:
            f.write(rows.tobytes())
        moments=self.ent_coef_optimizer.state[self.log_ent_coef]
        delta=[sum(float((p.detach()-q).square().sum()) for p,q in zip(m.parameters(),old))**.5
               for m,old in zip(modules,before_params)]
        stats=[expected,buffer.pos,buffer.buffer_size,before,self.log_ent_coef.item(),local["ent_coef"].item(),
               -rows["log_pi"].mean(),local["ent_coef_loss"].item(),local["critic_loss"].item(),
               local["actor_loss"].item(),moments["exp_avg"].item(),moments["exp_avg_sq"].item(),*delta]
        require(np.isfinite(stats).all(),"nonfinite update")
        with (buffer.folder/"updates.f64").open("ab") as f:
            f.write(np.array(stats,dtype="<f8").tobytes())
