"""R1-B deterministic matched collection and offline physical readback."""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv, REWARDS, bounded_action
from football_rl.evaluation import positioning_keeper
from football_rl.geometry import contact_fraction, field_crossing, first_event
from football_rl.opponents import Steering
from endpoints import model
import bounds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'artifacts/r4/r1b-950042000'
IDS = range(950042000, 950042064)
NAMES = ['rush'] + [f'{a}-s{i}' for a in ('ppo','sac') for i in range(3)]
CONFIG = json.loads((ROOT/'configs/m3_official.json').read_bytes())
PITCH = PitchConfig(**CONFIG['pitch'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value))


def state(s):
    return json.loads(json.dumps(asdict(s), default=plain, allow_nan=False))


def load_panel(folder):
    # Constructor supplies spaces only. No scenario is drawn until an assigned reset.
    env = FootballEnv(config=PITCH, opponent='direct')
    checks, policies = {}, {'rush': positioning_keeper(PITCH,'rush')}
    for name in NAMES[1:]:
        path, = (folder/name).glob('*.zip')
        record=json.loads((ROOT/'results/m3_official'/name/'run.json').read_bytes())
        assert sha(path)==record['checkpoint_sha256'], name
        policy, check=model(name,CONFIG,env.observation_space,env.action_space,path)
        checks[name]=check
        policies[name]=lambda obs,p=policy:p.predict(obs,deterministic=True)[0]
    return policies,checks


def planned(pre, action, latent, steering):
    c=PITCH
    b,k,v=map(np.array,(pre['ball'],pre['keeper'],pre['keeper_v']))
    dt=min((pre['steps']+1)*c.dt,c.horizon)-pre['time']
    change=c.keeper_speed*bounded_action(action)-v
    free=v+change/max(1.,np.linalg.norm(change)/(c.keeper_accel*dt))
    lo,hi=bounds.LOW,bounds.HIGH
    end=np.clip(k+dt*free,lo,hi)
    blocked=((end<=lo)&(free<0))|((end>=hi)&(free>0))
    outgoing=np.where(blocked,0.,free)
    phase=pre['shot'] or c.length-b[0]<=latent['release_distance'] or pre['time']>=c.dribble_deadline
    target=pre['target_y']
    bv=np.array(pre['ball_v'])
    if phase and not pre['shot']:
        target=latent['target_y']
        aim=np.array([c.length,target])-b
        bv=latent['shot_speed']*aim/np.linalg.norm(aim)
    elif not phase and steering:
        bv=steering.velocity(pre['time'],b[1],latent['dribble_speed'],c.half_width,dt)
    delta=dt*bv
    contact=contact_fraction(b-k,delta-(end-k),c.reach)
    crossing=field_crossing(b,delta,c,target)
    u,outcome=first_event(contact,crossing,phase)
    overlap=np.dot(b-k,b-k)<=c.reach**2+1e-12
    if overlap:
        u=0.; outcome='save' if pre['shot'] else 'interception'
    return dict(dt=dt,free_velocity=free,projected_velocity=outgoing,wall_reaction=blocked,
                planned_keeper=end,planned_ball=b+delta,ball_velocity=bv,shot=bool(phase),target=target,
                start_overlap=overlap,contact_fraction=contact,crossing=crossing,
                fraction=u,outcome=outcome)


def validate_step(x, latent, steering):
    pre,post=x['pre'],x['post']
    plan=planned(pre,x['action'],latent,steering)
    assert json.loads(json.dumps(plan,default=plain))==x['plan']
    u=plan['fraction']; outcome=plan['outcome']; dt=plan['dt']
    assert post['steps']==pre['steps']+1 and abs(post['time']-pre['time']-u*dt)<1e-10
    assert post['outcome']==outcome and x['reward']==REWARDS[outcome] and x['terminated']==(outcome!='ongoing') and not x['truncated']
    assert abs(x['fraction']-u)<1e-10
    if plan['start_overlap']:
        assert all(pre[k]==post[k] for k in pre if k not in ('outcome','steps'))
        return
    assert post['shot']==plan['shot'] and post['target_y']==plan['target']
    k=np.array(pre['keeper']); b=np.array(pre['ball'])
    np.testing.assert_allclose(post['keeper'],k+u*(plan['planned_keeper']-k),rtol=0,atol=1e-10)
    np.testing.assert_allclose(post['keeper_v'],plan['projected_velocity'] if u==1 else (plan['planned_keeper']-k)/dt,rtol=0,atol=1e-10)
    np.testing.assert_allclose(post['ball'],b+u*dt*plan['ball_velocity'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(post['ball_v'],plan['ball_velocity'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(post['attacker'],pre['attacker'] if post['shot'] else post['ball'],rtol=0,atol=1e-10)


def collect(folder):
    assert not subprocess.check_output(['git','status','--porcelain']).strip()
    policies,checks=load_panel(folder)
    before={n:f() for n,f in checks.items()}
    OUT.mkdir(exist_ok=False)
    counts=dict(resets=0,steps=0,completed=0)
    write(OUT/'initial.json',before)
    try:
        with gzip.open(OUT/'traces.jsonl.gz','xt') as stream, (OUT/'attempts.jsonl').open('x') as journal:
            for sid in IDS:
                opponent=('direct','dribbling')[sid%2]
                env=FootballEnv(config=PITCH,opponent=opponent)
                for name in NAMES:
                    journal.write(json.dumps([sid,name,counts.copy()])+'\n');journal.flush()
                    assert counts['resets']<448
                    counts['resets']+=1
                    obs,info=env.reset(seed=sid,options={'scenario_id':sid})
                    assert info['scenario_id']==sid and info['opponent_id']==opponent
                    latent=asdict(env.scenario)
                    row=dict(sid=sid,keeper=name,opponent=opponent,latent=latent,
                             steering=asdict(env.steering) if env.steering else None,trace=[])
                    while env.state.outcome=='ongoing':
                        pre=state(env.state)
                        action=policies[name](obs)
                        assert env.action_space.contains(action) and len(row['trace'])<160 and counts['steps']<71680
                        plan=planned(pre,action,latent,env.steering)
                        counts['steps']+=1
                        obs,reward,term,trunc,info=env.step(action)
                        row['trace'].append(dict(pre=pre,post=state(env.state),action=action,plan=plan,
                            reward=reward,fraction=info.get('event_fraction',1.),terminated=term,truncated=trunc))
                    stream.write(json.dumps(row,default=plain,separators=(',',':'),allow_nan=False)+'\n')
                    stream.flush();counts['completed']+=1
        after={n:f() for n,f in checks.items()}
        assert before==after
        write(OUT/'completed.json',dict(counts=counts,states=after,traces_sha256=sha(OUT/'traces.jsonl.gz'),
              attempts_sha256=sha(OUT/'attempts.jsonl'),registration_sha256=sha(HERE/'registration.json')))
    except BaseException as e:
        write(OUT/'failure.json',dict(counts=counts,error=repr(e),sid=locals().get('sid'),keeper=locals().get('name')))
        raise


def verify():
    completed=json.loads((OUT/'completed.json').read_bytes())
    assert not (OUT/'failure.json').exists()
    assert completed['traces_sha256']==sha(OUT/'traces.jsonl.gz') and completed['attempts_sha256']==sha(OUT/'attempts.jsonl')
    assert completed['registration_sha256']==sha(HERE/'registration.json')
    with gzip.open(OUT/'traces.jsonl.gz','rt') as f:
        rows=[json.loads(line) for line in f]
    journal=[json.loads(line) for line in (OUT/'attempts.jsonl').read_text().splitlines()]
    assert len(rows)==len(journal)==448
    nsteps=0
    for i,(row,j) in enumerate(zip(rows,journal,strict=True)):
        sid=IDS[i//7];name=NAMES[i%7];tr=row['trace'];opp=('direct','dribbling')[sid%2]
        assert j==[sid,name,dict(resets=i,steps=nsteps,completed=i)] and (row['sid'],row['keeper'],row['opponent'])==(sid,name,opp)
        assert 1<=len(tr)<=160 and tr[0]['pre']['steps']==0 and tr[0]['pre']['time']==0
        assert tr[0]['pre']['keeper']==list(PITCH.keeper_start) and tr[0]['pre']['keeper_v']==[0.,0.]
        assert tr[0]['pre']['ball']==[row['latent']['start_x'],row['latent']['start_y']]
        steering=Steering(**row['steering']) if row['steering'] else None
        assert bool(steering)==(opp=='dribbling')
        for step,x in enumerate(tr):
            assert x['pre']['steps']==step and x['pre']['outcome']=='ongoing'
            if step: assert tr[step-1]['post']==x['pre']
            validate_step(x,row['latent'],steering)
        assert tr[-1]['terminated']
        nsteps+=len(tr)
    assert completed['counts']==dict(resets=448,steps=nsteps,completed=448)
    assert completed['states']==json.loads((OUT/'initial.json').read_bytes())
    opportunities=[];landmarks=[]
    for i,sid in enumerate(IDS):
        group=rows[i*7:(i+1)*7]
        assert all((r['latent'],r['steering'],r['trace'][0]['pre'])==(group[0]['latent'],group[0]['steering'],group[0]['trace'][0]['pre']) for r in group)
        paths=[[x['pre']['ball'] for x in r['trace'] if not x['pre']['shot']] for r in group]
        longest=max(paths,key=len)
        assert all(path==longest[:len(path)] for path in paths)
        lo,up,k,point=bounds.possession(longest)
        intercepted=[r['keeper'] for r in group if r['trace'][-1]['post']['outcome']=='interception']
        status=bounds.status(lo,up)
        if intercepted:
            if status=='impossible' and any(r['trace'][-1]['post']['shot'] for r in group):
                raise ValueError('full path exclusion contradicts observed interception')
            status='feasible'
        opportunities.append(dict(sid=sid,opponent=group[0]['opponent'],status=status,lower_m=lo,
             grid_witness_upper_m=up,witness_step=k,witness_keeper=point,actual_interceptions=intercepted,
             complete_possession_path=any(r['trace'][-1]['post']['shot'] for r in group)))
        for r in group:
            tr=r['trace'];outcome=tr[-1]['post']['outcome']
            release=next((x for x in tr if x['post']['shot'] and not x['pre']['shot']),None)
            flight=next((x['pre'] for x in tr if x['pre']['shot']),None)
            point=dict(sid=sid,keeper=r['keeper'],opponent=r['opponent'],outcome=outcome,
                       release_gap_m=None,release_separation_m=None,flight_status='no_first_flight_state')
            if release:
                pre=release['pre'];dist=float(np.linalg.norm(np.subtract(pre['ball'],pre['keeper'])))
                point.update(release_separation_m=dist,release_gap_m=dist-PITCH.reach,release_step=pre['steps'])
            if flight:
                low,upper,static,T,witness=bounds.flight(*[np.array(flight[key]) for key in ('keeper','keeper_v','ball','ball_v')])
                label=bounds.status(low,upper)
                if outcome=='save':
                    assert label!='impossible'
                    label='feasible'
                point.update(flight_status=label,lower_m=low,upper_m=upper,static_ray_m=static,
                             time_to_plane_s=T,witness=witness,first_flight=flight)
            landmarks.append(point)
    summary={}
    feasible=np.array([p['status']=='feasible' for p in opportunities])
    unknown=sum(p['status']=='unresolved' for p in opportunities)
    rng=np.random.default_rng(1980190001)
    samples=np.concatenate([2*rng.integers(32,size=(20000,32))+i for i in range(2)],axis=1)
    rush=np.array(['rush' in p['actual_interceptions'] for p in opportunities],dtype=int)
    for name in NAMES:
        intercepted=np.array([name in p['actual_interceptions'] for p in opportunities],dtype=int)
        denom=feasible[samples].sum(axis=1);valid=denom>0
        diff=(rush-intercepted)[samples].sum(axis=1)
        subset=[p for p in landmarks if p['keeper']==name]
        goals=[p for p in subset if p['outcome']=='goal']
        summary[name]=dict(assigned=64,interceptions=int(intercepted.sum()),feasible=int(feasible.sum()),unresolved=unknown,
            rush_minus_policy_pp=float(100*(rush-intercepted).sum()/feasible.sum()) if feasible.any() else None,
            paired_95_pp=np.percentile(100*diff[valid]/denom[valid],[2.5,97.5]).tolist() if valid.any() else None,
            valid_replicates=int(valid.sum()),outcomes=dict(Counter(p['outcome'] for p in subset)),
            conceded_first_flight=dict(Counter(p['flight_status'] for p in goals)),
            releases=sum(p['release_gap_m'] is not None for p in subset),
            mean_gap_at_release_m=float(np.mean([p['release_gap_m'] for p in subset if p['release_gap_m'] is not None])) if any(p['release_gap_m'] is not None for p in subset) else None)
    write(OUT/'opportunities.json',opportunities);write(OUT/'landmarks.json',landmarks)
    write(OUT/'readback.json',dict(transitions=nsteps,verified=True,summary=summary,opportunities=dict(Counter(p['status'] for p in opportunities))))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('mode',choices=('check','collect','verify'))
    args.add_argument('--models',type=Path,default=ROOT.parent/'football-1v1-rl/artifacts/m3-official-v1/official-01')
    a=args.parse_args()
    assert __debug__
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for k,h in json.loads((HERE/'registration.json').read_bytes())['sha256'].items():
        assert sha(ROOT/k)==h,k
    with torch.inference_mode():
        if a.mode=='check':
            policies,checks=load_panel(a.models)
            for name,f in policies.items():
                obs=np.zeros(14,dtype=np.float32); obs[4]=.94;obs[8]=.3
                action=f(obs)
                assert np.isfinite(action).all() and action.shape==(2,)
            print({n:f() for n,f in checks.items()})
        elif a.mode=='collect':collect(a.models)
        else:verify()
