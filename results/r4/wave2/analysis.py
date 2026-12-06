"""Saved-record-only verification and paired whole-start analysis."""
from collections import Counter
import hashlib
import json
import struct
import sys
import zipfile
import numpy as np
import bounds
from football_rl.env import REWARDS
from football_rl.geometry import contact_fraction, field_crossing, first_event
from driver import C, CROSS, INFO, NAMES, OUTCOMES, PANELS, REC, SCALES, dump, sha


def close(a,b):
    assert np.allclose(a,b,atol=2e-10,rtol=0,equal_nan=True), 'physics mismatch'


def check_trace(r,t):
    p,q=t['pre'],t['post']
    n=len(t)
    assert 1<=n<=160 and np.array_equal(p[:,14],np.arange(n))
    assert p[1:].tobytes()==q[:-1].tobytes()
    assert t['next'][:-1].tobytes()==t['obs'][1:].tobytes()
    for states,observed in ((p,t['obs']),(q,t['next'])):
        assert (states[:,:14]/SCALES).astype('<f4').tobytes()==observed.tobytes()
    lat=r['latent']
    close(p[0,4:8],[*C.keeper_start,0,0])
    close(p[0,8:10],[lat['start_x'],lat['start_y']])
    assert p[0,12]==p[0,13]==0 and np.isfinite(t['act']).all() and np.abs(t['act']).max()<=1
    act=t['act'].astype(float)
    act/=np.maximum(1,np.linalg.norm(act,axis=1,keepdims=True))
    dt=(p[:,14]+1)*C.dt-p[:,13]
    dv=act*C.keeper_speed-p[:,6:8]
    v=p[:,6:8]+dv/np.maximum(1,np.linalg.norm(dv,axis=1,keepdims=True)/(C.keeper_accel*dt[:,None]))
    end=np.clip(p[:,4:6]+v*dt[:,None],bounds.LOW,bounds.HIGH)
    disp=end-p[:,4:6]
    blocked=((end<=bounds.LOW)&(v<0))|((end>=bounds.HIGH)&(v>0))
    u=t['fraction'][:,None]
    rel=p[:,8:10]-p[:,4:6]
    overlap=(rel*rel).sum(axis=1)<=C.reach**2+1e-12
    released=(p[:,12]==1)|(C.length-p[:,8]<=lat['release_distance'])|(p[:,13]>=C.dribble_deadline)
    phase=np.where(overlap,p[:,12],released).astype(bool)
    close(q[:,12],phase)
    target=np.where(phase,lat['target_y'],np.nan)
    close(q[:,15],target)
    vel=p[:,10:12].copy()
    newshot=phase & (p[:,12]==0)
    aim=np.column_stack([C.length-p[newshot,8],lat['target_y']-p[newshot,9]])
    vel[newshot]=lat['shot_speed']*aim/np.linalg.norm(aim,axis=1,keepdims=True)
    if r['steering']:
        s=r['steering']; keep=~phase & ~overlap
        theta=s['amplitude']*np.sin(2*np.pi*s['frequency']*p[keep,13]+s['phase'])
        speed=lat['dribble_speed']
        vel[keep,0]=speed*np.cos(theta)
        vel[keep,1]=np.clip(speed*np.sin(theta),(-C.half_width-p[keep,9])/(dt[keep]+.25),
                            (C.half_width-p[keep,9])/(dt[keep]+.25))
    close(q[:,10:12],vel)
    close(q[:,4:6],p[:,4:6]+u*disp)
    close(q[:,6:8],np.where(overlap[:,None],p[:,6:8],np.where(u==1,np.where(blocked,0.,v),disp/dt[:,None])))
    ball_disp=dt[:,None]*vel
    close(q[:,8:10],p[:,8:10]+u*ball_disp)
    close(q[:,:2],np.where(phase[:,None],p[:,:2],q[:,8:10]))
    close(q[:,2:4],np.where(overlap[:,None],p[:,2:4],np.where(phase[:,None],0.,vel)))
    close(q[:,13],p[:,13]+u[:,0]*dt); close(q[:,14],p[:,14]+1)
    # Earlier sweeps must precede both contact and the first field crossing.
    gaps,_=bounds.swept(rel,ball_disp-disp)
    assert np.all(gaps[:-1]>C.reach-1e-10) and (q[:-1,8]<C.length).all()
    assert np.all(t['fraction'][:-1]==1) and np.all(t['outcome'][:-1]==0) and np.all(t['reward'][:-1]==0)
    assert not np.any(t['term'][:-1]|t['trunc'][:-1])
    crossed=field_crossing(p[-1,8:10],ball_disp[-1],C,target[-1] if phase[-1] else None)
    frac,result=first_event(contact_fraction(rel[-1],ball_disp[-1]-disp[-1],C.reach),crossed,bool(phase[-1]))
    if overlap[-1]:
        frac,result=0.,'save' if p[-1,12] else 'interception'
    if result=='ongoing' and q[-1,13]>=C.horizon:
        result='truncated'
    close(frac,u[-1,0])
    assert result!='ongoing' and result==OUTCOMES[t['outcome'][-1]]
    assert t['reward'][-1]==REWARDS[result] and t['term'][-1]==(result!='truncated') and t['trunc'][-1]==(result=='truncated')
    release=np.flatnonzero(newshot)
    assert len(release)<=1 and np.array_equal(t['obs'][:,12].astype(bool),p[:,12].astype(bool))
    k=int(release[0]) if len(release) else None
    landmark=p[k] if k is not None else None
    return dict(sid=r['sid'],cell=r['cell'],opponent=r['opponent'],steps=n,outcome=result,
                release=k is not None,observed_flight=bool(p[-1,12]),terminal_on_release=k==n-1,
                depth=C.length-landmark[8] if k is not None else None,
                keeper_x=landmark[4] if k is not None else None,keeper_y=landmark[5] if k is not None else None,
                keeper_vx=landmark[6] if k is not None else None,keeper_vy=landmark[7] if k is not None else None,
                release_gap=np.linalg.norm(landmark[4:6]-landmark[8:10])-C.reach if k is not None else None)


def summarize(rows):
    outcomes=Counter(r['outcome'] for r in rows)
    d=len(rows); i,s,g,m,z=[outcomes[k] for k in ('interception','save','goal','miss','truncated')]
    releases=[r for r in rows if r['release']]
    nf=sum(r['opportunity']=='feasible' for r in rows)
    def rate(a,b):
        return a/b if b else None
    return dict(n=d,interceptions=i,saves=s,goals=g,misses=m,truncations=z,
                unconditional={k:outcomes[k]/d for k in OUTCOMES[1:]},
                prevention=rate(i+s+m,d-z),resolved=d-z,released=len(releases),
                observed_flight=sum(r['observed_flight'] for r in rows),terminal_on_release=sum(r['terminal_on_release'] for r in rows),
                conditional_save=rate(s,g+m+s),resolved_shots=s+g+m,utilization=rate(i,nf),feasible=nf,
                unknown=sum(r['opportunity']=='unresolved' for r in rows),
                mean_at_incoming_release={key:float(np.mean([r[key] for r in releases])) if releases else None
                                         for key in ('depth','keeper_x','keeper_y','keeper_vx','keeper_vy','release_gap')})


def analyze(panel, rows):
    ids,cells,_=PANELS[panel]
    full={c:[r for r in rows if r['cell']==c] for c in cells}
    assert all([r['sid'] for r in arm]==list(ids) for arm in full.values())
    results={}; contrasts={}
    for subgroup in ('all','direct','dribbling'):
        selected=np.array([i for i,sid in enumerate(ids) if subgroup=='all' or ('direct','dribbling')[sid%2]==subgroup])
        selected_set=set(selected)
        arms={c:[r for i,r in enumerate(full[c]) if i in selected_set] for c in cells}
        results[subgroup]={c:summarize(rs) for c,rs in arms.items()}
        generator=np.random.default_rng(2104500000+(panel=='information'))
        parts=[np.array([i for i,j in enumerate(selected) if ids[j]%2==p]) for p in (0,1)]
        samples=np.column_stack([generator.choice(idx,(20000,len(idx)),replace=True) for idx in parts if len(idx)])
        def intervals(weights):
            value={}
            for metric,outcomes in [('prevention',('save','interception','miss')),('interception',('interception',)),
                                    ('save',('save',)),('goal',('goal',))]:
                estimate=0.; boots=np.zeros(len(samples))
                for c,w in weights.items():
                    nums=np.array([r['outcome'] in outcomes for r in arms[c]])
                    dens=np.array([metric!='prevention' or r['outcome']!='truncated' for r in arms[c]])
                    den=dens[samples].sum(axis=1)
                    estimate+=w*(nums.sum()/dens.sum() if dens.any() else np.nan)
                    boots+=w*np.divide(nums[samples].sum(axis=1),den,out=np.full(len(den),np.nan),where=den>0)
                valid=boots[np.isfinite(boots)]
                value[metric]=dict(pp=float(100*estimate) if np.isfinite(estimate) else None,
                                   ci95_pp=(100*np.percentile(valid,[2.5,97.5])).tolist() if len(valid) else None,
                                   valid=len(valid))
            return value
        weights={}
        if panel=='cross':
            for group in [*NAMES,'ppo','sac','all']:
                members=[n for n in NAMES if n==group or n.split('-')[0]==group or group=='all']
                for effect,values in [('flight',{'LA':1,'LL':-1}),('possession',{'AL':1,'LL':-1}),
                                      ('interaction',{'AA':1,'AL':-1,'LA':-1,'LL':1})]:
                    w=Counter()
                    for n in members:
                        for arm,coefficient in values.items():
                            w['AA' if arm=='AA' else f'{n}.{arm}']+=coefficient/len(members)
                    weights[f'{group}.{effect}']=w
        else:
            weights={f'{b}-{a}':{b:1,a:-1} for a,b in [('current','history'),('current','oracle'),('history','oracle')]}
        contrasts[subgroup]={key:intervals(w) for key,w in weights.items()}
    return dict(cells=results,contrasts=contrasts)


def verify(panel,dest):
    ids,cells,cap=PANELS[panel]
    receipt=json.loads((dest/'collection.json').read_bytes())
    assert receipt['traces_sha256']==sha(dest/'traces.zip') and receipt['episodes_sha256']==sha(dest/'episodes.jsonl')
    metadata=[json.loads(line) for line in (dest/'episodes.jsonl').read_text().splitlines()]
    assert [(r['sid'],r['cell']) for r in metadata]==[(sid,cell) for sid in ids for cell in cells]
    total=0; allrows=[]; allgroups=[]
    with zipfile.ZipFile(dest/'traces.zip') as stream:
        assert stream.namelist()==[r['key'] for r in metadata]
        for offset in range(0,len(metadata),len(cells)):
            group=metadata[offset:offset+len(cells)]; prefixes={}; paths=[]; rows=[]; initial=set()
            for r in group:
                assert (r['latent'],r['steering'])==(group[0]['latent'],group[0]['steering'])
                assert r['opponent']==('direct','dribbling')[r['sid']%2] and bool(r['steering'])==bool(r['sid']%2)
                raw=stream.read(r['key']); assert hashlib.sha256(raw).hexdigest()==r['sha256']
                t=np.frombuffer(raw,REC);assert len(t)==r['steps'];total+=len(t)
                initial.add(t['pre'][0].tobytes()+t['obs'][0].tobytes())
                row=check_trace(r,t);rows.append(row)
                assert r['counters']==[offset+len(rows),total,offset+len(rows)]
                prefix=t[t['obs'][:,12]==0]
                prefixes[r['cell']]=prefix.tobytes()
                paths.append(prefix['pre'][:,8:10])
            assert len(initial)==1
            if panel=='cross':
                assert all(prefixes[n+'.LL']==prefixes[n+'.LA'] and prefixes[n+'.AL']==prefixes['AA'] for n in NAMES)
            path=max(paths,key=len);assert all(np.array_equal(p,path[:len(p)]) for p in paths)
            complete=any(r['release'] for r in rows)
            lower,upper,_,_=bounds.possession(path)
            seen=any(r['outcome']=='interception' for r in rows)
            state=bounds.status(lower,upper)
            assert not (complete and seen and state=='impossible')
            label='feasible' if seen or state=='feasible' else state if complete else 'unresolved'
            allgroups.append(dict(sid=group[0]['sid'],complete=complete,status=label,observed=seen,lower_m=lower,
                                  upper_m=upper,prefix_hashes={c:hashlib.sha256(b).hexdigest() for c,b in prefixes.items()}))
            allrows.extend(dict(**r,opportunity=label) for r in rows)
    assert receipt['counters']==[len(allrows),total,len(allrows)]==list(struct.unpack('<3Q',(dest/'counters.u64').read_bytes()))
    assert total<=cap and receipt['updates']==0
    dump(dest/'landmarks.json',allrows); dump(dest/'opportunities.json',allgroups)
    dump(dest/'readback.json',dict(assigned=len(allrows),transitions=total,verified=True,**analyze(panel,allrows)))


if __name__=='__main__':
    from pathlib import Path
    assert __debug__ and len(sys.argv)==3
    verify(sys.argv[1],Path(sys.argv[2]))

