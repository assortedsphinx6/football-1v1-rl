"""Only the eight open R4c flight states. Offline lower bounds and legal sequences."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from football_rl.config import PitchConfig
from football_rl.env import project_motion
from football_rl.geometry import contact_fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'wave2'))
from bounds import A,H,V,R,LOW,HIGH,swept

EPS=1e-7
C=PitchConfig()
HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refine(f):
    k,v,b,ray=[np.array(f[key]) for key in ('keeper','keeper_v','ball','ball_v')]
    horizon=(C.length-b[0])/ray[0]
    assert ray[0]>0 and abs((b+horizon*ray)[1])<C.goal_half_width-EPS
    angles=2*np.pi*np.arange(720)/720
    dirs=np.column_stack([np.cos(angles),np.sin(angles)])
    dirs[::180]=[[1,0],[0,1],[-1,0],[0,-1]]
    n=int(np.ceil(horizon/H))
    # For each coordinate, retain initial signed momentum unless a wall that
    # can remove adverse momentum could be reached. In that case allow immediate
    # removal of adverse initial momentum. Subsequent accumulated free acceleration
    # uses its vector norm, even when either velocity component is erased by a wall.
    opposite=np.where(dirs>0,k-LOW,HIGH-k)
    adverse=np.where(opposite<=V*n*H+EPS,np.maximum(-dirs*v,0.),0.)
    drift=dirs@v+adverse.sum(axis=1)
    origin=dirs@k
    box=np.maximum(dirs*LOW,dirs*HIGH).sum(axis=1)
    projected=dirs@b
    rate=dirs@ray
    lower=float('inf');upper=float('inf'); witness=None
    pos=np.tile(k,(len(dirs),1));vel=np.tile(v,(len(dirs),1));commands=[]
    for j in range(n):
        start=j*H
        span=min(H,horizon-start)
        q=np.linspace(0,span,257)[:,None]
        t=start+q
        # Integral of the per-tick scalar acceleration support. Absolute speed
        # and rectangle bounds are also valid. Each bound is affine in t on a tick.
        growth=A*(H**2*j*(j+1)/2+q*(j+1)*H)
        free=origin+t*drift+growth
        speed=origin+t*V
        bp=projected+t*rate
        # The min of affine bounds can peak between endpoints. Bound the interval
        # maximum of each affine bound first, then take their minimum.
        kp=np.minimum.reduce([np.maximum(free[1:],free[:-1]),np.maximum(speed[1:],speed[:-1]),
                              np.broadcast_to(box,free[1:].shape)])
        separation=np.minimum(bp[1:],bp[:-1])-kp
        lower=min(lower,float(np.min(np.max(separation,axis=1))))
        # Request current velocity plus maximal acceleration in a fixed direction
        # each frame. Recompute after a wall impulse. Store actual float32 commands.
        desired=vel+H*A*dirs
        submitted=(desired/np.maximum(V,np.linalg.norm(desired,axis=1,keepdims=True))).astype(np.float32)
        commands.append(submitted.copy())
        normalized=submitted.astype(float)/np.maximum(1,np.linalg.norm(submitted.astype(float),axis=1,keepdims=True))
        end,next_v=project_motion(pos,vel,normalized,C,H)
        r=b+start*ray-pos;delta=H*ray-(end-pos)
        gap,_=swept(r,min(span,horizon-start-EPS)/H*delta)
        upper=min(upper,float(gap.min()))
        for i in np.flatnonzero(gap<R-EPS):
            u=contact_fraction(r[i],delta[i],R)
            if u is None or start+u*H>=horizon-EPS:continue
            if witness is None or start+u*H<witness['time_s']:
                witness=dict(commands=[c[i].tolist() for c in commands],time_s=start+u*H,
                             minimum_m=float(gap[i]),acceleration_direction=dirs[i].tolist())
        pos,vel=end,next_v
    assert not (lower>R+EPS and witness)
    if witness:
        # Independent scalar readback with the single-command actuator normalization.
        from football_rl.env import bounded_action
        pos=k;vel=v;hit=None
        for j,command in enumerate(witness['commands']):
            end,vel=project_motion(pos,vel,bounded_action(np.array(command,dtype=np.float32)),C,H)
            u=contact_fraction(b+j*H*ray-pos,H*ray-(end-pos),R)
            if u is not None:hit=(j+u)*H;break
            pos=end
        assert hit is not None and abs(hit-witness['time_s'])<1e-9 and hit<horizon-EPS
    # Independent Euclidean calculation for this particular set of states.
    # For every possibly beneficial wall the initial directed component is
    # favorable or zero. Consequently the virtual unimpeded center k+t*v is
    # valid in *every* direction. Check that premise for both signs of each axis.
    assert np.all(((k-LOW)>V*n*H+EPS)|(v>=0)) and np.all(((HIGH-k)>V*n*H+EPS)|(v<=0))
    radial_lower=float('inf')
    for j in range(n):
        start=j*H; span=min(H,horizon-start)
        times=np.linspace(start,start+span,4097)
        offset=b-k+times[:,None]*(ray-v)
        distance,_=swept(offset[:-1],np.diff(offset,axis=0))
        radius=A*(H**2*j*(j+1)/2+(times[1:]-start)*(j+1)*H)
        radial_lower=min(radial_lower,float(np.min(distance-radius)))
    return lower,upper,horizon,witness,radial_lower


def main(old):
    lm=old/'r1b/evidence/landmarks.json'; cert=old/'oracle/flight_certificates.json'
    assert digest(lm)=='b8193ea82fd05811b216797c2ef2c8c959323c8c9d1c5e5a37a5249f61bc9965'
    assert digest(cert)=='71118ccc99e2d0cd6bc4973138e9e86b4124f1c9a4b84e6b78b4c0148beb8147'
    certificates=json.loads(cert.read_bytes())
    first={(r['sid'],r['keeper']):r for r in json.loads(lm.read_bytes())}
    rows=[]
    for prior in certificates['certificates']:
        if prior['refined']!='unresolved':continue
        sid,name=prior['sid'],prior['keeper']
        lower,upper,T,witness,radial=refine(first[sid,name]['first_flight'])
        directional=lower;lower=max(lower,radial,prior['lower_m']);upper=min(upper,prior['upper_m'])
        label='feasible' if witness else 'impossible' if lower>R+EPS else 'unresolved'
        rows.append(dict(sid=sid,keeper=name,previous_lower_m=prior['lower_m'],previous_upper_m=prior['upper_m'],
                         lower_m=lower,upper_m=upper,directional_lower_m=directional,radial_lower_m=radial,time_to_goal_s=T,status=label,witness=witness))
    assert len(rows)==8
    return dict(input_sha256={str(lm.relative_to(old)):digest(lm),str(cert.relative_to(old)):digest(cert)},
                new_certificates=rows)


if __name__=='__main__':
    receipt=main(Path(sys.argv[1]))
    (HERE/'eight.json').write_text(json.dumps(receipt,indent=2)+'\n')
