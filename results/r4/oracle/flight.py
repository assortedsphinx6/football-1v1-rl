"""Offline bounds for fixed observed flight states. No simulator or policy construction."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np
from football_rl.geometry import contact_fraction
from football_rl.env import project_motion, bounded_action
from football_rl.config import PitchConfig

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'r1b'))
from bounds import H,A,V,R,LOW,HIGH,EPS,swept

angles=2*np.pi*np.arange(32)/32
directions=np.column_stack([np.cos(angles),np.sin(angles)])
# Construct cardinal axes exactly so zero components have symmetric wall tests.
directions[::8]=[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]
controls=np.vstack([np.zeros(2),0.5*directions,directions]).astype(np.float32)
pitch=PitchConfig()


def certificates(state):
    k,v,b,u=[np.asarray(state[key],dtype=float) for key in ('keeper','keeper_v','ball','ball_v')]
    T=(25.-b[0])/u[0]
    assert u[0]>0 and T>0 and abs((b+T*u)[1])<3.66-EPS
    # A lower (upper) wall can increase a positive (negative) velocity projection.
    n=int(np.ceil(T/H))
    safe=np.all(~(((directions>0)&((k-LOW)<=V*n*H+EPS)) |
                  ((directions<0)&((HIGH-k)<=V*n*H+EPS))),axis=1)
    support=k@directions.T
    box_support=np.maximum(directions*LOW,directions*HIGH).sum(axis=1)
    certified_lower=float('inf'); best=float('inf'); witness=None
    positions=np.broadcast_to(k,(len(controls),2)).copy()
    velocities=np.broadcast_to(v,positions.shape).copy()
    actions=np.array([bounded_action(w) for w in controls])
    for j in range(1,n+1):
        t=(j-1)*H; duration=min(H,T-t)
        limit=np.where(safe,np.minimum(V,directions@v+j*A*H),V)
        times=np.linspace(0,duration,33)[:,None]
        bp=(b+(t+times)*u)@directions.T
        kp=np.minimum(box_support,support+times*limit)
        sep=np.minimum(bp[1:],bp[:-1])-np.maximum(kp[1:],kp[:-1])
        certified_lower=min(certified_lower,float(sep.max(axis=1).min()))
        end,new_v=project_motion(positions,velocities,actions,pitch,H)
        # Sweep until strictly before the goal. Each command follows physical wall reactions.
        fraction=max(0.,min(duration,T-EPS-t))/H
        r=b+t*u-positions
        delta=H*u-(end-positions)
        distances,_=swept(r,fraction*delta)
        best=min(best,float(distances.min()))
        for i in np.flatnonzero(distances<R-EPS):
            q=contact_fraction(r[i],delta[i],R)
            if q is not None and t+q*H<T-EPS and (witness is None or t+q*H<witness['time_s']):
                witness=dict(command=controls[i].tolist(),time_s=t+q*H,segment_minimum_m=float(distances[i]))
        positions,velocities=end,new_v
        support=support+H*limit
    assert not (witness is not None and certified_lower>R+EPS)
    return max(0.,certified_lower),best,witness


def main():
    source=HERE.parent/'r1b/evidence/landmarks.json'
    rows=[]
    for row in json.loads(source.read_bytes()):
        if row['outcome']!='goal':continue
        start=row['flight_status'];end=start
        detail=dict(sid=row['sid'],keeper=row['keeper'],registered=start)
        if 'first_flight' in row:
            lb,ub,witness=certificates(row['first_flight'])
            lower=max(lb,row['lower_m']);upper=min(ub,row['upper_m'])
            assert not (lower>R+EPS and upper<R-EPS)
            end='impossible' if lower>R+EPS else 'feasible' if upper<R-EPS else 'unresolved'
            assert start=='unresolved' or start==end
            detail.update(lower_m=lower,upper_m=upper,constant_command=witness,
                          baseline_witness=row['witness'],baseline_upper_m=row['upper_m'],goal_time_s=row['time_to_plane_s'])
        rows.append(dict(**detail,refined=end))
    out=dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             registered=dict(Counter(r['registered'] for r in rows)),
             refined=dict(Counter(r['refined'] for r in rows)),certificates=rows)
    (HERE/'flight_certificates.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['registered'],out['refined'])
    for label in ('feasible','impossible','unresolved'):
        print(next((r for r in rows if r['refined']==label and (label!='feasible' or r['constant_command'])),None))
if __name__=='__main__':main()
