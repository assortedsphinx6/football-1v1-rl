"""Check each feasible flight certificate with single-command, earliest-event geometry."""
from pathlib import Path
import json
import numpy as np
from football_rl.config import PitchConfig
from football_rl.env import bounded_action,project_motion
from football_rl.geometry import contact_fraction,field_crossing,first_event

here=Path(__file__).resolve().parent
certs=json.loads((here/'flight_certificates.json').read_bytes())['certificates']
raw=json.loads((here.parent/'r1b/evidence/landmarks.json').read_bytes())
states={(p['sid'],p['keeper']):p['first_flight'] for p in raw if 'first_flight' in p}
cfg=PitchConfig()
verified=0
for r in certs:
    if r['refined']!='feasible':continue
    s=states[r['sid'],r['keeper']]
    k,v,b,u=[np.array(s[key]) for key in ('keeper','keeper_v','ball','ball_v')]
    w=r['constant_command']
    cmd=bounded_action(np.array(w['command'] if w else r['baseline_witness'][:2],dtype=np.float32))
    for j in range(int(np.ceil(r['goal_time_s']/cfg.dt))):
        end,v=project_motion(k,v,cmd,cfg,cfg.dt)
        delta=cfg.dt*u
        q,event=first_event(contact_fraction(b-k,delta-(end-k),cfg.reach),
                            field_crossing(b,delta,cfg,s['target_y']),True)
        if event!='ongoing':break
        k,b=end,b+delta
    assert event=='save' and (j+q)*cfg.dt<r['goal_time_s'],(r['sid'],r['keeper'])
    if w:assert abs((j+q)*cfg.dt-w['time_s'])<1e-9
    verified+=1
print(f'{verified} of {sum(r["refined"]=="feasible" for r in certs)} constructive witnesses reached a legal save before the goal plane.')
