"""Wave two foreground worker. Synthetic and saved-frame parity never call reset or step."""
from dataclasses import asdict
import hashlib
import json
import mmap
from pathlib import Path
import struct
import sys
import time
import zipfile
import numpy as np
import torch
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv
from football_rl.evaluation import positioning_keeper
from football_rl.research.controllers import phase_action
from endpoints import model
from controllers import PossessionPlanner, path_hint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / 'artifacts/r4-wave2-2104000000'
MODEL_DIR = ROOT.parent / 'football-1v1-rl/artifacts/m3-official-v1/official-01'
CONFIG = json.loads((ROOT / 'configs/m3_official.json').read_bytes())
C = PitchConfig(**CONFIG['pitch'])
NAMES = [f'{a}-s{i}' for a in ('ppo', 'sac') for i in range(3)]
OUTCOMES = ['ongoing', 'interception', 'save', 'goal', 'miss', 'truncated']
CROSS = ['AA'] + [f'{name}.{arm}' for name in NAMES for arm in ('LL', 'LA', 'AL')]
INFO = ['current', 'history', 'oracle']
PANELS = {'cross': (range(2104000000,2104000064), CROSS, 194560),
          'information': (range(2104001000,2104001128), INFO, 61440)}
REC = np.dtype([('pre','<f8',(16,)), ('obs','<f4',(14,)), ('act','<f4',(2,)),
                ('post','<f8',(16,)), ('next','<f4',(14,)), ('outcome','u1'), ('term','u1'),
                ('trunc','u1'), ('reward','<f8'), ('fraction','<f8')])
SCALES = FootballEnv(config=C).scales


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def snapshot(s):
    return (*s.attacker,*s.attacker_v,*s.keeper,*s.keeper_v,*s.ball,*s.ball_v,
            s.shot,s.time,s.steps,np.nan if s.target_y is None else s.target_y)


def load_models():
    env = FootballEnv(config=C)
    policies = {'AA': positioning_keeper(C, 'rush')}
    checks = {}
    for name in NAMES:
        path, = (MODEL_DIR/name).glob('*.zip')
        record = json.loads((ROOT/'results/m3_official'/name/'run.json').read_bytes())
        assert sha(path) == record['checkpoint_sha256'], name
        policy, checks[name] = model(name, CONFIG, env.observation_space, env.action_space, path)
        policies[name] = lambda obs, p=policy: p.predict(obs, deterministic=True)[0]
    return policies, checks


def controller(cell, policies, hint=None):
    rush = policies['AA']
    if cell in INFO:
        possession, flight = PossessionPlanner(cell, hint), rush
    elif cell == 'AA':
        possession = flight = rush
    else:
        name, arm = cell.split('.')
        learned = policies[name]
        possession = learned if arm[0] == 'L' else rush
        flight = learned if arm[1] == 'L' else rush
    return lambda obs: phase_action(obs, possession, flight)


def run_panel(panel, policies):
    ids, cells, cap = PANELS[panel]
    dest = OUTPUT / panel
    dest.mkdir()
    consumed = [0, 0, 0]  # attempted resets, attempted transitions, completed episodes
    started = time.monotonic()
    with (dest/'counters.u64').open('x+b') as journal:
        journal.write(bytes(24)); journal.flush()
        with mmap.mmap(journal.fileno(), 24) as live, (dest/'episodes.jsonl').open('x', buffering=1) as log, \
             zipfile.ZipFile(dest/'traces.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1) as traces:
            for sid in ids:
                opp = ('direct','dribbling')[sid%2]
                env = FootballEnv(config=C,opponent=opp)
                for cell in cells:
                    assert consumed[0] < len(ids)*len(cells)
                    consumed[0] += 1
                    live[:] = struct.pack('<3Q',*consumed)
                    obs, meta = env.reset(seed=sid, options={'scenario_id':sid})
                    assert (meta['scenario_id'], meta['opponent_id']) == (sid,opp)
                    act = controller(cell, policies, path_hint(env) if cell=='oracle' else None)
                    records = np.zeros(160, dtype=REC)
                    latent = asdict(env.scenario)
                    steer = asdict(env.steering) if env.steering else None
                    n = 0
                    while env.state.outcome == 'ongoing':
                        record = records[n]
                        record['pre'] = snapshot(env.state)
                        record['obs'] = obs
                        action = act(obs)
                        assert action.dtype == np.float32 and env.action_space.contains(action)
                        record['act'] = action
                        assert n < 160 and consumed[1] < cap
                        consumed[1] += 1
                        live[:] = struct.pack('<3Q',*consumed)
                        obs,reward,term,trunc,info = env.step(action)
                        record['next'] = obs
                        record['post'] = snapshot(env.state)
                        record['outcome'] = OUTCOMES.index(info['outcome'])
                        record['reward'],record['term'],record['trunc'] = reward,term,trunc
                        record['fraction'] = info.get('event_fraction',1.)
                        n += 1
                    key = f'{sid}/{cell}.bin'
                    raw = records[:n].tobytes()
                    traces.writestr(key,raw)
                    consumed[2] += 1
                    live[:] = struct.pack('<3Q',*consumed)
                    log.write(json.dumps(dict(sid=sid,cell=cell,opponent=opp,latent=latent,steering=steer,
                            steps=n,key=key,sha256=hashlib.sha256(raw).hexdigest(),counters=consumed))+'\n')
    dump(dest/'collection.json',dict(counters=consumed,seconds=time.monotonic()-started,
         traces_sha256=sha(dest/'traces.zip'),episodes_sha256=sha(dest/'episodes.jsonl'),updates=0))


def execute():
    import os
    from analysis import verify
    # Scheduler enters this process by runpy after validation. Standalone calls
    # cannot spend the allocation. Bind to the entered PID and live claim.
    events = [json.loads(p.read_bytes()) for p in sorted((ROOT.parent/'coordination/wave2/scheduler/events').glob('*.json'))]
    enters = [e for e in events if e['kind']=='enter' and e['job']=='r4-cross' and e['worker'][0]==os.getpid()]
    assert len(enters)==1 and not any(e['kind']=='release' and e.get('claim')==enters[0]['claim'] for e in events)
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1 and __debug__
    assignments = json.loads((HERE/'allowlist.json').read_bytes())
    assert assignments == {p:[[sid,c] for sid in ids for c in cells] for p,(ids,cells,_) in PANELS.items()}
    OUTPUT.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    try:
        with torch.inference_mode():
            policies, checks = load_models()
            before = {name:check() for name,check in checks.items()}
            for panel in PANELS:
                run_panel(panel,policies)
                verify(panel, OUTPUT/panel)
            assert before == {name:check() for name,check in checks.items()}
        dump(OUTPUT/'completed.json',dict(model_tensors=before,claim=enters[0]['claim'],
             seconds=time.monotonic()-start,updates=0,panels={p:json.loads((OUTPUT/p/'collection.json').read_bytes()) for p in PANELS}))
    except BaseException as error:
        dump(OUTPUT/'failure.json',dict(exception=repr(error),seconds=time.monotonic()-start))
        raise


if __name__=='__main__':
    assert sys.argv[1:]==['execute'] and __debug__
    execute()

