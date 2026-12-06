"""Exercise the submitted driver with accepted native frames. No resets or simulator steps."""
from dataclasses import fields
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from football_rl.env import FootballEnv, State
from analysis import check_trace
from driver import C, HERE, NAMES, OUTCOMES, REC, controller, dump, load_models, sha, snapshot
from controllers import PathHint, PossessionPlanner

SOURCE='34d89ab06b471e6e461054c6e6592bb4c304c69d8bc3395af8c0c39d32e2087f'


def main(path):
    assert sha(path)==SOURCE
    env=FootballEnv(config=C)
    policies,checks=load_models()
    digest={};examples={};counts={};terminal={};direct_dribble=set()
    with gzip.open(path,'rt') as stream:
        for line in stream:
            row=json.loads(line)
            name=row['keeper']; trace=row['trace']; opp=row['opponent']
            baseline='AA' if name=='rush' else name+'.LL'
            released=any(x['post']['shot'] for x in trace)
            key=f'{baseline}/{opp}/'+('terminal_release' if released and not trace[-1]['pre']['shot'] else 'release' if released else 'intercept')
            if key in digest:
                continue
            cells=['AA',*[n+'.AL' for n in NAMES]] if name=='rush' else [name+'.LL',name+'.LA']
            controllers=[controller(c,policies) for c in cells]
            log=hashlib.sha256(); joined=[];frames=np.zeros(len(trace),REC)
            direct_dribble.add(opp)
            for j,(x,f) in enumerate(zip(trace,frames,strict=True)):
                for source,dst,ob in [('pre','pre','obs'),('post','post','next')]:
                    state={k:(np.array(v) if isinstance(v,list) else v) for k,v in x[source].items()}
                    env.state=State(**state)
                    f[dst]=snapshot(env.state)
                    f[ob]=env._observation()
                f['act']=x['action'];f['outcome']=OUTCOMES.index(x['post']['outcome'])
                f['term']=x['terminated'];f['trunc']=x['truncated'];f['fraction']=x['fraction'];f['reward']=x['reward']
                obs=f['obs']
                assert np.array_equal(controllers[0](obs),f['act'])
                if not obs[12]:
                    for act in controllers[1:]:
                        assert act(obs).tobytes()==f['act'].tobytes()
                    log.update(f.tobytes())
                    joined.append(dict(observation=obs.tolist(),submitted=f['act'].tolist(),post_shot=bool(f['post'][12])))
            check_trace(dict(sid=row['sid'],cell=baseline,opponent=opp,latent=row['latent'],steering=row['steering']),frames)
            digest[key]=log.hexdigest();counts[key]=len(joined)
            terminal[key]=dict(outcome=trace[-1]['post']['outcome'],incoming_shot=trace[-1]['pre']['shot'],
                               outgoing_shot=trace[-1]['post']['shot'])
            if name=='rush' and key.endswith('/release'):
                examples[key]=joined
    assert direct_dribble=={'direct','dribbling'} and all(any(k.startswith(n+'.LL/') for k in digest) for n in NAMES)
    # Manufactured native frames make each phase branch identifiable. The frame
    # after a terminal does not request a command. Vary the hidden aim/speed
    # behind the oracle input and verify the exported capability is identical.
    from types import SimpleNamespace
    from controllers import path_hint
    assert [f.name for f in fields(PathHint)]==['dribble_speed','release_distance','steering']
    hint=PathHint(4.,10.,None)
    obs=np.array(examples['AA/direct/release'][0]['observation'],dtype='f4')
    for aim,v in [(-3.,15.),(3.,25.)]:
        fake=SimpleNamespace(scenario=SimpleNamespace(dribble_speed=4.,release_distance=10.,target_y=aim,shot_speed=v),steering=None)
        assert path_hint(fake)==hint
        for kind in ('current','history','oracle'):
            act=controller(kind,policies,path_hint(fake) if kind=='oracle' else None)
            assert np.array_equal(act(obs),PossessionPlanner(kind,hint if kind=='oracle' else None)(obs))
            shot=obs.copy();shot[12]=1;shot[10]=.8
            assert np.array_equal(act(shot),policies['AA'](shot))
    return dict(source_traces_sha256=SOURCE,submitted_driver='driver.controller -> phase_action',
                live_resets=0,live_steps=0,models={k:f() for k,f in checks.items()},
                frames=counts,prefix_sha256=digest,terminal=terminal,native_AA_prefixes=examples)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode():
        receipt=main(Path(sys.argv[1]))
    dump(Path(sys.argv[2]),receipt)

