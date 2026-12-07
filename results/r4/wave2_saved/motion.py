"""Saved Section 7/8 kinematics and R1-B opportunity accounting. No simulator import."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
TRACE=np.dtype([('step','<u2'),('pre','u1'),('post','u1'),('mode','u1',(2,)),('event','u1'),('flags','u1'),
                ('time','<f8'),('dt','<f8'),('headings','<f8',(2,)),('state','<f8',(2,6,2)),('act','<f4',(2,))])
assert TRACE.itemsize==240


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion(folder, receipt_ref):
    verified=json.loads(subprocess.check_output(['git','show',receipt_ref]))['completion']
    assert verified==json.loads((folder/'completed.json').read_bytes())
    for file,value in verified['file_sha256'].items():
        assert digest(folder/file)==value
    records=np.memmap(folder/'transitions.bin',dtype=TRACE,mode='r')
    assert len(records)==verified['step_attempts']
    indexed={}
    for line in (folder/'episodes.jsonl').open():
        r=json.loads(line)
        if r['keeper'] in ('rush','cautious'):
            i=r['trace_offset']//240
            assert r['trace_offset']==i*240 and r['trace_bytes']==r['steps']*240
            data=records[i:i+r['steps']]
            assert np.array_equal(data['step'],np.arange(r['steps']))
            indexed[r['arm'],r['sid'],r['keeper']]=r,data
    def summarize(arm):
        samples=defaultdict(list);events=Counter();stats=Counter();pair_sids=set()
        for a,sid,k in indexed:
            if k!='rush' or (arm!='all' and a!=arm):continue
            pair_sids.add(sid)
            pair=[indexed[a,sid,who] for who in ('rush','cautious')]
            (r,tr),(c,tc)=pair
            p,q=[t[t['pre']==0] for _,t in pair]
            stats['pairs']+=1
            events[r['outcome']+' to '+c['outcome']]+=1
            for who,(ep,_),t in zip(('rush','cautious'),pair,(p,q),strict=True):
                assert len(t)==ep['possession_steps']
                pre=t['state'][:,0];post=t['state'][:,1]
                kt=post[:,2]-pre[:,2]
                speed=np.linalg.norm(post[:,3],axis=1)
                cmd=4.5*t['act'].astype(float)
                stats[who+'_possession_steps']+=len(t)
                stats[who+'_total_possession_time_s']+=t['dt'].sum()
                stats[who+'_total_keeper_travel_m']+=np.linalg.norm(kt,axis=1).sum()
                def measure(label,values): samples[who+'_'+label].append(np.atleast_1d(values))
                measure('command_speed_m_s',np.linalg.norm(cmd,axis=1))
                measure('command_abs_y_m_s',abs(cmd[:,1]))
                measure('post_speed_m_s',speed)
                measure('post_abs_vy_m_s',abs(post[:,3,1]))
                measure('post_vx_m_s',post[:,3,0])
                measure('path_length_per_episode_m',np.linalg.norm(kt,axis=1).sum())
                measure('requested_minus_outgoing_norm_m_s',np.linalg.norm(cmd-post[:,3],axis=1))
                eligible=(abs(t['dt']-.05)<1e-10)&(post[:,2,0]>13+1e-8)&(post[:,2,0]<24.5-1e-8)&(abs(post[:,2,1])<12-1e-8)
                accel=np.linalg.norm(post[eligible,3]-pre[eligible,3],axis=1)/.05
                measure('interior_full_accel_m_s2',accel)
                stats[who+'_interior_accel_bound_steps']+=int(np.sum(abs(accel-8)<1e-7))
                stats[who+'_interior_full_steps']+=int(eligible.sum())
                if who=='cautious':
                    for cap in ('radial','lateral'):
                        count=ep['cautious_'+cap+'_cap_steps']
                        stats[cap+'_steps']+=count;stats[cap+'_episodes']+=int(count>0)
            count=min(len(p),len(q))
            assert np.array_equal(p['time'][:count],q['time'][:count])
            pr,pc=p[:count],q[:count];stats['paired_incoming_possession_frames']+=count
            delta=np.linalg.norm(pr['act'].astype(float)-pc['act'].astype(float),axis=1)*4.5
            samples['paired_command_difference_m_s'].append(delta)
            for label,ix in [('keeper_position_m',2),('keeper_velocity_m_s',3),('attacker_position_m',0)]:
                distances=np.linalg.norm(pr['state'][:,0,ix]-pc['state'][:,0,ix],axis=1)
                samples['paired_incoming_'+label].append(distances)
                stats['pairs_ever_different_'+label]+=int(np.any(distances>1e-6))
            same=(abs(pr['dt']-.05)<1e-10)&(abs(pc['dt']-.05)<1e-10)
            gap=np.linalg.norm(pr['state'][same,1,3]-pc['state'][same,1,3],axis=1)
            samples['paired_full_post_velocity_difference_m_s'].append(gap)
            stats['paired_full_post_frames']+=int(same.sum())
            stats['pairs_ever_different_command']+=int(np.any(delta>1e-6))
            stats['terminal_different']+=int(r['outcome']!=c['outcome'])
            stats['goals_gained_by_cautious']+=int(r['outcome']!='goal' and c['outcome']=='goal')
            stats['goals_avoided_by_cautious']+=int(r['outcome']=='goal' and c['outcome']!='goal')
            samples['absolute_terminal_time_difference_s'].append([abs(r['terminal_time_s']-c['terminal_time_s'])])
        stats['distinct_starts']=len(pair_sids)
        metrics={}
        for name,blocks in samples.items():
            z=np.concatenate(blocks)
            metrics[name]=dict(n=len(z),mean=float(z.mean()),p95=float(np.quantile(z,.95)),max=float(z.max()))
        return dict(counters=stats,terminal_Rush_to_cautious=events,metrics=metrics)
    return dict(input_receipt=receipt_ref,metrics={arm:summarize(arm) for arm in ['all',*[f'A{i}' for i in range(5)]]})


def main(workspace):
    seven=workspace/'retired-checkouts/football-1v1-rl-owner-reactive-feint-v1/artifacts/reactive-feint-v1/section-7-diagnostic-1950100000'
    eight=workspace/'football-1v1-rl-r4/artifacts/reactive-feint-v1/section-8-fresh-1980100000'
    opp=workspace/'retired-checkouts/football-1v1-rl-r4-r1b/results/r4/r1b/evidence/opportunities.json'
    assert digest(opp)=='14f36b793104a013cf9779b6df7e448cf687dc0112b651f1444ca38d8f75f79a'
    opps=json.loads(opp.read_bytes())
    strata={}
    for opponent in ['direct','dribbling']:
        rows=[r for r in opps if r['opponent']==opponent]
        assert len(rows)==32 and all(r['complete_possession_path'] for r in rows)
        eligible=[r for r in rows if r['status']=='feasible']
        strata[opponent]=dict(assigned=len(rows),status=Counter(r['status'] for r in rows),
                              interception_joint=Counter('rush='+str('rush' in r['actual_interceptions'])+',sac-s1='+str('sac-s1' in r['actual_interceptions']) for r in eligible),
                              feasible_IDs=[r['sid'] for r in eligible],
                              rush_only=[r['sid'] for r in eligible if 'rush' in r['actual_interceptions'] and 'sac-s1' not in r['actual_interceptions']])
    return dict(section7=motion(seven,'eb14022:results/reactive_feint_v1/section_7_owner/verification.json'),
                section8=motion(eight,'84c8f5b:results/r4/section8/verification.json'),r1b=strata)


if __name__=='__main__':
    (HERE/'motion.json').write_text(json.dumps(main(Path(sys.argv[1])),indent=2)+'\n')
