"""Authenticate published members. --full reconstructs both analyses without simulator calls."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tarfile
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
PANELS=('cross','information')
REGENERATED=('landmarks.json','opportunities.json','readback.json')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_raw(panel,dest,result,allowed):
    # Independent standard-library reader of the sealed little-endian layout.
    frame=struct.Struct('<16d14f2f16d14f3B2d')
    outcomes=('ongoing','interception','save','goal','miss','truncated')
    counts=Counter(); terminals=Counter(); prefixes={}; scenarios={}; total=0
    ledger=[json.loads(line) for line in (dest/'episodes.jsonl').read_text().splitlines()]
    assert [[r['sid'],r['cell']] for r in ledger]==allowed
    with zipfile.ZipFile(dest/'traces.zip') as raw:
        assert raw.namelist()==[r['key'] for r in ledger]
        for i,r in enumerate(ledger,1):
            data=raw.read(r['key'])
            assert hashlib.sha256(data).hexdigest()==r['sha256'] and len(data)==r['steps']*frame.size
            sid,cell=r['sid'],r['cell']; lens=0
            for j,entry in enumerate(frame.iter_unpack(data)):
                # pre 0:16, native obs 16:30, action 30:32, post 32:48, next 48:62
                assert entry[14]==j and entry[46]==j+1 and entry[28]==entry[12]
                if entry[28]==0:
                    assert lens==j
                    lens+=1
                assert bool(entry[63] or entry[64])==(j==r['steps']-1)
            initial=(r['latent'],r['steering'],data[:184])
            assert initial==scenarios.setdefault(sid,initial)
            prefixes[sid,cell]=hashlib.sha256(data[:lens*frame.size]).digest()
            counts[cell]+=1;terminals[cell,outcomes[entry[62]]]+=1
            total+=r['steps'];assert r['counters']==[i,total,i]
    assert total==result['transitions']
    if panel=='cross':
        for sid in scenarios:
            for algo in ('ppo','sac'):
                for seed in range(3):
                    name=f'{algo}-s{seed}'
                    assert prefixes[sid,name+'.LL']==prefixes[sid,name+'.LA']
                    assert prefixes[sid,name+'.AL']==prefixes[sid,'AA']
    for cell,n in counts.items():
        record=result['cells']['all'][cell]
        assert record['n']==n
        assert [record[k] for k in ('interceptions','saves','goals','misses','truncations')]==[
            terminals[cell,outcome] for outcome in outcomes[1:]]
    assert sum(counts.values())==result['assigned']


def verify(folder, full):
    index=json.loads((folder/'receipt.json').read_bytes())
    assert sha(folder/'r4-cross.registered.json')==index['scientific_reservation_sha256']
    for name,h in index['tables'].items():
        assert sha(folder/name)==h
    allowed=json.loads((HERE.parent/'wave2/allowlist.json').read_bytes())
    for panel in PANELS:
        record=index['panels'][panel]
        bundle=folder/record['archive']
        assert sha(bundle)==record['archive_sha256']
        with tempfile.TemporaryDirectory() as scratch, tarfile.open(bundle,'r:xz') as stream:
            dest=Path(scratch)
            assert stream.getnames()==sorted(record['files'])
            for member in stream:
                assert member.isfile() and Path(member.name).name==member.name
                with (dest/member.name).open('xb') as outfile:
                    shutil.copyfileobj(stream.extractfile(member),outfile)
                assert sha(dest/member.name)==record['files'][member.name]
            result=json.loads((dest/'readback.json').read_bytes())
            assert result['verified'] and [result['assigned'],result['transitions'],result['assigned']]==record['counters']
            verify_raw(panel,dest,result,allowed[panel])
            if full:
                from analysis import verify as readback
                readback(panel,dest)
                assert all(sha(dest/name)==record['files'][name] for name in REGENERATED)
    assert sum(r['counters'][0] for r in index['panels'].values())==1600
    assert sum(r['counters'][1] for r in index['panels'].values())<=256000
    assert index['scheduler']['elapsed_s']<=900 and index['scheduler']['returncode']==0
    return index


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(HERE.parent/'wave2'))
    assert __debug__
    index=verify(HERE,args.full)
    print({k:v['counters'] for k,v in index['panels'].items()})
