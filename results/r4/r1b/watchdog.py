"""External shared deadline for the two serial R1-B phases."""
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

folder=Path('artifacts/r4/r1b-950042000-timing')
assert not Path('artifacts/r4/r1b-950042000').exists() and shutil.disk_usage('.').free>=2*1024**3
folder.mkdir(parents=True,exist_ok=False)
thread_env=dict.fromkeys(('OMP_NUM_THREADS','OMP_THREAD_LIMIT','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'),'1')
env={**os.environ,**thread_env,'PYTHONPATH':'src','PYTHONDONTWRITEBYTECODE':'1'}
start=time.monotonic()
receipt=dict(start_unix_s=time.time(),ceiling_s=1800,thread_env=thread_env,phases=[])
try:
    for mode in ('collect','verify'):
        cmd=[sys.executable,'-B','results/r4/r1b/run.py',mode]
        with (folder/(mode+'.log')).open('xb') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=proc.wait(timeout=max(0,1800-(time.monotonic()-start)))
            except BaseException:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
                raise
        receipt['phases'].append(dict(mode=mode,returncode=rc,end_offset_s=time.monotonic()-start))
        if rc:raise SystemExit(rc)
finally:
    receipt['elapsed_s']=time.monotonic()-start
    (folder/'wall_clock.json').write_text(json.dumps(receipt,indent=2)+'\n')
