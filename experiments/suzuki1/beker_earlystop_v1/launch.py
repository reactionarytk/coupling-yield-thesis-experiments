import os,sys,subprocess,time
from pathlib import Path
out=Path(os.environ['STOP_OUT']).resolve()
n=int(sys.argv[1])
logs=[(out.parent/f'worker{i}.log').open('a',encoding='utf-8') for i in range(n)]
workers=[subprocess.Popen([sys.executable,str(Path(__file__).with_name('train.py')),str(i),str(n)],stdout=logs[i],stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW) for i in range(n)]
print('worker PIDs', [w.pid for w in workers],flush=True)
while any(w.poll() is None for w in workers):
 time.sleep(20)
 print('outer locks',len(list(out.glob('*.json'))),'inner curves',len(list(out.glob('*_cv?.npz'))),flush=True)
print('exits',[w.returncode for w in workers])
assert all(w.returncode==0 for w in workers)
