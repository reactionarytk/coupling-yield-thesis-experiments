"""Optional four CPU workers for jobs 216-279 only, launch near start with launch.py 8.
Use private temporary folders per worker to avoid races when a forward worker catches up."""
import sys,os,subprocess
from pathlib import Path
out=Path(os.environ['STOP_OUT'])
if len(sys.argv)==1:
 procs=[]
 for i in range(4):
  f=(out.parent/f'tail{i}.log').open('a')
  procs.append(subprocess.Popen([sys.executable,__file__,str(i)],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW))
 assert all(p.wait()==0 for p in procs)
else:
 import train as s
 from shutil import copyfile
 j=int(sys.argv[1]);tmp=out.parent/f'work{j}';tmp.mkdir(exist_ok=True)
 s.O=tmp;s.init()
 for name,key in list(reversed(s.jobs[216:]))[j::4]:
  pref=name+'_'+key;fin=out/(pref+'.npz')
  if fin.exists():continue
  copyfile(out/('cv_'+key+'.npz'),tmp/('cv_'+key+'.npz'))
  s.run(name,key)
  if fin.exists() or (out/(pref+'_cv0.npz')).exists():continue
  for file in [tmp/(pref+f'_cv{i}.npz') for i in range(4)]+[tmp/(pref+'.json'),tmp/fin.name]:
   if not (out/file.name).exists():file.rename(out/file.name)

