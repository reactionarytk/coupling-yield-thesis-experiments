"""Foreground watcher, one instance per workspace. Does not launch, stop or tune any model.
Run after committing code. Only known, generated summary files and the two progress documents are eligible.
"""
import sys,time,subprocess,os,json,hashlib,zipfile
from pathlib import Path
from datetime import datetime
import torch
from archive import filehash
from data import D,H,plans
from restore_test import check
from score import ck
root=Path('repo').resolve()
rel=H.relative_to(root).as_posix()
branch='research/suzuki1-literature-benchmark-gnn-v2'
base='86a6f20b5f1666df7454233ad126121b9fe8601f'
def git(*args,timeout=200,check=True):
 p=subprocess.run(['git','-C',str(root),*args],capture_output=True,timeout=timeout,env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GCM_INTERACTIVE':'never'})
 if check and p.returncode:raise RuntimeError('git '+args[0]+' failed: '+str(p.returncode))
 return p.returncode,p.stdout.decode('utf8',errors='replace').strip()
def call(*v):
 subprocess.run([sys.executable,str(H/(v[0]+'.py')),*v[1:]],check=True)
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
def save(tag,summary):
 assert git('branch','--show-current')[1]==branch and git('merge-base','--is-ancestor',base,'HEAD')[0]==0
 dest=Path('backup').resolve()
 pkg=dest/f'LB2_{tag}.zip'
 record=dest/f'{tag}.state.json'
 if record.exists() and json.loads(record.read_text(encoding='utf8')).get('complete'):return
 if not record.exists():
  print('milestone',tag,flush=True)
  if not (dest/f'LB2_{tag}_private.zip').exists():call('checkpoint_export',tag)
  if tag.startswith('Ypilot') and not (dest/f'LB2_{tag}Full_private.zip').exists():
   call('archive',tag+'Full','Y1_product_scaffold_1_1.pt')
  call('receipts')
  if tag.startswith('Small'):call('control_test')
  for cmd in [('score','outer'),('paired_eval',),('partial',),('refresh',)]:call(*cmd)
  # Reject unknown or private paths. Generated summaries only.
  known='overall_metrics fold_metrics seed_metrics high_yield_metrics fixed_candidate_metrics paired_bootstrap partial_intervals completed_fold_metrics completed_fold_screening completed_fold_fixed learning_curves development_metrics capacity_diagnostics literature_baseline_metrics representation_metrics cross_attention_metrics ablation_metrics training_status aligned_summary decisions attention_checks'
  files=[v+'.csv' for v in known.split()]+[v+'.png' for v in 'intervals capacity_curves selection external attention complement'.split()]+['REPORT.md','recovery_manifest.json','README.md']
  docs='docs/当前论文进度.md'
  for path in (root/docs,H/'README.md'):
   with path.open('a',encoding='utf8') as h:h.write('\n\nLB2 '+tag+' '+summary+'\n')
  names=[docs]+[rel+'/'+n for n in files if (H/n).exists()]
  assert all((root/n).stat().st_size<4*1024*1024 for n in names)
  assert git('diff','--cached','--quiet',check=False)[0]==0
  git('-c','core.autocrlf=false','add','--',*names)
  git('commit','-q','--only','-m','Suzuki1 LB2 '+tag,'--',*names)
  sha=git('rev-parse','HEAD')[1]
  dump(record,dict(sha=sha,complete=False))
 sha=json.loads(record.read_text(encoding='utf8'))['sha']
 assert git('rev-parse','HEAD')[1]==sha
 bundle=dest/(tag+'.bundle');patch=dest/(tag+'.patch');pub=dest/(tag+'_public.zip')
 if not bundle.exists():git('bundle','create',str(bundle),base+'..HEAD')
 git('bundle','verify',str(bundle))
 git('diff','--binary',base,'HEAD','--output='+str(patch))
 git('archive','-o',str(pub),'HEAD',rel,'docs/当前论文进度.md')
 with zipfile.ZipFile(pkg.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
  for item in [bundle,patch,pub]:z.write(item,item.name)
 pkg.with_suffix('.part').replace(pkg)
 receipt=check(pkg)
 assert receipt['commit']==sha
 verified=False
 try:
  code,_=git('-c','credential.interactive=false','push','origin','HEAD:refs/heads/'+branch,timeout=35,check=False)
  if code==0:
   remote=git('ls-remote','--heads','origin',branch,timeout=30)[1]
   verified=remote.split()[0]==sha
 except Exception:verified=False
 dump(record,dict(sha=sha,private_manifest=f'LB2_{tag}_private.json',public=receipt,pushed_and_read_back=verified,complete=True))
 print(tag,sha,'verified remote',verified,flush=True)
def status():
 cache={}
 def done(n):
  if n not in cache:
   p=D/(n+'.pt')
   cache[n]=p.exists() and bool(ck(p)['done'])
  return cache[n]
 if done('Y1_product_scaffold_1_1'):yield 'Ypilot','已完成首个开发组的 Y0、Y1 和 Y2。开发指标不作为外层成绩。'
 if all(done(f'small_{i}_{m}') for i in range(1,5) for m in ['G0','G1','G-FFN','F2','F4','F5','F-FFN']):yield 'Small28','完成 4 组精简模型及内部融合对照。按 decisions.csv 判断是否扩展。'
 for m in ('N0','Y0','Y1'):
  for total in ([5,10,15] if m=='N0' else [1,5,10,15]):
   if all(done(f'{m}_{k}_0') for k in list(plans)[:total]):
    yield f'{m}fold{total}',f'{m} 已完成前 {total} 个外层折，按协议分别统计，不跨方向合并。'
def main():
 while True:
  try:
   tags=list(status())
   for name,note in tags:save(name,note)
   if len(tags)==13 or '--once' in sys.argv:break
  except Exception as exc:
   import traceback
   traceback.print_exc()
   if '--once' in sys.argv:raise
  time.sleep(90)
if __name__=='__main__':main()
