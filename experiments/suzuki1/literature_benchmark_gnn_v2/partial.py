"""Report completed folds alongside exactly paired reference arms, never rank incomplete protocols."""
from paired_eval import *
def main():
 verify();data0=list(gather());out=[];screening=[];fixed=[];intervals=[]
 for p in ['product_scaffold','boryl_unseen','leaving_unseen']:
  for m in ['N0','Y0','Y1','Y2']:
   frames=[v for v in data0 if v[0].startswith(p) and m in v[-1]]
   if not frames:continue
   frames=[(k,b,g,{a:z for a,z in pp.items() if a in ['RF','RFtuned','XGB','M3','M4','F1','F2','F4','N0','Y0','Y1','Y2',m]}) for k,b,g,pp in frames]
   status='outer' if len(frames)==5 else 'partial'
   for k,b,g,pp in frames:
    lock=top(pp['RF'],ids[b],.1)
    for arm,z in pp.items():
     meta=dict(comparator=m,scope=status,protocol=p,fold=k[-1],model=arm)
     out.append(dict(**meta,**metrics(z,y[b])))
     fixed.append(dict(**meta,misses=int(sum(y[b][lock]<80)),**metrics(z[lock],y[b][lock])))
     for f in [.05,.1,.2]:screening.append(dict(**meta,budget=f,**screen(z,y[b],top(z,ids[b],f))))
   if status=='partial':intervals.extend([v for v in analyze(frames,p,scope=status) if v['arm']==m])
 if not intervals and (H/'partial_intervals.csv').exists():
  pd.read_csv(H/'partial_intervals.csv').iloc[0:0].to_csv(H/'partial_intervals.csv',index=False)
 put('completed_fold_metrics',out);put('completed_fold_screening',screening);put('completed_fold_fixed',fixed);put('partial_intervals',intervals)
 development()
if __name__=='__main__':main()
