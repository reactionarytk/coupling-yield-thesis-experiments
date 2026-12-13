"""Instrument the pinned upstream training function. Run in benchmark_v2, one writer per split."""
import perera as p
from audit import *
import inspect,types,time,pandas as pd
from torch.utils.data import DataLoader
def fit(j,stop=500):
 p.prepare(j);p.seed()
 nn=p.net()
 def shared(self,rmols,eye,prod):
  return p.mapped(self,torch.stack([*rmols,prod],1),eye)
 nn.forward=types.MethodType(shared,nn)
 target=torch.tensor(p.y[:4032],dtype=torch.float32)
 def batch(ix):
  return (*p.lookup[ix].T,target[ix])
 loader=DataLoader(range(4032),128,shuffle=True,drop_last=True,collate_fn=batch)
 path=D/f'fresh_{j}.pt'
 sig=sha(json.dumps([p.split,hashfile(H/'protocol.json'),hashfile(H/'perera.py'),hashfile(__file__),p.man['author_code']],sort_keys=True).encode())
 history=[]
 def resume(opt,sch):
  if not path.exists():return 0
  q=ck(path);assert q['signature']==sig
  nn.load_state_dict(q['net']);opt.load_state_dict(q['opt']);sch.load_state_dict(q['sch'])
  history.extend(q['history'])
  random.setstate(q['random']);np.random.set_state(q['numpy'])
  torch.set_rng_state(q['cpu']);torch.cuda.set_rng_state(q['gpu'])
  assert len(history)*31==sch.last_epoch==q['updates']
  print('resumed',j,len(history),flush=True)
  return len(history)
 def finish(e,opt,sch,err,norm,start):
  assert sch.last_epoch==31*e
  mae=float(torch.stack(err).mean())*p.sd
  gn=float(torch.stack(norm).mean())
  assert np.isfinite([mae,gn]).all()
  history.append(dict(split=j,epoch=e,updates=sch.last_epoch,train_MAE=mae,preclip_grad=gn,lr=opt.param_groups[0]['lr'],seconds=time.time()-start))
  if e%10==0 or e in [1,stop]:
   tmp=path.with_suffix('.part')
   torch.save(dict(signature=sig,split=p.split,protocol=load(H/'protocol.json'),history=history,epoch=e,updates=sch.last_epoch,net=nn.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),random=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),stats=(p.mu,p.sd),augmentation=None,validation_best=None),tmp)
   tmp.replace(path)
   print(history[-1],flush=True)
   pd.DataFrame(history).to_csv(D/f'curve_{j}.csv',index=False)
 s=inspect.getsource(p.M.training)
 def edit(x,t):
  nonlocal s
  assert s.count(x)==1,x
  s=s.replace(x,t)
 edit('for epoch in range(n_epochs):','for epoch in range(resume(optimizer,lr_scheduler),stop):\n        errors=[];norms=[]')
 edit('torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)','norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=5.0,error_if_nonfinite=True))\n            errors.append((pred.detach()-labels).abs().mean())')
 # The upstream row penalty is separable across examples. Vectorize the identical expression.
 s=s[:s.index('loss_c =')]+'''loss_c = (labels.square()*out[:,:,0].square().sum(dim=1)/torch.var(out[:,:,0],dim=1,correction=0)).mean()
            '''+s[s.index('loss += loss_a'):]
 s=s[:s.index('            train_loss =')]+'''        finish(epoch+1,optimizer,lr_scheduler,errors,norms,start_time)
    return net
'''
 ns={**vars(p.M),'resume':resume,'finish':finish,'stop':stop}
 exec(compile(s,'author_training_instrumented','exec'),ns)
 ns['training'](nn,torch.device('cuda'),loader,None,p.mu,p.sd)
 if len(history)==500:
  assert history[-1]['updates']==15500
  res=p.infer(nn,j,'GNAN_fresh500')
  print(res,flush=True)
  save(f'fresh_{j}.json',res)
  pd.DataFrame(history).to_csv(H/f'learning_curves_{j}.csv',index=False)
if __name__=='__main__':fit(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 500)

