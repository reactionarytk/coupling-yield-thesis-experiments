"""Fixed author DA recipe adapted to local group holdouts. Checkpoint per epoch."""
from yield_input import *
import torch,math
from transformers import BertForSequenceClassification,BertConfig,get_linear_schedule_with_warmup
device=os.environ.get('YDEVICE','cuda')
torch.set_num_threads(4 if device=='cpu' else 1)
config=read(H/'yield_protocol.json')
batch=config['batch'];steps=config['epochs']
mixed=device=='cuda' and torch.cuda.is_bf16_supported()
def init():
 cfg=BertConfig.from_json_file(str(B/'config.json'));cfg.num_labels=1;cfg.hidden_dropout_prob=config['dropout']
 net=BertForSequenceClassification(cfg)
 w=torch.load(B/'pytorch_model.bin',map_location='cpu',weights_only=True)
 net.bert.load_state_dict({k[5:]:v for k,v in w.items() if k.startswith('bert.')},strict=True)
 return net.to(device)
def go(net,x):
 z=np.zeros((len(x),max(map(len,x))),dtype='int64')
 for i,r in enumerate(x):z[i,:len(r)]=r
 z=torch.from_numpy(z).to(device)
 with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=mixed):
  return net(input_ids=z,attention_mask=z.ne(0).long()).logits.flatten().float()
@torch.no_grad()
def infer(net,data,mu,sd,rep=1):
 net.eval()
 q=torch.cat([go(net,data[i:i+batch]) for i in range(0,len(data),batch)]).cpu().numpy()
 return np.clip(q.reshape(-1,rep).mean(1)*sd+mu,0,100)
def fit(k,j,mode):
 seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 train,ix,val,b,extra,au=generate(k,j,mode)
 a=plans[k][4][j-1][0] if j else plans[k][0]
 assert len(set(ix))==len(a) and set(ix)==set(a) and not set(ix)&set(b)
 mu=y[a].mean();sd=y[a].std(ddof=1);targets=torch.tensor((y[ix]-mu)/sd,dtype=torch.float32,device=device)
 file=D/f'{mode}_{k}_{j}.pt'
 sign=sha([digest(__file__),digest(H/'yield_input.py'),config,ids[a].tolist(),ids[b].tolist(),digest(B/'pytorch_model.bin')])
 model=init()
 layers=list(model.named_parameters())
 opt=torch.optim.AdamW([dict(params=[p for n,p in layers if any(t in n for t in ('bias','LayerNorm.weight'))==u],weight_decay=0. if u else .01) for u in (True,False)],lr=config['lr'],foreach=True)
 sch=get_linear_schedule_with_warmup(opt,0,steps*math.ceil(len(ix)/batch))
 hist=[];best=None;best_mae=1e9
 if file.exists():
  checkpoint=torch.load(file,map_location='cpu',weights_only=False);assert sign==checkpoint['signature']
  if checkpoint['done']:return
  for key,t in [('model',model),('opt',opt),('lr',sch)]:t.load_state_dict(checkpoint[key])
  hist,best,best_mae=checkpoint['hist'],checkpoint['best'],checkpoint['best_mae']
  np.random.set_state(checkpoint['np']);random.setstate(checkpoint['random']);torch.set_rng_state(checkpoint['cpu'])
  if device=='cuda':torch.cuda.set_rng_state(checkpoint['cuda'])
  del checkpoint
 print('start',mode,k,j,au,device,mixed,flush=True)
 for it in range(len(hist)+1,steps+1):
  model.train();t=time.time();errors=[];norm=[]
  indices=np.random.permutation(len(ix))
  for pos in range(0,len(ix),batch):
   ii=indices[pos:pos+batch];opt.zero_grad(set_to_none=True)
   sub=8 if device=='cuda' else 16
   for i in range(0,len(ii),sub):
    ib=ii[i:i+sub]
    diff=go(model,[train[v] for v in ib])-targets[ib]
    (diff.square().sum()/len(ii)).backward()
    errors.append(diff.detach().abs().sum())
   norm.append(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
   opt.step();sch.step()
  pred=infer(model,val,mu,sd) if j or it==steps else None
  mae=float(np.mean(abs(pred-y[b]))) if j else None
  if j and mae<best_mae:
   best_mae=mae;best={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
  p2=infer(model,extra,mu,sd,10) if extra is not None and it==steps else None
  hist.append(dict(epoch=it,train=float(torch.stack(errors).sum())*sd/len(ix),val=mae,seconds=time.time()-t,norm=float(torch.stack(norm).mean())))
  ck=dict(signature=sign,model=model.state_dict(),opt=opt.state_dict(),lr=sch.state_dict(),hist=hist,stats=(mu,sd),best=best,best_mae=best_mae if j else None,idx=b,pred=pred,Y2=p2,done=it==steps,np=np.random.get_state(),cpu=torch.get_rng_state(),random=random.getstate(),cuda=torch.cuda.get_rng_state() if device=='cuda' else None,augment=config,coverage=au,n_params=sum(p.numel() for p in model.parameters()))
  temp=file.with_suffix('.part');torch.save(ck,temp);temp.replace(file)
  print(mode,k,j,hist[-1],flush=True)
if __name__=='__main__':
 verify()
 for k in list(plans)[:int(sys.argv[1])]:
  for mode in sys.argv[3:]:fit(k,int(sys.argv[2]),mode)
