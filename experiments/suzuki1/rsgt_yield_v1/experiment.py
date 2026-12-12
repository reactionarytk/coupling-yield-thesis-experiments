from network import *
import audit as db
import pandas as pd
import resource
def init():
    global rows,ids,y,plans,data
    plans=db.setup();rows=db.rows;ids=db.ids;y=db.y
    data=read('tensors.pkl')
def arrays(key,i):
    a,c,b,g,bank=plans[key]
    if i:a,b=bank[i-1]
    assert not set(g[a])&set(g[b]) and not set(g[np.r_[a,b]])&set(g[c])
    flags=db.info((key,i,a,b))
    tr,te,_=condition_matrices(rows,a,b,True)
    x=np.vstack((tr.toarray(),te.toarray()))
    start=tr.shape[1]-8
    ok=x[:len(a),start+2:start+4].sum(1)==0
    v=x[:len(a),start:start+2][ok]
    temp=x[:,start:start+2]
    temp[:]=(temp-v.mean(0))/v.std(0).clip(min=.01)
    temp[x[:,start+2:start+4].sum(1)>0]=0
    def create(ix,f):
        batches=[]
        perm=np.argsort([data[t][0].sum() for t in ix],kind='stable')
        for j in range(0,len(ix),64):
            u=perm[j:j+64]
            batches.append((u,pack([data[t] for t in ix[u]],f[u],flags[ix[u]])))
        return batches
    return a,b,x.shape[1],create(a,x[:len(a)]),create(b,x[len(a):])
def folder(tag):
    path=ROOT/'runs'/tag
    path.mkdir(parents=True,exist_ok=True)
    return path
def infer(model,batches,n):
    model.eval()
    pred=np.empty(n)
    with torch.no_grad():
        for j,b in batches:pred[j]=model(b).numpy()*100
    assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=100
    return pred
def fit(key,i,mode,seed,arr,tag):
    a,b,nc,tr,te=arr
    path=folder(tag)/(key+'_'+str(i)+'_'+mode+'_'+str(seed)+'.pt')
    if path.exists():return
    tmp=path.with_suffix('.part')
    t=time.time()
    torch.manual_seed(seed)
    model=Net(nc,mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,foreach=True)
    maxep=CONFIG['epochs']
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,maxep)
    train=torch.tensor(y[a]/100,dtype=torch.float32)
    history=[];elapsed=0.
    signature=sha([CONFIG,key,i,mode,seed,ids[a].tolist(),ids[b].tolist()])
    if tmp.exists():
        prev=torch.load(tmp,weights_only=False)
        state=prev  # A final-round save may still be awaiting inference.
        assert prev['signature']==signature
        model.load_state_dict(prev['state']);opt.load_state_dict(prev['opt'])
        schedule.load_state_dict(prev['scheduler']);torch.set_rng_state(prev['rng'])
        history=prev['history'];elapsed=prev['elapsed']
    for ep in range(len(history),maxep):
        model.train();total=0;peak=0;loss_sum=0
        for j in torch.randperm(len(tr)):
            u,bt=tr[j]
            opt.zero_grad(set_to_none=True)
            pred=model(bt)
            loss=F.smooth_l1_loss(pred,train[u],beta=.1)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True)
            peak=max(peak,norm.item())
            opt.step()
            total+=float((pred.detach()-train[u]).abs().sum())*100
            loss_sum+=loss.item()*len(u)
        schedule.step()
        info=dict(epoch=ep+1,training_MAE=total/len(a),loss=loss_sum/len(a),max_grad=peak)
        if i:info['validation_MAE']=float(np.abs(infer(model,te,len(b))-y[b]).mean())
        history.append(info)
        if (ep+1)%4==0 or ep+1==maxep:
            state=dict(signature=signature,history=history,elapsed=elapsed+time.time()-t,state=model.state_dict(),
                       opt=opt.state_dict(),scheduler=schedule.state_dict(),rng=torch.get_rng_state(),config=CONFIG,
                       key=key,i=i,mode=mode,seed=seed,nc=nc,parameters=sum(p.numel() for p in model.parameters()))
            fresh=tmp.with_suffix('.writing')
            torch.save(state,fresh);fresh.replace(tmp)
    t=time.time()
    state['pred']=infer(model,te,len(b));state['indices']=b
    state['inference']=time.time()-t
    state['rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    torch.save(state,path.with_suffix('.writing'));path.with_suffix('.writing').replace(path);tmp.unlink()
    print(tag,key,i,seed,mode,round(state['elapsed'],2),history[-1],flush=True)
def run(args):
    key,i,tag,modes,seed=args
    if all((folder(tag)/(key+'_'+str(i)+'_'+m+'_'+str(seed)+'.pt')).exists() for m in modes):return
    arr=arrays(key,i)
    for m in modes:fit(key,i,m,seed,arr,tag)
if __name__=='__main__':
    init()
    tag=sys.argv[1]
    if tag=='dev':jobs=[('product_scaffold_1',i,tag,[m],524) for i in range(1,5) for m in ['M4','M3']]
    else:
        modes=['M4','M3'] if tag.startswith('seed') else ['noSpace','noLocal','noBias','noDelta']
        jobs=[(k,0,tag,modes,int(tag[4:]) if tag.startswith('seed') else 524) for k in plans]
    with get_context('fork').Pool(int(os.getenv("WORKERS",6))) as pool:list(pool.imap_unordered(run,jobs))
