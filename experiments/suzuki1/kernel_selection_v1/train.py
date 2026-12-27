"""Only development labels are used here. Freeze choices for all folds before test inference."""
from kernels import *
from reference import refsig
import time
sig=sha(ksig,refsig,digest(Path(__file__)))
def gain(a,b):
    x=np.subtract(a,b)
    return float(x.mean()),int((x>0).sum())
def passed(d):return d[0]>=.05 and d[1]>=3
def one(key):
    start=time.time()
    dest=O/('fit_'+key+'.json')
    ref=O/('ref_'+key+'.json')
    if dest.exists():
        p=read(dest)
        assert p['signature']==sig and p['ref']==digest(ref)
        return
    a,c,b,g,cv=checks(key)
    banks=[Bank(u,v) for u,v in cv]
    trace=[]
    memo={}
    def loss(path,mask=False):
        def ident(bank,cols):
            if cols[0]>=46:return cols
            if cols not in bank.misses:bank.build(cols,True)
            return bank.misses[cols]
        if mask:
            cols,op,e=path[-1]
            key2=(path[:-1],op,e,tuple(ident(bank,cols) for bank in banks))
        else:key2=path
        if key2 not in memo:
            out=t.stack([(bank.solve(bank.mixed(path,masklast=mask))-bank.y).abs().mean() for bank in banks])
            v=out.cpu().numpy()
            if not np.isfinite(v).all():raise ValueError((key,path,mask))
            memo[key2]=v.tolist()
        return memo[key2]
    def best(path,cols,op='direct'):
        if not cols:return path
        opts=[path+((tuple(cols),op,e),) for e in P['eta']]
        return min(opts,key=lambda x:np.mean(loss(x)))
    def search(arm):
        path=()
        config={name:(j,) for j,name in enumerate(NAMES)} if arm=='E4' else groups
        menu=[(name,op) for name,cols in config.items() for op in (['direct','H','B' if side(cols[0])==0 else 'A'] if arm=='E6' else ['direct'])]
        for step in range(3):
            results=[]
            for name,op in menu:
                cols=config[name]
                if any(x[0]==cols for x in path):continue
                for eta in P['eta']:
                    trial=path+((cols,op,eta),)
                    new=loss(trial)
                    improve=gain(loss(path),new)
                    mask=loss(trial,True)
                    net=gain(mask,new)
                    why='increment' if not passed(improve) else ('mask' if not passed(net) else 'eligible')
                    row=dict(arm=arm,step=step,name=name,op=op,eta=eta,mae=new,delta=improve,mask_mae=mask,net=net,why=why,accepted=False)
                    trace.append(row)
                    if why=='eligible':results.append((improve[0],improve[1],name,op,trial,row))
            if not results:break
            results.sort(key=lambda x:x[:3],reverse=True)
            if step==0:
                keep={}
                for _,_,name,op,_,_ in results:keep.setdefault(name,op)
                menu=list(keep.items())[:8]
            path=results[0][-2]
            results[0][-1]['accepted']=True
        for step in range(2):
            opts=[]
            for j in range(len(path)):
                trial=path[:j]+path[j+1:]
                val=loss(trial)
                inc=gain(loss(path),val)
                ok=inc[0]>=-.05 and (np.subtract(val,loss(path))<=.05).sum()>=3
                row=dict(arm=arm,step=step,drop=path[j],delta=inc,mae=val,eligible=bool(ok),accepted=False)
                trace.append(row)
                if ok:opts.append((inc[0],trial,row))
            if not opts:break
            _,path,row=max(opts,key=lambda x:x[0]);row['accepted']=True
        return path
    paths={'E0':(),'E1':best((),range(46))}
    for arm in ('E4','E5','E6'):paths[arm]=search(arm)
    print(key,'screened',len(memo),'x4',round(time.time()-start,1),flush=True)
    while not ref.exists():
        if time.time()-start>1400:raise TimeoutError(key)
        time.sleep(3)
    r=read(ref)
    assert r['signature']==refsig
    paths['E2']=best((),r['rf_order'][:5])
    paths['E2m']=best((),r['rf_order'][:len(paths['E4'])])
    paths['E3']=best((),r['E3']['cols'])
    paths['E3s']=best((),r['E3s']['cols'],'flat')
    paths['E4flat']=best((),[z[0][0] for z in paths['E4']],'flat')
    p=()
    for name in r['E3s']['labels']:p=best(p,[NAMES.index(name)])
    paths['E3path']=p
    out=dict(signature=sig,ref=digest(ref),dev=gm.sha(ids[a]),paths=paths,
             dev_loss={n:loss(v) for n,v in paths.items()},trace=trace,fits=len(memo)*4)
    save(dest,out)
    print(key,'complete',round(time.time()-start,1),flush=True)
def lock():
    snaps={}
    for key in keys:
        f=O/('fit_'+key+'.json')
        data=read(f)
        assert data['signature']==sig and data['ref']==digest(O/('ref_'+key+'.json'))
        snaps[key]=digest(f)
    path=D/'lock.json'
    data=dict(signature=sig,splits=digest(td.src/'splits.json'),files=snaps)
    if path.exists():assert data==read(path)
    else:save(path,data)
if __name__=='__main__':
    print(m.device,t.__version__,flush=True)
    for key in (sys.argv[1:] or keys):one(key)
    if len(sys.argv)==1:lock()
