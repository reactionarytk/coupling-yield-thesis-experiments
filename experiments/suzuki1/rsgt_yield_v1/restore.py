"""Replay restored models on their original queries, no optimization."""
import experiment as t
from experiment import *
import joblib
import hashlib
import backup_private_experiment as backup
def validate(dirs):
    init()
    records=[]; attention=[]
    for k in t.plans:
        for i in range(5 if k=='product_scaffold_1' and 'dev' in dirs else 1):
            candidates=sorted(p for tag in dirs for p in (ROOT/'runs'/tag).glob(f'{k}_{i}_*.pt'))
            if not candidates:continue
            a,b,nc,_,te=arrays(k,i)
            for path in candidates:
                z=torch.load(path,weights_only=False)
                assert z['signature']==sha([CONFIG,k,i,z['mode'],z['seed'],t.ids[a].tolist(),t.ids[b].tolist()])
                assert len(z['history'])==CONFIG['epochs'] and np.array_equal(b,z['indices'])
                model=Net(nc,z['mode'])
                model.load_state_dict(z['state'])
                opt=torch.optim.AdamW(model.parameters(),lr=.001,foreach=True)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16)
                opt.load_state_dict(z['opt']);scheduler.load_state_dict(z['scheduler'])
                torch.set_rng_state(z['rng'])
                assert scheduler.last_epoch==CONFIG['epochs']
                p=infer(model,te,len(b))
                if z['mode']=='M4' and not i and z['seed']==524:
                    with torch.no_grad():
                        for _,batch in te:
                            _,att=model(batch,True)
                            relation=batch['bias']
                            sel=relation>3
                            ix=sel.any(-1)
                            values=att.mean(1)
                            attention.append([k,int(ix.sum()),float(values[sel].sum()),float(values[ix].sum())])
                diff=abs(p-z['pred']).max()
                assert diff<.0001
                records.append(dict(key=k,bank=i,model=z['mode'],seed=z['seed'],n=len(b),max_diff=diff))
        if 'extra' in dirs:
            b,objs,x=joblib.load(ROOT/'extra'/(k+'.joblib'))
            assert np.array_equal(b,t.plans[k][2])
            for name,(obj,p,fit,pred) in objs.items():
                diff=abs(p-obj.predict(x).clip(0,100)).max()
                assert diff<.0001
                records.append(dict(key=k,bank=0,model=name,seed=obj.random_state,n=len(b),max_diff=diff,
                   fit_time=fit,predict_time=pred))
    if attention:
        q=pd.DataFrame(attention,columns=['key','queries','mass','total']).groupby('key').sum()
        q['share']=q.mass/q.total
        q.to_csv('attention_audit.csv')
    df=pd.DataFrame(records)
    print(df.groupby('model').max_diff.agg(['size','max']))
    df.to_csv('restored_'+dirs[-1]+'.csv',index=False)
def bundle():
    base=ROOT.parents[2]
    archive=base/'rsgt_read'
    info=[]
    for f in sorted(archive.glob('RSGT_*.tar.gz')):
        m=backup.verify(f)
        for p,v in m['files'].items():
            assert backup.file_digest(ROOT.parents[1]/p)==v['sha256']
        info.append(dict(archive=f.name,bytes=f.stat().st_size,sha256=backup.file_digest(f),members=len(m['files']),verified=True))
    assert len(info)==8
    doc=dict(source='../scay_v1/recovery_manifest.json',source_sha256=backup.file_digest(HERE.parent/'scay_v1/recovery_manifest.json'),
        protocol_sha256=backup.file_digest(Path('protocol.json')),config_sha256=backup.file_digest(Path('model_config.yaml')),
        relative_root='private/rsgt',archives=info,tests='restored_*.csv; geometry and tensors verified by SHA-256 for all members')
    Path('recovery_manifest.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='index':bundle()
    else:validate(sys.argv[1:])
