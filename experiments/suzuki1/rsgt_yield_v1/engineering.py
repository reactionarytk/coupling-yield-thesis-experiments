import experiment as t
from network import *
def check():
    t.init()
    k='product_scaffold_1'
    a,v=t.plans[k][-1][0]
    flags=t.db.info((k,1,a,v))
    sel=[j for j in a if flags[j,2] and t.data[j][10][-1] and len(t.data[j][4])>0][:16]
    mols,rows=read('data.pkl')
    c=condition_matrices(t.rows,a,np.asarray(sel),True)[1].toarray()
    data=[t.data[i] for i in sel]
    f=flags[sel]
    b=pack(data,c,f)
    torch.manual_seed(524)
    model=Net(c.shape[1]);model.eval()
    pred,att=model(b,True)
    assert torch.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all()
    assert torch.equal(pred,model(b)) and (att.masked_select(b['pad'][:,None,None])==0).all()
    assert torch.allclose(att.sum(-1),torch.ones_like(att.sum(-1)))
    assert (att[:,:,:,0:2]>0).all() and b['bias'].amax()>2
    solo=pack(data[:1],c[:1],f[:1])
    assert torch.allclose(pred[:1],model(solo),atol=2e-6)
    rng=np.random.default_rng(524)
    changes=[]
    for j in sel:
        tri,edit,_=rows[j]
        for s in tri:
            x,e,eb,xyz,dt=mols[s]
            if xyz is None:continue
            R=np.array([[0,1,0],[0,0,1],[1,0,0]])
            moved=xyz.astype(float)@R+[1,5,-8]
            u,v1=space(moved,e);u0,v0=space(xyz,e)
            assert np.array_equal(u,u0) and np.allclose(v1,v0,atol=1e-6)
            assert np.allclose(eb[:,7],np.linalg.norm(xyz[e[:,0]]-xyz[e[:,1]],axis=1)/2)
        fresh=instance(rows[j],mols,{s:space(mols[s][3].astype(float)@R+[1,5,-8] if mols[s][3] is not None else None,mols[s][1]) for s in tri})
        changes.append(fresh)
    assert torch.allclose(pred,model(pack(changes,c,f)),atol=2e-6)
    changes=[]
    for l,x,e,w,s,sf,p,m,cen,fp,ed,bias in data:
        ix=np.concatenate([rng.permutation(n)+start for start,n in zip([0,l[0],sum(l[:2])],l)])
        inv=np.argsort(ix);nr=sum(l[:2])
        changes.append((l,x[ix],inv[e],w,inv[s],sf,p[ix],m,inv[cen],fp,ed,bias[ix[nr:]-nr][:,ix[:nr]]))
    diff=(pred-model(pack(changes,c,f))).abs().max().item()
    assert diff<2e-6
    fail=pack(data,c,np.zeros_like(f))
    assert not fail['bias'].any() and not fail['valid'].any() and torch.isfinite(model(fail)).all()
    fail['s']=fail['s'][:,:0];fail['rbf']=fail['rbf'][:0]
    fail['prior'][:,-1]=0;fail['bond'][:,7:11]=0;fail['x'][:,24:]=0
    assert torch.isfinite(model(fail)).all()
    tar=torch.tensor(t.y[sel]/100,dtype=torch.float32)
    start=abs(pred-tar).mean().item()
    loss=F.smooth_l1_loss(pred,tar,beta=.1);loss.backward()
    grad={name:sum(p.grad.abs().sum().item() for p in mod.parameters()) for name,mod in model.named_children()}
    assert all(v>0 and np.isfinite(v) for v in grad.values())
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(140):
        opt.zero_grad();F.mse_loss(model(b),tar).backward();opt.step()
    end=abs(model(b)-tar).mean().item()
    assert end<start*.4
    tests=dict(renumber_max_error=diff,rotation_translation=True,xyz_bond_lengths=True,pad_mask=True,
         batch_independent=True,atom_tokens=True,missing_site_3d=True,deterministic=True,finite=True,
         gradient_L1=grad,overfit16_initial=100*start,overfit16_final=100*end,
         scope='training only with actual typed conditions (raw temperature coding), engineering check only')
    print(tests)
    Path('unit_tests.json').write_text(json.dumps(tests,indent=2))
if __name__=='__main__':check()
