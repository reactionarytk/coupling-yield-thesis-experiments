"""Read only the P6 ZIP, authorized inputs and published metadata. No BY working NPZ needed."""
from common_data import *
from io import BytesIO
def read_json(name):
    return json.loads((D/(name+'.json')).read_text(encoding='utf-8-sig'))
def verify(path):
    receipt=read_json('receipt_P6')
    assert digest(path)==receipt['sha256']
    assert digest(D/'protocol.json')==read_json('audit')['protocol']
    assert digest(root/'suzuki1/input/suzuki1.csv')==read_json('audit')['source']
    split=read_json('split_hashes');choice=read_json('choices');lock=read_json('locked')
    assert digest(D/'choices.json')==lock['choices'] and digest(D/'decisions.csv')==lock['decisions']
    table=pd.read_csv(D/'metrics.csv')
    rank=pd.read_csv(D/'screening.csv')
    reports={}
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        members=json.loads(z.read('sha256.json'))
        assert len(members)==receipt['members']==241
        assert len(z.namelist())==len(members)+1
        for f,s in members.items():assert hashlib.sha256(z.read(f)).hexdigest()==s
        assert members['electronic.npz']==read_json('audit')['private_Q']
        def read(key):
            with np.load(BytesIO(z.read(key+'.npz')),allow_pickle=False) as f:return dict(f)
        assert len(split)==195
        for key,(t,b) in split.items():
            data=read('base_'+key)
            assert sha(ids[data['a']])==t and sha(ids[data['b']])==b
            k=key.rsplit('-',1)[0];a,c,u,g,_=plans[k]
            assert set(data['a'])<=set(a) and not set(g[data['a']])&set(g[data['b']])
            assert set(data['b'])<=(set(u) if key.endswith('-0') else set(a))
        for proto in cfg['protocols']:
            error=[];test=[];stats={m:[0,0] for m in ['high','low']}
            for i in range(1,6):
                k=proto+'_'+str(i); b=plans[k][2]
                assert members['locked_'+k+'.npz']==lock['test'][k]
                locked=read('locked_'+k);bank=read('base_'+k+'-0')
                for r in [locked,read('mech_'+k),read('control_'+k)]:
                    assert np.array_equal(b,r['idx'])
                v=bank['pred']
                point=v[:,:,:3].reshape(len(b),-1)[:,choice[k]['point']].mean(1)
                assert np.allclose(point,locked['ens'],rtol=0,atol=1e-10)
                test.extend(b);error.extend(abs(y[b]-point))
                for side,col,t in [('high',5,y[b]>=80),('low',3,y[b]<=30)]:
                    score=v[:,choice[k][side],col].mean(1)
                    tie=ids[b].astype('uint64')*np.uint64(11400714819323198485)
                    keep=np.lexsort((tie,score))[::-1][:round(.1*len(b))]
                    assert np.allclose(score,locked[side])
                    assert np.array_equal(np.sort(keep),np.flatnonzero(locked[side+'_guess']))
                    stats[side][0]+=int(t[keep].sum());stats[side][1]+=len(keep)
            assert len(test)==len(set(test))
            mae=float(np.mean(error))
            row=table[(table.protocol==proto)&(table.fold==0)&(table.model=='ens')].iloc[0]
            assert row.n==len(test) and abs(row.mae-mae)<1e-10
            for side,(hits,count) in stats.items():
                row=rank[(rank.protocol==proto)&(rank.fold==0)&(rank.model==side+'AP')].iloc[0]
                assert (row.hits,row.K)==(hits,count)
            reports[proto]=dict(n=len(test),mae=mae,hits_and_budget=stats)
    return dict(private_sha256=receipt['sha256'],verified_members=len(members),split_checks=len(split),
                prediction_replays=len(lock['test']),source='P6 archive in memory and authorized RSAY/PG sources',checks=reports)
if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else H.parent/'backup'/'private_P6.zip'
    result=verify(path)
    if '--record' in sys.argv:export(D/'restore_test.json',result)
    else:assert result==read_json('restore_test')
    print(json.dumps(result,indent=2))
