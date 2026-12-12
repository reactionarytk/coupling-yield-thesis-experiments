"""Cross-platform verification. Does not replace fitted gates."""
from gate import *

def compare(key):
    z=get(f'p4/{key}.pkl')
    fit=train(key)
    assert fit['decision']['arm']==z['decision']['arm']
    err=max(float(abs(z['alpha'][k]-v).max()) for k,v in fit['alpha'].items())
    return dict(key=key,alpha_max_abs=err,arm_unchanged=True)

if __name__=='__main__':
    plans=db.setup()
    for task in archived(plans):
        k,i,_,_=task
        new=data(task)
        old=load_bank(k,i)
        assert list(new)==list(old)
        assert np.allclose(new,old,atol=1e-6,rtol=1e-6),(k,i)
    print('all P3 tables match',flush=True)
    df=pd.DataFrame(parallel(compare,list(plans)))
    df.sort_values('key').to_csv('gate_replay.csv',index=False)
    print(df.alpha_max_abs.max(),flush=True)
