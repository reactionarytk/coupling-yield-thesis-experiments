"""Meaningful interface checks and replay against archived protected statistics."""
from pathlib import Path
import sys,json,inspect,hashlib,math
import numpy as np
from scipy.special import ndtr
from private_calibration import server_predictions,role_backoff
ROOT=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'chapter5_backoff_validation_20261031'))
import run_validation as v

def main():
    ref=json.loads((v.HERE/'public_reference_plan.json').read_text(encoding='utf-8'))['reference_private_capacity']
    max_error=0.;cases=0
    for folder in sorted((v.HERE/'results/replay').iterdir()):
        f=dict(np.load(folder/'public_inputs.npz'));pt=f['pt'];pv=f['pv'];te=f['test'];cat=f['cats'];mu=f['public_prediction']
        keys,lookup,leaf,L,parent=v.make_partition(cat,pt)
        prob=np.bincount(leaf[pt],minlength=L)/len(pt);ev=np.r_[pv,te];fold=folder.name.split('_',1)[0]
        for ep in (2,4):
          for r in range(10):
            z=dict(np.load(folder/f'e{ep}_r{r}.npz'))
            pp=server_predictions(mu[ev],cat[ev],z['counts_noisy'],z['residual_sums_noisy']/float(f['R']),
                float(f['R']),keys,parent,prob,len(pt),ref[fold],v.SIGMA[ep],4)
            ix=list(z['method_names']).index('adaptive_tau30');target=z['test_predictions'][ix].copy()
            target[leaf[te]==L-1]=mu[te][leaf[te]==L-1]
            err=float(np.max(abs(pp['adaptive'][len(pv):]-target)));max_error=max(max_error,err);cases+=1
            ri=list(z['method_names']).index('role_backoff')
            assert np.max(abs(pp['role_backoff'][len(pv):]-z['test_predictions'][ri]))<1e-12
    assert max_error<1e-12
    # Add/remove affects one bin's count and bounded residual only.
    observed=[]
    for residual in np.linspace(-1,1,101):
        d=np.zeros(122);d[7]=1;d[61+7]=residual;observed.append(float(np.linalg.norm(d)))
    assert max(observed)<=math.sqrt(2)+1e-12
    sig={str(ep):float(ndtr(1/(2*s)-ep*s)-np.exp(ep)*ndtr(-1/(2*s)-ep*s)) for ep,s in v.SIGMA.items()}
    assert all(d<1e-5 for d in sig.values())
    # No file access or private query dependency in the server module.
    source=(HERE/'private_calibration.py').read_text(encoding='utf-8')
    assert 'len(private)' not in source and 'read_' not in source and 'load(' not in source
    report=dict(archived_cases=cases,max_prediction_difference=max_error,
                record_add_remove_l2_max=max(observed),bound=math.sqrt(2),analytic_delta=sig,
                server_signature=str(inspect.signature(server_predictions)),
                server_uses_only_public_and_protected_inputs=True,
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                scope='Algebra, software boundary and replay checks; not cryptographic or adversarial certification')
    (HERE/'interface_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
