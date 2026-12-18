"""Smoke-test one real outer refit without changing published choices or the original bank."""
import os,sys,zipfile,json,hashlib
from pathlib import Path
from io import BytesIO
import numpy as np
def check():
    d=Path(__file__).resolve().parent
    h=Path(os.environ['BY_OUT']).resolve()
    assert not h.exists() and d.parents[2] not in h.parents and d.parents[2]!=h
    src=Path(sys.argv[1])
    assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((d/'receipt_P6.json').read_text())['sha256']
    h.mkdir(parents=True)
    with zipfile.ZipFile(src) as z:
        (h/'electronic.npz').write_bytes(z.read('electronic.npz'))
        old=np.load(BytesIO(z.read('base_product_scaffold_1-0.npz')),allow_pickle=False)
    import fit
    with fit.threadpool_limits(limits=1):
        fit.one('product_scaffold_1',0)
    new=fit.get('base_product_scaffold_1-0')
    diff={}
    for name in ['a','b','ok']:assert np.array_equal(new[name],old[name])
    for name in ['pred','experts','states','expense','b0']:
        v=float(np.max(abs(new[name]-old[name])))
        assert v<1e-6
        diff[name]=v
    output=dict(fold='product_scaffold_1',n=len(new['b']),fit_n=len(new['a']),max_abs_diff=diff)
    print(json.dumps(output))
    if '--record' in sys.argv:fit.export(d/'refit_test.json',output)
if __name__=='__main__':check()
