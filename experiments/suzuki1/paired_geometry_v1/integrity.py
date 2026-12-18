"""Verify byte-level continuity and synthetic post-ingestion permutations. Not a mapping oracle."""
from geometry import *
import copy
def fingerprint(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def audit_snap():
    source={};result=Counter()
    for s in sorted(set(t for pair in p for t in pair)):
        state,r,m,key=data(s)
        source[key]=fingerprint(r)
        after=json.loads((qm/(key+'.json')).read_text())
        assert fingerprint(after)==source[key]
        if state<0:continue
        # Deterministic post-snapshot corruption; each record starts fresh.
        inds=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==6]
        for field in ('q','xyz'):
            arr=after[field]
            a=inds[0];b=next((i for i in inds[1:] if arr[i]!=arr[a]),None)
            if b is None:continue
            arr[a],arr[b]=arr[b],arr[a]
            result[field+'_attempts']+=1
            result[field+'_caught']+=int(fingerprint(after)!=source[key])
            arr[b],arr[a]=arr[a],arr[b]
            assert fingerprint(after)==source[key]
    target=out/'reference_checksums.json'
    if target.exists():assert json.loads(target.read_text())==source
    else:export(target,source)
    export(HERE/'integrity.json',dict(n=len(source),manifest_sha256=digest(target),checks=result,purpose='Post-snapshot byte integrity only; cannot discover wrong initial chemistry.'))
    print(result)
if __name__=='__main__':audit_snap()
