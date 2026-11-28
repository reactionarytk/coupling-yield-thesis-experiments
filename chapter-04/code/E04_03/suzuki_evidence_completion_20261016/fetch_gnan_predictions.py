from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,hashlib,json
OUT=Path(__file__).resolve().parent/'literature/gnan'
paths=[f'result/output_2_{i}_4032.csv' for i in range(10)]+[f'data/split/dataset_2_{i}.npz' for i in range(10)]
def fetch(path):
    dest=OUT/path;dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        r=requests.get('https://raw.githubusercontent.com/seokhokang/interpretable_yield_prediction/main/'+path,timeout=50);r.raise_for_status();dest.write_bytes(r.content)
    return dict(path=path,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
with ThreadPoolExecutor(4) as pool:rows=list(pool.map(fetch,paths))
(OUT/'prediction_source_manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print('downloaded',len(rows),'files',sum(r['bytes'] for r in rows),flush=True)
