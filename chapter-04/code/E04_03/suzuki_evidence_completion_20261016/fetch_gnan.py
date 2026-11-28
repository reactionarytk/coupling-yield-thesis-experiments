from pathlib import Path
import requests,json
OUT=Path(__file__).resolve().parent/'literature/gnan';OUT.mkdir(parents=True,exist_ok=True)
api='https://api.github.com/repos/seokhokang/interpretable_yield_prediction/git/trees/main?recursive=1'
r=requests.get(api,timeout=40);r.raise_for_status();tree=r.json();(OUT/'tree.json').write_text(json.dumps(tree,indent=2),encoding='utf-8')
for row in tree['tree']:
    p=row['path']
    if p in ['README.md','model.py','run.py','dataset.py','util.py','data/get_data.py']:
        response=requests.get('https://raw.githubusercontent.com/seokhokang/interpretable_yield_prediction/main/'+p,timeout=35);response.raise_for_status();dest=OUT/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(response.content)
for row in tree['tree']:
    if row['type']=='blob' and (row['path'].startswith('model/') or row['path'].startswith('result/')):print(row['path'],row.get('size'),flush=True)
