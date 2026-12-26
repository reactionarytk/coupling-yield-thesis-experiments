"""Publish only hashes and aggregate replay checks. Do not publish member lists."""
import json,os,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
O=Path(os.environ['STOP_OUT']).resolve()
out={'storage':'Private Windows 524/S1Stop26/backup. Read the local *_private.json for member hashes and restore roots. Parent: S1Lit25/backup/Final_private.zip and archived TD2 checkpoints.','stages':{}}
for name in ['P1','P2','Final']:
 file=O.parent/'backup'/(name+'_private.json')
 if not file.exists():continue
 m=json.loads(file.read_text(encoding='utf-8'))
 assert m['verified'] and hashlib.sha256(Path(m['archive']).read_bytes()).hexdigest()==m['sha256']
 out['stages'][name]=dict(archive=Path(m['archive']).name,sha256=m['sha256'],members_verified=len(m['members']),completed_fits=m['completed'],replayed_weights=len(m['replay']),max_abs_difference=max(x[-1] for x in m['replay']))
if 'Final' in out['stages']:
 assert out['stages']['Final']['completed_fits']==280 and out['stages']['Final']['replayed_weights']==16
(D/'restore.json').write_bytes((json.dumps(out,indent=2)+'\n').encode('utf-8'))
print(out['stages'])
