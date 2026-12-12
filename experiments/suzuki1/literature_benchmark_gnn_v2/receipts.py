"""Only publish hashes and counts; no per-reaction outputs or private URLs."""
from pathlib import Path
import json
root=Path('backup')
path=Path(__file__).parent/'recovery_manifest.json'
m=json.loads(path.read_text(encoding='utf8'))
m['LB2_private']=[{k:r[k] for k in ('archive','sha256','size','restored','predecessors')}|{'member_count':len(r['members'])} for r in (json.loads(p.read_text()) for p in sorted(root.glob('LB2_*_private.json'),key=lambda f:f.stat().st_mtime))]
m['verified_readbacks']={p.name.split('.')[0]:json.loads(p.read_text()) for p in sorted(root.glob('restore*/*.verified.json'))}
m['restore_instructions']='Use trusted local backup/ sidecars with the same stem. Verify SHA-256 and extract the member versions in predecessor order into a new private workspace. Never replace live runs. Restart from completed epochs using README. The archive list includes only earlier snapshots available at commit time.'
path.write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
