"""Reference capacities from the published matrix design, not a private database."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent.parent
size={f'random{i}':4032 for i in range(6,10)}
size.update({f'pair{i:02d}':5760-384 for i in range(15)})
size.update({f'boryl{i:02d}':5760-n for i,n in enumerate([384,384,384,1536,1536,1536])})
size.update({f'leaving{i:02d}':5760-1152 for i in range(5)})
reference={k:n-round(.2*n) for k,n in size.items()}
p=root/'chapter5_backoff_validation_20261031/public_reference_plan.json'
previous=json.loads(p.read_text(encoding='utf-8'))
assert reference==previous['reference_private_capacity']
config=dict(scope='Fixed public reference capacities, invariant across add/remove neighbours',
            source='Published 5760-row Perera condition-matrix design and official 4032-row train plan; 15 pairs of 384 rows; 6 boryl groups and 5 leaving groups',
            construction='planned_outer_training_capacity - round(.2 * planned_outer_training_capacity)',
            prohibition='Do not replace these capacities with observed private sizes; no confidential data are read to build this file',
            public_planned_outer_capacity=size,reference_private_capacity=reference)
p.write_text(json.dumps(config,indent=2),encoding='utf-8')
print('Public reference capacities independently verified for',len(reference),'folds')
