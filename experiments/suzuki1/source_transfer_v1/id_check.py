"""Local intersection against publicly released pre-filter IDs. Publish cardinalities only."""
from audit import *
import openpyxl
from urllib.parse import urlparse
src=Path(os.environ['BEKER_LIST'])
assert digest(src)=='e697299a378a4be9aeeb36141b526a3679d3754744b9e0b3b806d11717d6f64c'
pub=[int(s.strip()) for s in src.read_text().splitlines() if s.strip()]
public=set(pub)
path=root/'suzuki1/input'
raw=list(csv.DictReader((path/'suzuki1.csv').open(encoding='utf-8-sig',newline='')))
w=openpyxl.load_workbook(path/'Suzuki_after 2020_4K.xlsx',read_only=True,data_only=True)
it=iter(w['Sheet1'].values);head=next(it);tab=[dict(zip(head,row)) for row in it]; w.close()
key=lambda r:tuple(float(r[c]) if c=='Yield (numerical)' else str(r[c] or '').strip() for c in load('provenance')['columns'])
aa=defaultdict(list)
for r in tab:
    assert urlparse(r['Reaction: Links to Reaxys']).hostname=='www.reaxys.com'
    aa[key(r)].append(int(r['Reaction ID']))
raw_count=Counter(map(key,raw))
assert all(len(aa[k])==v for k,v in raw_count.items())
rc={n for k in raw_count for n in aa[k]}
eligible={int(r['reaction_id']) for r in rows}
assert len(rc)==4684 and len(eligible)==4627 and eligible<=rc
leftover={int(r['Reaction ID']) for r in tab}-rc
counts=dict(public_lines=len(pub),public_unique=len(public),export_intersection=len((rc|leftover)&public),
   raw_intersection=len(rc&public),prediction_intersection=len(eligible&public),unique_csv_key_count=len(raw_count),
   matched_key_multiplicities={int(k):int(v) for k,v in Counter(raw_count.values()).items()},
   public_source='https://github.com/rmrmg/SuzukiConditions/blob/master/dataPreparation/SuzukiCouplingReactionRXID.txt',
   public_blob_sha1='47a10c3914ceb976e4e4a3f9d3174e7db5d4c52f',public_sha256=digest(src),
   caveat='Original extracted list before author filtering, ID-level match only. No article-level join.')
log('id_intersection',counts)
print(counts)
