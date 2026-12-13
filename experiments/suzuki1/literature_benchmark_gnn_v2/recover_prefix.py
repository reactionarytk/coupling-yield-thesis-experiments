"""Read complete, CRC-checked entries from a trusted personal torch training backup.
Never pad/truncate tensors, invent missing optimizer values or overwrite a complete checkpoint.
"""
from pathlib import Path
import hashlib,struct,io,zlib,zipfile,json,sys,pickle
import torch,numpy as np
from data import verify,plans,H,D,ids,sha,read,y
def fragments():
 streams=[]
 for j in (0,1):
  with zipfile.ZipFile('backup/restore/LB2_Y1train_part%d.zip'%j) as z:
   r=json.loads(z.read('index.json'));d=z.read('chunk')
   assert r['part']==j and r['parts']==3 and r['sha256']=='c10445a76a305140eaacfeb0d06468fcb3aeb0be58fee2457892173d88f4bca0'
   assert sha(d)==r['part_hash']
   streams.append(d)
 buf=b''.join(streams)
 n,m=struct.unpack_from('<HH',buf,26)
 assert buf[30:30+n]==b'private/Y1_product_scaffold_1_1.pt'
 buf=zlib.decompressobj(-15).decompress(buf[30+n+m:])
 pos=0;entries={}
 while buf[pos:pos+4]==b'PK\x03\x04':
  assert struct.unpack_from('<H',buf,pos+8)[0]==0
  n,m=struct.unpack_from('<HH',buf,pos+26)
  name=buf[pos+30:pos+30+n].decode().split('/',1)[1]
  start=pos+30+n+m
  end=buf.find(b'PK\x07\x08',start)
  if end<0:break
  crc,cs,us=struct.unpack_from('<III',buf,end+4)
  assert cs==us==end-start and zlib.crc32(buf[start:end])==crc and name not in entries
  entries[name]=buf[start:end];pos=end+16
 return entries
class Metadata(pickle.Unpickler):
 def persistent_load(self,pid):
  typ,storage_no,loc,n=pid[1:]
  return (typ.dtype if hasattr(typ,'dtype') else torch.uint8,'data/'+storage_no,n)
 def find_class(self,module,name):
  if module=='torch._utils' and name=='_rebuild_tensor_v2':
   return lambda storage,off,shape,stride,*_: (storage,off,shape,stride)
  return super().find_class(module,name)
def main():
 verify();entries=fragments()
 meta=Metadata(io.BytesIO(entries['data.pkl'])).load()
 _,val=plans['product_scaffold_1'][4][0]
 assert meta['done'] and len(meta['hist'])==10 and np.array_equal(meta['idx'],val)
 assert meta['augment']==read(H/'yield_protocol.json')
 params={}
 for key,((dtype,name,n),off,shape,stride) in meta['model'].items():
  if name not in entries:continue
  assert len(entries[name])==n*torch.empty((),dtype=dtype).element_size()
  params[key]=torch.frombuffer(bytearray(entries[name]),dtype=dtype).as_strided(shape,stride,off).clone()
 missing=len(meta['model'])-len(params)
 assert missing==23 and len(params)==178
 assert set(params).issubset(meta['model'])
 assert np.allclose(meta['hist'][-1]['val'],np.mean(abs(y[val]-meta['pred'])),rtol=1e-8)
 for name in ('pred','Y2'):
  assert meta[name].shape==(len(val),) and np.isfinite(meta[name]).all()
 fields=('signature','hist','stats','idx','pred','Y2','done','augment','coverage','n_params')
 out=D/'Y1_development_predictions_only.pt'
 assert not out.exists()
 torch.save(dict(**{k:meta[k] for k in fields},predictions_only=True),out)
 state=torch.load(out,map_location='cpu',weights_only=False)
 assert all(np.array_equal(meta[k],state[k]) for k in ('pred','Y2','idx'))
 for arm,field in [('Y1','pred'),('Y2','Y2')]:
  import pandas as pd
  tab=pd.read_csv(H/'literature_baseline_metrics.csv');ref=tab[(tab.model==arm)&(tab.bank==1)].iloc[0]
  from score import metrics,screen,top
  pred=state[field];check={**metrics(pred,y[val]),**screen(pred,y[val],top(pred,ids[val],.1))}
  assert all(abs(float(ref[k])-v)<1e-6 for k,v in check.items())
  print(arm,check['MAE'],check['hits'])
 print('complete_entries' ,len(entries),'model_tensors',len(params),'params',meta['n_params'],'predictions',len(val),'mae',meta['hist'][-1]['val'])
if __name__=='__main__':main()
