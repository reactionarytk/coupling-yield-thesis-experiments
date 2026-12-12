from data import *
import random,re,sys,time
sys.path.insert(0,str(D/'rxnfp'));sys.path.insert(0,str(D/'y_auth'))
from tokenization import SmilesTokenizer
from augmentation import randomize_rxn
B=D/'rxnfp/models/transformers/bert_pretrained'
def encode(ii,repeat,seed):
 tok=SmilesTokenizer(str(B/'vocab.txt'),do_lower_case=False)
 result=[];trunc=0;unk=0;inexact=0
 random.seed(seed)
 for i in ii:
  r=fields[i];rx='.'.join(t for t in r[:4] if t)+'>>'+r[4]
  for j in range(repeat):
   seq=rx if repeat==1 else randomize_rxn(rx,'rotated')
   tokens=tok._tokenize(seq)
   inexact+=int(''.join(tokens)!=seq)
   ids1=tok.convert_tokens_to_ids(tokens)
   trunc+=int(len(tokens)>298);unk+=int(tok.unk_token_id in ids1[:298])
   result.append(np.array([tok.cls_token_id]+ids1[:298]+[tok.sep_token_id],dtype=np.int16))
 return result,dict(n=len(result),over300=trunc,with_UNK=unk,regex_unmatched=inexact)
def generate(k,j,mode):
 a,_,b,_,bank=plans[k]
 if j:a,b=bank[j-1]
 assert set(a).isdisjoint(b)
 nt=15 if mode=='Y1' else 1
 dest=D/f'tok_{k}_{j}_{mode}.pkl'
 sig=sha([digest(H/'yield_protocol.json'),digest(__file__),ids[a].tolist(),ids[b].tolist(),nt])
 if dest.exists():
  data=pickle.load(open(dest,'rb'));assert data[0]==sig;return data[1:]
 tr,st=encode(a,nt,524);ev,sv=encode(b,1,524)
 extra,ex=encode(b,10,525) if nt>1 else (None,None)
 audit=dict(train=st,valid=sv,TTA=ex)
 data=(sig,tr,np.repeat(a,nt),ev,b,extra,audit)
 with open(dest.with_suffix('.tmp'),'wb') as o:pickle.dump(data,o,protocol=5)
 dest.with_suffix('.tmp').replace(dest)
 print(k,j,mode,audit,flush=True);return data[1:]
if __name__=='__main__':
 verify()
 import torch
 from transformers import BertForSequenceClassification,BertConfig
 z=torch.load(B/'pytorch_model.bin',map_location='cpu',weights_only=True)
 model=BertForSequenceClassification(BertConfig.from_json_file(str(B/'config.json')))
 r=model.bert.load_state_dict({k[5:]:v for k,v in z.items() if k.startswith('bert.')},strict=True)
 print('encoder',r,flush=True)
 for mode in ['Y0','Y1']:generate('product_scaffold_1',1,mode)
