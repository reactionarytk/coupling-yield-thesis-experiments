"""Evaluate published, ordinary Suzuki checkpoint files. No training, augmentation or API usage."""
from audit import *
import pandas as pd,io,re
sys.path.insert(0,str(Path('private/rxnfp').resolve()))
from tokenization import SmilesTokenizer
from transformers import BertConfig,BertForSequenceClassification
from sklearn.metrics import r2_score
root=load(H/'recovery_manifest.json')['source']['bert']
assert git('bert','rev-parse','HEAD')==root
def blob(path):
 if path.endswith('vocab.txt'):
  b=Path('private/rxnfp/models/transformers/bert_pretrained/vocab.txt').read_bytes()
  assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==git('bert','--no-lazy-fetch','rev-parse',root+':'+path)
  return b
 return subprocess.check_output(['git','-C','bert','--no-lazy-fetch','show',root+':'+path])
@torch.inference_mode()
def replay(i):
 base=f'trained_models/suzuki_miyaura/random_split_{i}_split_4032/checkpoint-3780-epoch-15/'
 files={s:blob(base+s) for s in ['config.json','model_args.json','pytorch_model.bin','eval_results.txt','vocab.txt']}
 data=blob(f'data/Suzuki-Miyaura/random_splits/random_split_{i}.tsv')
 df=pd.read_csv(io.BytesIO(data),sep='\t')
 assert len(df)==5760 and df['y'].between(0,1).all() and df.rxn.str.split('>>').str[-1].nunique()==1
 ref=np.load(f'gnan/data/split/dataset_2_{i}.npz')['yld']
 same=bool(np.allclose(ref,df.y.to_numpy()*100,atol=1e-5))
 x=df.rxn.iloc[4032:];t=df.y.iloc[4032:].to_numpy()*100
 mu=df.y.iloc[:4032].mean();sd=df.y.iloc[:4032].std()
 cfg=BertConfig.from_dict(json.loads(files['config.json']));args=json.loads(files['model_args.json'])
 assert args['num_train_epochs']==15 and args['train_batch_size']==16 and args['max_seq_length']==300
 key=D/'author_vocab.txt'
 if not key.exists():key.write_bytes(files['vocab.txt'])
 assert key.read_bytes()==files['vocab.txt']
 tok=SmilesTokenizer(str(key),do_lower_case=False)
 net=BertForSequenceClassification(cfg)
 state=torch.load(io.BytesIO(files['pytorch_model.bin']),map_location='cpu',weights_only=True)
 if 'bert.embeddings.position_ids' in state and 'bert.embeddings.position_ids' not in net.state_dict():
  assert torch.equal(state.pop('bert.embeddings.position_ids'),torch.arange(cfg.max_position_embeddings)[None,:])
 net.load_state_dict(state,strict=True)
 net.cuda().eval()
 assert not any(v.training for v in net.modules()) and cfg.vocab_size==len(tok)
 sequences=[tok.convert_tokens_to_ids(tok._tokenize(s)) for s in x]
 ids=torch.zeros(len(x),300,dtype=torch.long)
 for j,row in enumerate(sequences):
  vals=[tok.cls_token_id]+row[:298]+[tok.sep_token_id]
  ids[j,:len(vals)]=torch.tensor(vals)
 assert tok.pad_token_id==0 and ids.min()>=0 and ids.max()<cfg.vocab_size
 out=[]
 for block in ids.split(32):
  b=block.cuda()
  out.append(net(input_ids=b,attention_mask=b.ne(0).long()).logits[:,0].cpu().numpy())
 z=np.concatenate(out).astype('float64')
 assert z.shape==t.shape and np.isfinite(z).all()
 pred=(z*sd+mu)*100;e=pred-t
 val=float(re.search(r'r2 = ([^\s]+)',files['eval_results.txt'].decode()).group(1))
 dest=D/f'BERTordinary_{i}.npz'
 np.savez_compressed(dest,pred=pred,idx=np.arange(4032,5760),data_sha=sha(data))
 r=dict(model='published_ordinary_ft',split=i,MAE=abs(e).mean(),RMSE=np.sqrt((e*e).mean()),R2=r2_score(t,pred),Bias=e.mean(),pred_sd=pred.std(),target_sd=t.std(),correlation=np.corrcoef(t,pred)[0,1],r2_author=val,delta_R2=r2_score(t,pred)-val,gnan_y_order=same,truncated=sum(len(a)>298 for a in sequences),unk=sum(tok.unk_token_id in a for a in sequences),unique=int(torch.unique(ids,dim=0).size(0)),num_labels=cfg.num_labels,dropout=cfg.hidden_dropout_prob,lr=args['learning_rate'],seed=args['manual_seed'],epoch=15,updates=3780)
 save(f'bert_manifest_{i}.json',dict(source=root,input_sha=sha(data),source_files={s:sha(v) for s,v in files.items()},pred_sha=hashfile(dest),mode='ordinary ft; FP32; raw regression, no clipping; training sample SD'))
 return r
if __name__=='__main__':
 torch.set_num_threads(2)
 rows=[]
 for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 10):
  r=replay(i);print(i,r['MAE'],r['R2'],r['delta_R2'],r['gnan_y_order'],flush=True)
  rows.append(r);pd.DataFrame(rows).to_csv(H/'yieldbert_diagnostics.csv',index=False)
  if abs(r['delta_R2'])>.01:raise ValueError('Inspect replay mismatch before further splits')
 print(pd.DataFrame(rows)[['MAE','RMSE','R2']].mean())


