"""First inner bank only. Log any collapse and run a single dropout control independently of outer testing."""
import yield_train as t
from score import ck,put,top,metrics,screen
from data import *
import torch
verify()
assert t.mixed
k='product_scaffold_1';j=1
a,b=plans[k][4][0]
folder=D/'Yprobe';folder.mkdir(exist_ok=True)
proto=read(H/'yield_diagnostic.json')
t.D=folder
t.config={**t.config,'dropout':.1,'diagnostic':digest(H/'yield_diagnostic.json'),'code_sha':digest(__file__)}
assert read(t.B/'config.json')['hidden_dropout_prob']==.1
def probe(name):
 family='Y0' if name=='Y0-D' else name
 f=(folder if name=='Y0-D' else D)/f'{family}_{k}_{j}.pt'
 q=ck(f)
 assert q['done'] and np.array_equal(q['idx'],b) and len(q['hist'])==10
 train,ii,valid,b0,extra,_=t.generate(k,j,family)
 assert np.array_equal(b0,b) and set(ii)==set(a)
 tok=t.SmilesTokenizer(str(t.B/'vocab.txt'),do_lower_case=False)
 assert tok.pad_token_id==0 and all(x[0]==tok.cls_token_id and x[-1]==tok.sep_token_id and 0<x.min() and x.max()<591 for x in valid+train)
 model=t.init()
 weight='bert.embeddings.word_embeddings.weight'
 delta=float(torch.linalg.vector_norm(model.state_dict()[weight].cpu()-q['model'][weight]))
 model.load_state_dict(q['model'],strict=True)
 mu,sd=q['stats']
 assert np.allclose([mu,sd],[y[a].mean(),y[a].std(ddof=1)])
 t.mixed=False
 p=t.infer(model,valid,mu,sd);t.mixed=True
 z=q['pred'];truth=y[b]
 r=dict(model=name,n=len(b),mode='development diagnostic only',dropout=q['augment']['dropout'],unique_token_sequences=len(set(x.tobytes() for x in valid)),embedding_change_l2=delta,pred_sd=z.std(),target_sd=truth.std(),fp32_sd=p.std(),fp32_MAE=abs(p-truth).mean(),precision_abs_diff=np.mean(abs(p-z)),train_mean_baseline=np.mean(abs(truth-mu)),train_median_baseline=np.mean(abs(truth-np.median(y[a]))),**{k:v for k,v in metrics(z,truth).items() if k!='n'},**screen(z,truth,top(z,ids[b],.1)))
 print(name,r['MAE'],r['pred_sd'],r['fp32_sd'],r['unique_token_sequences'],flush=True)
 return r
audit=[probe(n) for n in ['Y0','Y1']]
put('yield_diagnostics',audit)
torch.cuda.empty_cache()
t.fit(k,j,'Y0')
audit.append(probe('Y0-D'));put('yield_diagnostics',audit)
