"""Post hoc tokenizer check, never a basis for tuning. The ten-view test arm is excluded."""
from score import *
from yield_input import SmilesTokenizer,B,generate
from refresh import table
def analyze_coverage():
 verify()
 key='product_scaffold_1'
 a,b=plans[key][-1][0]
 _,_,tokens,idx,_,audit=generate(key,1,'Y0')
 assert np.array_equal(b,idx)
 tok=SmilesTokenizer(str(B/'vocab.txt'),do_lower_case=False)
 lengths=[];prefix=[];valid=[]
 for i,t in zip(b,tokens):
  f=fields[i];left='.'.join(v for v in f[:4] if v)+'>>'
  seq=left+f[4];full=tok._tokenize(seq)
  front=tok._tokenize(left)
  assert full[:len(front)]==front
  assert np.array_equal(t,[tok.cls_token_id]+tok.convert_tokens_to_ids(full[:298])+[tok.sep_token_id])
  lengths.append(len(full));prefix.append(len(front));valid.append(''.join(full)==seq)
 short=np.array(lengths)<=298;empty=np.array(prefix)>=298
 assert (~short).sum()==audit['valid']['over300']==34
 out=[]
 for m,f in [('Y1',D/'Y1_development_predictions_only.pt'),('Y0-CPU',D/'Ycontrol_cpu/Y0_product_scaffold_1_1.pt'),('Y0-D-CPU',D/'Yprobe_cpu/Y0_product_scaffold_1_1.pt')]:
  z=ck(f);assert np.array_equal(z['idx'],b)
  if not z['done']:continue
  assert len(z['hist'])==10
  for arm,mask in [('within_limit',short),('truncated',~short),('intact_tokens',short&np.array(valid))]:
   v=z['pred'][mask]
   out.append(dict(model=m,subset=arm,no_product_tokens=int((mask&empty).sum()),regex_mismatch=int(sum(~np.array(valid)[mask])),prediction_sd=float(v.std()),truth_sd=y[b][mask].std(),**metrics(v,y[b][mask])))
 put('token_coverage_development',out)
 df=pd.DataFrame(out)
 print(df[['model','subset','n','no_product_tokens','prediction_sd','MAE']].to_string(index=False))
 q=df[(df.model=='Y1')&(df.subset=='intact_tokens')].iloc[0]
 return f'首组验证数据中，34 条反应的序列超过 298 个内容词元的上限，其中 {int(empty.sum())} 条截断后没有保留目标产物的词元。仅看长度合规且分词后能还原输入的 {int(q.n)} 条，Y1 的预测标准差仍只有 {q.prediction_sd:.4f}，真实值标准差为 {q.truth_sd:.3f}。因而长序列截断不足以解释预测趋于常数的现象。该分层仅用于事后排查，主结果仍保留全部 740 条。'
if __name__=='__main__':print(analyze_coverage())

