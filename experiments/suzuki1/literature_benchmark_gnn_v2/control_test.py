"""Check actual attention vs FFN parameter and batch isolation on fitted pilot checkpoints."""
from small import *
from score import ck,put
verify()
nc,tr,va,_,b=plain(dataset('product_scaffold_1',1));rows_out=[]
for a,bm in [('G1','G-FFN'),('F5','F-FFN')]:
 net=Joint(nc,a);control=Joint(nc,bm)
 count=lambda z:sum(p.numel() for p in z.parameters())
 assert count(net)==count(control)
 file=D/f'small_1_{a}.pt'
 if not file.exists():continue
 snap=ck(file)
 if not snap['done']:continue
 net.load_state_dict(snap['state']);net.eval()
 ii,bt=va[len(va)//2]
 with torch.no_grad():
  v=net(bt);t={k:u.clone() for k,u in bt.items()}
  t['x'][t['gi']//3!=0]=0
  t['cond'][1:]=0;t['fp'][1:]=0
  e=abs(net(t)-v)*100
  assert e[0]<.001 and e[1:].max()>.001
  blank={**bt,'k':bt['k'].masked_fill(bt['pad'],0),'q':bt['q'].masked_fill(~bt['prod'],0)}
  pad=float(abs(v-net(blank)).max())*100
  assert pad<.001
  rows_out.append(dict(arm=a,control=bm,parameters=count(net),control_parameters=count(control),min_keys=int((~bt['pad']).sum(1).min()),min_queries=int(bt['prod'].sum(1).min()),padding_diff_pp=pad,cross_reaction_diff_pp=float(e[0]),other_predictions_change_pp=float(e[1:].mean())))
put('attention_checks',rows_out)
