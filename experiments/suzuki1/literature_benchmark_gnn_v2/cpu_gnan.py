"""Optional CPU continuation. Reuse signed scaffold results. Never load CUDA RNG into CPU.
The CPU run is labelled separately. Use one worker per output directory.
"""
import types,sys,os,subprocess
from pathlib import Path
os.environ['DGLBACKEND']='pytorch'
# DGL 2.1 imports GraphBolt during import of its distributed-graph subsystem.
# It has no PyTorch 2.6 extension. We only use standard local DGL and NNConv.
sys.modules['dgl.graphbolt']=types.ModuleType('dgl.graphbolt')
from gn_lowmem import g,NNConv,lowmem
from data import *
import torch
def author():
 root=Path('author_gnan')
 git=lambda *args:subprocess.check_output(['git','-C',str(root),*args]).decode().strip()
 key=git('rev-parse','HEAD');assert key=='070fc4540999265f389ee9c08ae21c5a32057e09'
 names=['model.py','run.py','util.py','data/get_data.py','dataset.py']
 tree={'sha':key,'tree':[dict(path=p,sha=git('rev-parse','HEAD:'+p)) for p in names]}
 if not (root/'tree.json').exists():(root/'tree.json').write_text(json.dumps(tree))
 gnverify()
def setup():
 verify();author()
 path=H/'gn.py'
 src=path.read_text(encoding='utf8').split("if __name__")[0]
 # Change the device and independent output, preserving all optimization and scoring rules.
 before=[".to('cuda')",'.cuda()', "device='cuda'",'torch.cuda.set_rng_state(z[\'cuda\'])','torch.cuda.get_rng_state()', "D/('N0_'", "digest(__file__),ids[a]"]
 after=[".to('cpu')",'.cpu()', "device='cpu'",'None','None',"D/'cpuN0'/('N0_'", "digest(__file__),digest(H/'cpu_gnan.py'),digest(H/'gn_lowmem.py'),ids[a]"]
 for x,z in zip(before,after):
  assert x in src,x
  src=src.replace(x,z)
 assert 'cuda.' not in src
 ns=dict(__file__=str(path),__name__='gn_on_cpu')
 exec(compile(src,str(path),'exec'),ns)
 (D/'cpuN0').mkdir(exist_ok=True)
 ns['graphs']=ns['cache']()
 torch.set_num_threads(1)
 torch.manual_seed(524)
 net=g.reactionMPNN(49,10,4)
 a=plans['product_scaffold_1'][4][0][0][:12]
 x=ns['inputs'](a);y0=torch.linspace(-1,1,len(a))
 orig=NNConv.forward
 def trial(layer):
  NNConv.forward=layer;net.zero_grad(set_to_none=True);torch.manual_seed(524)
  out=net.predict(ns['forward'](net,x,len(a)));loss=ns['lossfn'](out,y0);loss.backward()
  return out.detach(),torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
 u,v=trial(orig);p,q=trial(lowmem)
 diff=float((p-u).abs().max());grad=float((q-v).norm()/v.norm())
 print('CPU parity',diff,grad,flush=True)
 assert diff<1e-4 and grad<1e-3
 return ns
if __name__=='__main__':
 ns=setup()
 first,last=map(int,sys.argv[1:3]);assert 6<=first<=last<=15
 for k in list(plans)[first-1:last]:
  es=[ns['fit'](k,j) for j in range(1,5)]
  ns['fit'](k,0,int(np.median(es)+.5))

