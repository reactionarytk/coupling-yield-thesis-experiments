"""CPU fallback for the previously frozen Y0-D diagnostic. No search, original Y roles untouched."""
import os
os.environ['YDEVICE']='cpu'
import yield_train as t
from data import *
import torch
verify()
assert torch.__version__.startswith('2.6.0')
folder=D/'Yprobe_cpu';folder.mkdir(exist_ok=True)
t.D=folder
t.config={**t.config,'dropout':.1,'diagnostic':digest(H/'yield_diagnostic.json'),'code_sha':digest(__file__),'device':'cpu-fp32'}
assert read(t.B/'config.json')['hidden_dropout_prob']==.1
t.fit('product_scaffold_1',1,'Y0')

