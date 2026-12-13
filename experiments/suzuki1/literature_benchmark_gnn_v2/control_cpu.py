"""FP32 matched, unaugmented, high-dropout comparator for dropout_cpu.py. Development only."""
import os
os.environ['YDEVICE']='cpu'
import yield_train as t
from data import *
import torch
verify()
assert torch.__version__.startswith('2.6.0')
folder=D/'Ycontrol_cpu';folder.mkdir(exist_ok=True)
t.D=folder
t.config={**t.config,'diagnostic':digest(H/'yield_diagnostic.json'),'code_sha':digest(__file__),'device':'cpu-fp32'}
assert t.config['dropout']==.7987
t.fit('product_scaffold_1',1,'Y0')

