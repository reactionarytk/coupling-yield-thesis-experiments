"""Additional prespecified reading of JACS Table 3 text. Keep code run outputs separate."""
import ast,sys
import beker as g
def paper():
    tree=ast.parse(g.raw)
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='makeModel']
    activations=[n for n in ast.walk(tree) if isinstance(n,ast.Constant) and n.value=='sigmoid']
    assert len(activations)==1
    activations[0].value='linear'
    exec(compile(tree,'pinned_with_paper_linear','exec'),g.__dict__)
if __name__=='__main__':
    paper()
    orig=g.design;g.design=lambda n:orig(n[5:])
    for name in ['coarseLig','fineLig','coarse','fine'][int(sys.argv[1])::int(sys.argv[2])]:g.run('paper'+name)
