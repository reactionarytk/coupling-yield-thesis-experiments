"""Aggregate diagnostics for ST1. Never write row results inside the repository."""
from identity import *
import openpyxl
from rdkit.Chem.Draw import rdMolDraw2D
from html import escape
from collections import deque
ST=D.parent/'source_transfer_v1'
core={'no_transferable_CB','isomer','atom_difference','radical_bond','tautomer'}
single={'exact','stereo_recovered','stereo_check'}
labels={'exact':'单次偶联图匹配','stereo_recovered':'反向断键匹配','stereo_check':'连接一致，立体标注待核',
        'relaxed':'需放宽价态解析，仅作线索','valence_and_connectivity_review':'价态及连接复核',
        'double':'双次偶联可解释','no_transferable_CB':'无可转移的 C–B，对照反应类型',
        'isomer':'重原子组成相同，连接位置不符','atom_difference':'重原子组成不符',
        'radical_bond':'相邻碳自由基，疑似漏写双键','tautomer':'互变异构归一后匹配'}
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
def cross(tab):
    # Verify carbon centres in both orientations, including molecules with non-reacting boron.
    jmap={int(i):j for j,i in enumerate(gm.ids)}
    for t in tab:
        t['role']='-'
        if t['in_model']!='1':continue
        j=jmap[int(t['record'])];r=gm.rows[j]
        if r['unambiguous_boron']:continue
        a,b,z=map(lambda x:parse(x)[0],[*r['role_pair'],r['product']])
        options=[]
        for m,n,d in [(a,b,'as_stored'),(b,a,'reversed')]:
            for u,v in itertools.product(handles(m),handles(n)):
                if u[2]=='B' and v[2] in ('Cl','Br','I') and sig(join(m,n,u,v)[0],False)==sig(organic(z),False):
                    options.append(d)
                    if d=='reversed' and [v[0],u[0]]==gm.ce[j,:,0].tolist():t['site_replay']='reproduced_reversed'
        t['role']='/'.join(sorted(set(options))) or 'unknown'
def impact(tab):
    splits=json.loads((ST/'splits.json').read_text())
    locks=json.loads((ST/'locks.json').read_text())['files']
    truth={(r['protocol'],r['model']):r for r in read(ST/'metrics.csv') if r['fold']=='0'}
    matrix=[]
    for name in ['product_scaffold','boryl_unseen','leaving_unseen','recipe','block','random']:
        blocks=[]
        for f in range(1,6):
            key=f'{name}_{f}'
            path=Path(os.environ['ST_OUT'])/('out_'+key+'.npz')
            assert digest(path)==locks[key]
            with np.load(path,allow_pickle=False) as z:
                n=len(z['RF'])
                ix=z['idx'][-n:]
                assert gm.sha(gm.ids[ix])==splits[key]['test']
                blocks.append((ix,z['RF'],z['MAE'][-n:],z['novel'][-n:]))
        ix,rf,pred,novel=[np.concatenate(v) for v in zip(*blocks)]
        assert len(set(ix))==len(ix)
        findings=np.array([tab[i-1]['finding'] for i in gm.ids[ix]])
        grades={'all':np.ones(len(ix),bool),'without_no_CB':findings!='no_transferable_CB','without_review14':~np.isin(findings,list(core)),
                'single_connectivity':np.isin(findings,list(single)),'single_stereo':np.isin(findings,['exact','stereo_recovered'])}
        for model,yhat in [('RF',rf),('MAE',pred)]:
            for band,m in [('all',True),('same_recipe',~novel),('novel_recipe',novel)]:
                for tag,mask in grades.items():
                    ok=mask&m
                    if ok.sum()<2:continue
                    y=gm.y[ix[ok]];err=yhat[ok]-y
                    r2=1-np.sum(err**2)/np.sum((y-y.mean())**2)
                    mae=np.abs(err).mean()
                    if tag==band=='all':
                        base=truth[name,model]
                        assert len(y)==int(base['n']) and abs(mae-float(base['mae']))<1.e-9 and abs(r2-float(base['r2']))<1.e-9
                    matrix.append(dict(protocol=name,model=model,band=band,subset=tag,n=len(y),mae=mae,r2=r2))
    write(D/'sensitivity.csv',matrix)
    for r in matrix:
        if r['protocol'] in ['product_scaffold','recipe','block'] and r['band']=='all' and r['model']=='MAE':
            print(r['protocol'],r['subset'],r['n'],round(r['mae'],5),round(r['r2'],6))
    for r in matrix:
        if r['protocol']=='product_scaffold' and r['model']=='MAE' and r['subset']=='without_review14':print(r)
def fig(m):
    if m is None:return '<div class="empty">无符合规则的单次 C–C 拼接</div>'
    d=rdMolDraw2D.MolDraw2DSVG(420,300)
    d.DrawMolecule(m);d.FinishDrawing()
    s=d.GetDrawingText()
    return s[s.index('<svg'):]
def private(tab):
    raw=read(P/'suzuki1.csv')
    wb=openpyxl.load_workbook(P/'Suzuki_after 2020_4K.xlsx',read_only=True,data_only=True)
    rows=list(wb['Sheet1'].values)[1:];wb.close()
    def ky(v):return tuple(str(x or '').strip() if i!=4 else float(x) for i,x in enumerate(v))
    keys=defaultdict(list)
    for k,x in enumerate(rows,2):keys[ky([*x[9:13],x[4],x[5],x[8]])].append(k)
    out=[];cards=[]
    for t,r in zip(tab,raw):
        k=int(t['record']);g=t['finding']
        v=ky([r[x] for x in ('Reaction','Reactant1','Reactant2','Product1','Yield (numerical)','Reagent','Temperature')])
        candidates=keys[v];assert candidates
        linked='/'.join(str(rows[i-2][0]) for i in candidates)
        refs='/'.join(map(str,candidates))
        multi=sum(any(a.GetAtomicNum()==6 for a in frag.GetAtoms()) for frag in pieces(parse(r['Reaction'].split('>')[-1])[0]))>1
        t['organic_products_2plus']=int(multi)
        if g in core:priority=1
        elif g=='double' or t['role']!='-' or multi or g=='stereo_check':priority=2
        elif t['in_model']=='0':priority=3
        elif t['site_replay']=='unavailable' or 'different' in [t['reactant_agreement'],t['product_agreement']]:priority=4
        else:priority=5
        action={'isomer':'对照反应物及产物位置异构体和产率归属','no_transferable_CB':'先隔离出常规偶联分析，回查原文是否为硼化',
            'atom_difference':'核查缺少组分、多步过程或取代基录入','radical_bond':'核查原文双键及立体化学，不自动补键','tautomer':'核查互变异构与芳香性归一',
            'double':'按多位点反应独立标记，核查计量及产率归属','stereo_check':'核查原文立体信息，不能仅凭连接相同判错'}.get(g,'保留原始记录')
        if t['role']!='-':action+='。核查非转移硼与反应角色'
        if multi:action+='。核对多个含碳片段与目标产率归属'
        if t['in_model']=='0':action+='。未入模，先核字段'
        if t['other_candidate']:action+='。预期产物连接匹配其他记录 '+t['other_candidate']
        out.append({'优先级':priority,'原记录号_从1起':k,'CSV行_含表头':k+1,'原始工作簿行_候选':refs,'Reaxys编号_候选':linked,'入模':t['in_model'],'初步判断':labels[g],
                    '建议':action,'第二章提取':t['technical'],'归档位点回放':t['site_replay'],'多含碳片段':int(multi),'反应式与底物列':t['reactant_agreement'],'反应式与产物列':t['product_agreement'],'人工确认':'','原文依据':''})
        if priority==1:
            m,n,q=[parse(r[x])[0] for x in ('Reactant1','Reactant2','Product1')]
            from review import variants
            gen=list(variants(m,n))
            pred=gen[0] if gen else None
            body=''.join('<div><b>'+name+'</b>'+fig(x)+'</div>' for x,name in zip([m,n,pred,q],['底物一','底物二','规则拼接示例','记录产物']))
            cards.append(f'<article><h2>#{k}　{labels[g]}</h2><p>CSV 行 {k+1}　归档表行 {refs}　Reaxys 编号 {escape(linked)}</p><section>{body}</section><p>{escape(action)}</p></article>')
    write(W/'Suzuki1_review.csv',sorted(out,key=lambda x:(x['优先级'],x['原记录号_从1起'])))
    html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suzuki1 逐条复核</title><style>body{font:16px/1.6 'Microsoft YaHei',sans-serif;max-width:1530px;margin:auto;padding:3%;color:#19364a;background:#f0f5f6}
article{background:white;padding:18px 26px;margin:25px 0;break-inside:avoid;border-left:5px solid #008075}h2{font-size:20px;margin:0}section{display:grid;grid-template-columns:repeat(4,1fr);text-align:center}
svg{width:100%;height:auto}b{color:#007568}.empty{padding:30% 5%;color:#9f4a29}a{color:#007568}@media(max-width:900px){section{grid-template-columns:repeat(2,1fr)}}</style>
<h1>Suzuki1　重点复核 14 条</h1><p>本地受限资料　｜　结构图由 RDKit 从原表生成　｜　<a href="Suzuki1_review.csv">完整核查表</a></p>
<p>按原始记录号排列。规则拼接仅示范一种净成键，不推断机理、产率或数据应当如何修改。检查原文后再判断底物、产物和产率的归属。如提示匹配其他行，请相互对照，不能据此交换标签。</p>"""
    assert len(cards)==14
    (W/'Suzuki1_review.html').write_text(html+'\n'.join(cards)+'</html>',encoding='utf8')
    print('priority',Counter(x['优先级'] for x in out))
def main():
    tab=read(W/'refined.csv')
    cross(tab)
    assert Counter(x['in_model'] for x in tab)=={'1':4627,'0':57}
    private(tab)
    impact(tab)
    groups=[]
    for col in ['finding','technical','site_replay','role','organic_products_2plus','reactant_agreement','product_agreement','mapping','parse_ok']:
        for value in sorted(set(t[col] for t in tab)):
            rows=[t for t in tab if t[col]==value]
            n=sum(x['in_model']=='1' for x in rows)
            groups.append(dict(field=col,value=value,total=len(rows),in_model=n,not_in_model=len(rows)-n))
    write(D/'audit_counts.csv',groups)
    write(W/'checked.csv',tab)
    print('role',Counter(t['role'] for t in tab),'sites',Counter(t['site_replay'] for t in tab))
    print('organic',Counter(t['organic_products_2plus'] for t in tab))
    print('RDKit',rdBase.rdkitVersion)
if __name__=='__main__':main()
