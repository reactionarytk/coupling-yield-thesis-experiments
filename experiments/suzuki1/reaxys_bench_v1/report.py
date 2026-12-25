"""Build camera-ready briefing plus GitHub report from public aggregate tables only."""
from pathlib import Path
import math,sys,csv
D=Path(__file__).parent
def read(fn):
    with (D/f'{fn}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
metric={(r['sample'],r['protocol'],r['model']):r for r in read('metrics')}
pairs={(r['sample'],r['protocol'],r['reference'],r['target']):r for r in read('paired')}
formal=['recipe','product_scaffold','boryl_unseen','leaving_unseen','block','random']
names=['条件组合','产物骨架','含硼侧','离去侧','相邻块','随机']
net=['fine','fineLig','coarse','coarseLig']
nl=['细类','细类＋配体','粗类','粗类＋配体']
def v(m,p='recipe',k='mae',s='full',fmt='.3f'):
    r=metric.get((s,p,m))
    if not r:
        if draft:return '00.000'
        raise KeyError((s,p,m))
    return format(float(r[k]),fmt)
def delta(a,b,p='recipe',s='full',fmt='.3f'):
    z=pairs.get((s,p,a,b))
    if not z:
        if draft:return ['+0.001','[−0.100, 0.200]','0/5']
        raise KeyError((a,b,p))
    f=lambda k:format(float(z[k]),fmt)
    return [format(float(z['gain']),'+'+fmt),f"[{f('lo')}, {f('hi')}]",z['won']+'/5']
def mat(ms,ls=None,s='full'):
    return [[l]+[v(m,p,s=s) for p in formal] for m,l in zip(ms,ls or ms)]
def sel(m,p,k='hits'):return v(m,p,k,fmt='.0f')
def gain(a,b,p='recipe'):
    z=delta(a,b,p)
    return z[0]+' '+z[1]
def fmt9(m):return v(m,s='common')
def dots(data):return '\n'.join('| '+' | '.join(x)+' |' for x in data)
def tabl(head,data):return dots([head,['---']*len(head)]+data)
def win(a,b,p='recipe',s='full'):
    z=delta(a,b,p,s)
    return [a+' → '+b]+z
def stock():
    return mat(['fine','fineLig','coarse','coarseLig']+['paper'+m for m in net]+['DRFP','RXNFP','RF','Kadd','Klinear','K','single','equal','ST'],
               ['代码版 · '+l for l in nl]+['正文版 · '+l for l in nl]+['DRFP + XGB','RXNFP + XGB','随机森林 RF','加法核 Kadd','条件简化 Klinear','联合核 K','内层最佳单项','33 项等权','12 步贪心 ST'])
def common():return mat(['Rea','Rea43','Q9mean','Q9','Kadd','K'],['Reaxtica 九列','原始 43 列 RF','九列核岭均值','九列核岭双读出','完整信息加法核','完整信息联合核'],'common')
def b80():
    data=read('b80_diagnostic') if (D/'b80_diagnostic.csv').exists() else []
    def score(m):
        g=[float(r['mae']) for r in data if r['input']==m and r['mode']=='repeated_fit_shared']
        return f'{sum(g)/len(g):.3f}' if g else '00.000'
    return [[l,ori,score(m),v(m,'B80'),v('paper'+m,'B80'),v(m,'random')] for m,l,ori in zip(net,nl,['16.2','16.0','16.3','15.6'])]
def r90():
    return [[l,r,'1,950' if s=='common' else '4,613',v(m,'R90','r2',s),v(m,'R90','mae',s),v(m,'R90','rmse',s)] for m,l,r,s in [('Rea','九列 RF','0.234','common'),('DRFP','DRFP · 子集','0.193','common'),('RXNFP','RXNFP · 子集','0.093','common'),('K','联合核 · 子集','—','common'),('DRFP','DRFP + XGB','0.193','full'),('RXNFP','RXNFP + XGB','0.093','full'),('K','联合核 · 全体','—','full'),('ST','贪心 · 全体','—','full')]]
def greedy():
    return [[l,v('single',p),v('equal',p),v('ST',p)]+delta('single','ST',p)[:2] for l,p in zip(names,formal)]
def utility(p='recipe'):
    return [[l,v(m,p),v(m,p,'rmse'),v(m,p,'r2'),v(m,p,'severe',fmt='.1%'),sel(m,p)+'/'+sel(m,p,'budget'),v(m,p,'rf_list_mae')] for m,l in zip(['coarseLig','DRFP','RXNFP','RF','Kadd','K','single','ST'],['粗类配体 · 代码','DRFP','RXNFP','RF','Kadd','K','单项','ST'])]
def short():
    return [[l,v('RF',p),v('Kadd',p),v('K',p),v('ST',p),delta('Kadd','K',p)[0],delta('RF','ST',p)[0]] for l,p in zip(names,formal)]
def b_test():
    return [[l,v(m),v(m,'product_scaffold'),v(m,'boryl_unseen'),v(m,'leaving_unseen')] for m,l in zip(['coarseLig','papercoarseLig','Xridge','Xadd','Xjoint','Xmean'],['前馈网络 · 代码','前馈网络 · 正文','线性岭回归','加法核','联合核','联合核 · 均值'])]
def solver():
    return [[l,v('NW1',p),v('NWcv',p),v('K',p)]+delta('NWcv','K',p)[:2] for l,p in zip(names,formal)]
def chart_rows():
    return [('联合核相对加法核','Kadd','K'),('贪心相对单项','single','ST'),('贪心相对等权','equal','ST'),('贪心相对随机森林','RF','ST')]
draft='--preview' in sys.argv
base='https://github.com/reactionarytk/coupling-yield-thesis-experiments/tree/research/suzuki1-reaxys-bench-v1/experiments/suzuki1/reaxys_bench_v1'
d1='https://doi.org/10.1021/jacs.1c12005'
d2='https://doi.org/10.26434/chemrxiv-2022-lb8b8-v2'
header=['方法']+names
bbhead=['输入','原文','原循环','折间重置','正文版','随机留出']
rrhead=['方法','原文 R²','语料','本地 R²','MAE','RMSE']
ghead=['留出','单项','等权','贪心','单项−贪心','95% 区间']
uhead=['方法','MAE','RMSE','R²','严重率','命中','固定名单 MAE']
shead=['留出','直接加权','内层选幂','核岭','差值','95% 区间']
sh=['留出','RF','加法核','联合核','贪心','联合增益','贪心对 RF']
bh=['原始信息相同','条件组合','产物骨架','含硼侧','离去侧']
apphead=['留出','名额','RF','ST','多命中 [95% 区间]','估值改善 [95% 区间]']
def appdata():
    dr={(r['protocol'],r['metric']):r for r in read('decision_pairs') if r['reference']=='RF' and r['target']=='ST'}
    out=[]
    for n,p in zip(names,formal):
        r=dr[p,'hits'];s=dr[p,'fixed_mae']
        def disp(q,f):
            return format(float(q['gain']),'+'+f)+' ['+format(float(q['lo']),f)+', '+format(float(q['hi']),f)+']'
        out.append([n,r['budget'],str(int(float(r['baseline']))),str(int(float(r['estimate']))),disp(r,'.0f'),disp(s,'.3f')])
    return out
def markdown():
    report=f"""# Suzuki1 上的 Reaxys 文献方法迁移与核模型消融

2026-12-25 · [运行说明](README.md) · [冻结方案](protocol.json) · [补充诊断](solver_plan.md) · [独立读回](verification.json)

**建议合并特征处理和核预测。** 条件组合未见时，同一套结构与条件信息交给相同核岭求解器，从加法改为联合核，MAE 从 {v('Kadd')} 降到 {v('K')}。相同 33 个候选预测中，12 步贪心相对内层最佳单项只改善 {gain('single','ST')}。联合建模可以作为主要实验证据，贪心保留为集成消融。

## 样本与估计目标

4,684 条原记录中有 4,627 条可解析，沿用净变换复核后 4,613 条，其中 1,284 条产率至少为 80%。两种角色留出排除 4 条角色不唯一的记录。指定目标产物作为计划输入，不能理解为只凭反应物预测。实验条件组合由原协议定义，相邻块仅近似相邻实验系列。缺少 DOI 或专利族键，不能认作跨文献测试。来源审核见[数据清单](../source_transfer_v1/provenance.json)。

六种留出各做五折，沿用 TD2 开发池拟合，校准池隔离，外层测试仅评分。四个分组内折负责选择单项、贪心和附加核平滑参数。预设主比较为条件组合未见。按同一测试行计算绝对误差差值，折内按留出组配对重抽样 3,000 次，给出百分位 95% 区间。正数表示后一方法降低 MAE。区间以本次已训练模型为条件，不包含重训随机性，多项比较未作联合校正。这些是同一语料的开发期证据。

{tabl(sh,short())}

![条件组合留出下的配对差](contrasts.svg)

## 两篇文献在本地的实现边界

**[Beker 等，JACS 2022，表 3](https://doi.org/10.1021/jacs.1c12005)**。复现四种独热编码 MSD 产率回归。两侧分别为半径 3、512 位 Morgan，温度按 (T−90)/100 缩放，溶剂细分或粗分，碱类别及可选的五项配体量。40 ELU → 10 sigmoid → dropout 0.05 → ReLU，Adam 默认学习率 0.001，种子 10，批量 20，训练 30 轮，目标除以 100。正文第二层写成 linear，另跑全部四种输入。代码与正文各 35 个划分 × 4 项，合计 280 个独立拟合。均不截断网络预测。

{tabl(bbhead,b80())}

逐轮调用并跨折使用同一优化器时，有三组在第三折输出全零，另有五组的折内预测极差小于 0.1 个百分点。保留全部结果，未据此重选轮次。280 个独立拟合的最小折内预测标准差为 14.74。调用方式和随机序列也有差异，无法把退化完全归因于优化器。

原文为杂环专项语料。原循环按本地编号顺序五折、逐次单轮 fit、跨折沿用 Adam，仅诊断实现差异。省去与已知条件产率回归无关的条件枚举。折间重置和正文版均使用同一顺序五折，前者按源码激活。随机留出是本课题独立三池口径的代码版。B80 原循环列取五折 MAE 算术平均，其余本地指标按不重叠折合并。原文数据顺序、筛选、完整标签映射无法照搬。576 行无法按规则提取温度，3,951 行识别到配体编码。未实施嵌入条件、专用损失和其他语言模型。未按测试误差挑轮次。

**[Lin 等，Reaxtica，ChemRxiv v2，表 3](https://doi.org/10.26434/chemrxiv-2022-lb8b8-v2)**。该版为预印本。报告在 6,730 条 Reaxys 数据上的 R² 为 0.234，HTE 为 0.87。作者代码用 2022+j 和 2202+j 两步拆分后合并前两池，实际 90% 拟合，10% 测试，重复 5 次。下表取五次指标平均，测试集可能重叠。原文列仅提供尺度参考。

{tabl(rrhead,r90())}

Reaxtica 用作者 qmdesc 和 TSEI 路径、43 列及工作簿预排的 9 列，scikit-learn 0.23.1，500 棵树、OOB，缺省随机种子补为 42。另用 1.6.1 验证版本影响。DRFP 2,048 位与 RXNFP 256 维均用原脚本 XGBoost 1.5.0，999 轮，深度 12，学习率 0.01，最小子节点权重 6，列采样 0.6，行采样 0.8，种子 42。作者未附逐条指纹矩阵，本地只编码双底物和指定目标产物，不含条件。完整训练预算不等于同源数据逐值再现。

## 统一留出对照

{tabl(header,stock())}

代码版和正文版保持同一输入范围。完整 K、ST 及 RF 还能读取指定目标产物和更完整的条件，跨方法差包含输入差异。Klinear 只消除条件内部两两乘积提供的额外信息。核心对照固定其它部分，将 K 中跨结构和条件的乘积替换为两项均值而得到 Kadd。

## 联合核与核岭求解

A 和 B 分别度量两侧底物相似度，P 为目标产物相似度。S = 0.30A + 0.30B + 0.40P，AB 表示两侧在同一历史反应上的相似度乘积。E 表示条件组合完全相同，H 汇合条件分量及其两两组合。系数沿用 [TD2 实现](../transfer_decision_v2/fit_td.py)。

- K = 0.15S + 0.10H + 0.45SH + 0.10AB + 0.10ABH + 0.10SE。
- Kadd 将 SH、ABH 和 SE 依次替换为 (S+H)/2、(AB+H)/2、(S+E)/2，保留 AB 和条件内部交互。
- 以训练目标矩阵 Z 的列均值 m 为中心，解 (K + 0.12I)α = Z − m，对查询反应输出 m + kᵀα。K 规定历史证据如何匹配，α 依赖训练标签。贪心在多个已生成的预测列之间选择，属于集成层。

因此，K 相对 Kadd 的改善应归给这组跨结构与条件的联合匹配规则。它没有单独证明每一项乘积、第二章学习角色、局部位点或核岭算法本身有效。

## 三项独立归因

**同一原始输入。** 锁定 Beker 粗类含配体矩阵，不补目标产物及其它字段。Xadd 用双侧 Tanimoto 均值 S 和条件高斯核 C 的算术均值。Xjoint 用 0.25S + 0.25C + 0.50SC。二者同为正则 0.12 的核岭和相同双读出。条件组合留出的改善为 {gain('Xadd','Xjoint')}。与代码版网络相比改善 {gain('coarseLig','Xjoint')}，后者同时改变了求解器、相似度和读出。同一原始信息上用正文版作对方时，联合核的改善是 {gain('papercoarseLig','Xjoint')}。

{tabl(bh,b_test())}

**同一核。** 固定 TD2 联合核和读出，直接归一化相似度作核平滑，另以四折内层选择幂次作为更强对照。最后一项是内层选幂减核岭。核岭使用训练均值中心化目标，通过 (K + 0.12I) 的线性方程求权重。输出包括产率及累计概率，经单调修正后将均值与中位数平均。30 个外折的核平滑都依据各自开发池选中了四次幂。

{tabl(shead,solver())}

条件组合未见时，核岭相对训练内选幂的改善为 {gain('NWcv','K')}。区间跨零，单纯更换权重求解器的优势不稳定。

**同一预测库。** 11 种核与正则配置各读出均值、中位数、两者平均。内层最佳单项取折外 MAE 最小的一列。12 步贪心每次选择使当前平均预测误差最小的一列，允许重复，历史选择次数除以 12 就是其权重。最后一项比较最佳单项和贪心。固定 K 并非此库的一列，不能用 K 减 ST 推算贪心贡献。

{tabl(ghead,greedy())}

## 共同子集

共有 1,950 条能按受限组件规则构造全部描述符，占 42.3%。按首次排除原因，配体 2,045，溶剂 358，离去柄 117，含硼柄 71，碱 70，钯 2。未对缺失组分臆造 SMILES。各方法在同一训练和测试行重拟合。九列核岭只使用原九列训练内标准化后构造高斯核，未调参。K 和 Kadd 额外使用完整输入。不能把子集上的优势外推至全体，或把 K 与九列 RF 的全部差异归给回归器。求解器与九列替换均为看过部分结果后增加的诊断。

{tabl(header,common())}

新增共同样本指纹复核，仅比较主检验和作者式随机拆分。共同样本上各模型重新训练，不截取全体样本模型的测试子集。指纹仍少条件输入。下表依次为 MAE。

{tabl(['方法','条件组合未见','五次随机均值'],[[m,fmt9(m),v(m,'R90',s='common')] for m in ['Rea','RXNFP','DRFP','K']])}

{tabl(['条件组合对照','改善','95% 区间','胜折'],[win(a,b,s='common') for a,b in [('Rea','K'),('Rea43','K'),('Rea','Q9mean'),('Rea','Q9'),('Q9','K'),('Kadd','K')]])}

## 有限预算的补充检查

按各自点预测选每折前 10%，向上取整，编号破同分。命中为产率 ≥80%，严重率为绝对误差 >20 个百分点的比例。最后一列用原 RF 的相同名单，包含未达标反应。仅此列可用于同名单估值比较。下表之后的应用分析为追加探索。旧 TD2 用概率和不同取整规则，不能跨表比较。

{tabl(uhead,utility())}

相对 RF 的贪心集成 ST 在同一预算下的命中数和固定名单估值。两项增量分别为 ST 减 RF 的命中数，及 RF 减 ST 的固定名单 MAE。折内按测试组重抽样 3,000 次，命中每次重排，估值保持入选身份。

{tabl(apphead,appdata())}

含硼侧未见时，内层最佳单项已经命中 391 条，ST 命中 390 条。ST 比 RF 多命中 27 条不能归于贪心。条件组合未见时，加法核在 465 个名额中命中 240 条，联合核命中 231 条。全域误差与预算内筛选价值需要独立验证。[详细区间](decision_pairs.csv)

## 建议的章节安排

第三章《结构与实验条件的联合表征及跨反应产率预测》。将原 3.1–3.7 压缩为数据审核、角色与位点表征、描述符验证。原 3.8–3.9 与 4.1–4.3、4.7 合为结构条件相似度、核岭读出、文献对照及消融。保留量化筛选负结果和贪心实验，详表放附录。第二章学习角色须与固定含硼分槽区分。

第四章《历史支持不足时的预测可靠性与有限预算筛选》。接收第三章冻结的折外及测试预测，独立校准池确定风险和决策规则。按原 4.4–4.6、4.8 的任务重排。先比较固定复核比例下严重错误召回和保留误差，再比较固定实验名额的命中及低产误选，最后在同一名单上比较估值。此前 [TD2](../transfer_decision_v2/REPORT.md) 中，复核 20% 时含硼侧召回从 27.9% 升至 34.7%，条件组合从 21.0% 变为 20.8%。若缺少可重复的决策收益，应将这部分作为应用验证节，避免凭模型名称硬拆两章。

[逐折](fold_metrics.csv) · [汇总](metrics.csv) · [配对区间](paired.csv) · [划分核验](checks.csv) · [求解器内层](solver_oof.csv) · [贪心选择](greedy_choices.csv) · [训练核查](beker_checks.csv) · [原循环](b80_diagnostic.csv) · [逐折读回](feedforward_signal.csv)
"""
    if not draft:(D/'REPORT.md').write_text(report,encoding='utf8',newline='\n')
def svg():
    h=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="266" viewBox="0 0 880 266"><rect width="880" height="266" fill="#f5f8fa"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#143046"><text x="20" y="31" font-size="18" font-weight="bold">条件组合未见　｜　基准 MAE 减目标 MAE，正值有利于目标</text>']
    def X(u):return round(348+300*float(u),2)
    for z in [-.4,-.2,0,.2,.4,.6,.8]:
        a=X(z)
        h.append(f'<line x1="{a}" x2="{a}" y1="52" y2="222" stroke="{"#486174" if z==0 else "#cfdae2"}"/><text x="{a}" y="245" font-size="13" text-anchor="middle">{z:.1f}</text>')
    for i,(label,x,z) in enumerate(chart_rows()):
        s=pairs['full','recipe',x,z];y=72+41*i;color='#08756c' if float(s['lo'])>0 else '#496782'
        h.append(f'<text x="20" y="{y+5}" font-size="15">{label}</text><line x1="{X(s["lo"])}" x2="{X(s["hi"])}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/><circle cx="{X(s["gain"])}" cy="{y}" r="5" fill="{color}"/><text x="618" y="{y+5}" font-size="15">{gain(x,z)}</text>')
    if not draft:(D/'contrasts.svg').write_text(''.join(h)+'</g></svg>\n',encoding='utf8')
def pdf(outfile):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase import pdfmetrics as pm
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    for tag,f in [('M','msyh'),('B','msyhbd')]:
        pm.registerFont(TTFont(tag,'C:/Windows/Fonts/'+f+'.ttc',subfontIndex=0))
    w,h=A4;L=41;R=w-L;W=R-L
    c=Canvas(outfile,pagesize=A4)
    c.setTitle('Suzuki1 文献复现与章节调整');c.setAuthor('Suzuki1 课题实验记录')
    navy='#102F47';ink='#203B50';mute='#526D7E';teal='#00776F';ice='#EEF5F5';sep='#CFDFE5';white='#FFFFFF';amber='#99511F'
    def t(x,y,s,size=10,col=ink,b=0,align='left',mx=None):
        font='B' if b else 'M'
        if mx and pm.stringWidth(s,font,size)>mx:
            size=mx*size/pm.stringWidth(s,font,size)
            if size<7.2:raise RuntimeError(s)
        c.setFillColor(HexColor(col));c.setFont(font,size)
        {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,h-y,s)
    def line(x,y,x2,y2,col=sep,width=.6):
        c.setLineWidth(width);c.setStrokeColor(HexColor(col));c.line(x,h-y,x2,h-y2)
    def rect(x,y,dx,dy,col):
        c.setFillColor(HexColor(col));c.rect(x,h-y-dy,dx,dy,fill=1,stroke=0)
    def page(n,title,sub):
        c.bookmarkPage(f'p{n}');c.addOutlineEntry(title,f'p{n}')
        t(L,37,'SUZUKI1     /     研究记录                                           2026.12.25',9,teal,1)
        t(R,37,f'文献方法迁移与消融      /      {n:02d}',9,mute,0,'right')
        line(L,49,R,49,teal,1.1)
        t(L,85,title,21,navy,1,mx=W);t(L,108,sub,10,mute,mx=W)
        line(L,794,R,794)
        t(L,813,'Suzuki–Miyaura 偶联反应研究'+'    /    指标均来自折外测试，内层结果单独标注',8.1,mute)
        t(R,813,f'{n}   /   7',8.8,teal,1,'right')
    def end():c.showPage()
    def sec(y,label):rect(L,y-11,3,13,teal);t(L+10,y,label,12.4,navy,1,mx=W-10)
    def block(y,s,f=10.1,dx=0,limit=790,color=ink,sp=17):
        x=L+dx;w0=W-2*dx
        z='';lines=[]
        for ch in s:
            if ch=='\n' or (pm.stringWidth(z+ch,'M',f)>w0-6 and ch not in '。，；：、）】％'):
                lines.append(z);z=''
            if ch!='\n':z+=ch
        if z:lines.append(z)
        for a in lines:
            t(x,y,a,f,color,mx=w0)
            y+=sp
        if y-sp>limit:print('CHECK HEIGHT',c.getPageNumber(),s[:15],y-sp,limit)
        return y
    def table(y,head,rows,widths,rh=22,hot=(),size=9.35,lh=0):
        xs=[L]
        for v0 in widths:xs.append(xs[-1]+v0*W/sum(widths))
        for i,row in enumerate([head]+rows):
            assert len(row)==len(widths)
            fg=white if not i else (teal if i in hot else ink)
            rect(L,y,W,rh,navy if not i else ('#DFF2EF' if i in hot else ('#F1F5F8' if i%2 else white)))
            for j,a in enumerate(row):
                t(xs[j]+7 if j==0 else (xs[j+1]-7 if not lh else (xs[j]+xs[j+1])/2),y+rh/2+.345*size,a,size,fg,int(i==0 or i in hot),'left' if j==0 else ('right' if not lh else 'center'),mx=xs[j+1]-xs[j]-11)
            y+=rh
        line(L,y,R,y)
        return y
    def note(y,s,limit=785):return block(y,s,9.15,0,limit,mute,15.1)
    def link(x,y,lab,url):
        t(x,y,lab,9.4,teal,1)
        c.linkURL(url,(x,h-y-3,x+pm.stringWidth(lab,'B',9.4),h-y+11),relative=0)
    page(1,'联合核的收益比贪心集成更明确','从同一测试记录出发，分别看输入、核函数、回归求解与集成选择。MAE 单位为产率百分点。')
    rect(L,130,W,76,ice)
    for i,(num,lab) in enumerate([('4,613','复核后主语料'),('+0.448','联合核相对加法核'),('+0.077','贪心相对最佳单项')]):
        x=L+14+i*W/3
        if i:line(x-15,145,x-15,191,sep)
        t(x,164,num,20,teal if i==1 else navy,1);t(x,187,lab,9.6,mute)
    sec(235,'六种留出下的预测误差')
    table(249,sh,short(),[86,55,64,64,56,74,82],22,(1,),9.35)
    note(420,'联合增益为加法核减联合核。最后一列为随机森林减贪心集成，包含整套方法的差异。条件组合未见是事先指定的主要检验，另外五种划分用于检查迁移方向。',458)
    sec(478,'同一批未见条件组合，哪些差异经得起配对比较？')
    rect(L,494,W,150,'#F5F8FA')
    xx=lambda z:L+208+float(z)*153
    for z in [-.4,-.2,0,.2,.4,.6,.8]:
        x=xx(z);line(x,505,x,617,mute if not z else sep,.85 if not z else .45);t(x,632,f'{z:.1f}',8,mute,0,'center')
    for i,(label,x,z) in enumerate(chart_rows()):
        a=pairs['full','recipe',x,z];row=520+i*27;co=teal if float(a['lo'])>0 else mute
        t(L+10,row+3,label,9.1,ink,1)
        line(xx(a['lo']),row,xx(a['hi']),row,co,2)
        c.setFillColor(HexColor(co));c.circle(xx(a['gain']),h-row,3.2,fill=1,stroke=0)
        t(R-10,row+3,gain(x,z),9.4,co,1,'right')
    note(662,'横线为 3,000 次折内分组配对重抽样的 95% 区间。右侧为改善。等权对照的下限约 0.00034，三位小数显示为 0.000，对这一边界结果应谨慎解释。',703)
    block(719,'建议把结构与条件的联合表征、核岭求解和贪心消融合在第三章。第四章若单列，核心问题应转为哪些预测需要人工复核，以及固定实验名额时能选中多少高产反应。',11,0,779,navy,19)
    end()
    page(2,'两篇 Reaxys 文献，三种比较口径','原文数字用于了解量级。评价模型优劣时，只比较 Suzuki1 上相同的测试行。')
    sec(143,'Beker 等，JACS 2022　｜　产率回归，MAE 越小越好')
    table(161,bbhead,b80(),[104,54,76,82,73,80],22,(),9.4)
    note(290,'原循环逐轮调用并跨折复用 Adam，三组输入的第三折输出全零，仅作诊断。折间重置与正文版均按本地编号顺序做五折。最后一列是本课题随机三池留出的代码版。',334)
    block(345,'两个底物各用 512 位、半径 3 的 Morgan 指纹，附加碱、溶剂、温度及可选配体。网络宽度 40 和 10，第一层 ELU，输出 ReLU，Dropout 为 0.05。论文第二层写 linear，代码用 sigmoid，两版各跑 140 个独立拟合。Adam 默认学习率 0.001，批量 20，种子 10，固定训练 30 轮。',9.75,0,409)
    sec(439,'Lin 等，Reaxtica 预印本第 2 版　｜　五次随机划分的指标均值')
    table(456,rrhead,r90(),[126,68,70,74,68,68],18,(),9.2)
    note(635,'作者脚本按 8∶1∶1 拆分后将前两池合并，实际用 90% 训练。五次测试行可重叠。原文的 6,730 条 Reaxys 反应与本地样本不同。子集和全体分别比较。',668)
    block(694,'按作者工作簿从 43 项属性取 9 项，使用 500 棵树和袋外评分，另跑全部 43 项。指纹对照用 XGBoost 1.5.0，每次 999 轮，深度 12，学习率 0.01，最小子节点权重 6，列采样 0.6、行采样 0.8，种子 42。两种指纹在本地都只使用双底物和指定目标产物。',9.9,0,755)
    link(L,770,'[1] Beker 等原文及表 3',d1);link(L+222,770,'[2] Lin 等原文及表 3',d2)
    end()
    page(3,'同一划分下的文献与课题模型','各列独立合并五折测试误差。列内样本与开发池相同，模型使用的原始信息仍有差异。')
    sec(140,'统一测试结果　｜　MAE')
    table(156,header,stock(),[134,65,65,60,60,59,53],20.4,(11,13,14,17),9.1)
    note(545,'代码版与正文版指第二隐藏层的两种实现。粗细分类均为溶剂类别。DRFP 和 RXNFP 未加入实验条件。完整核模型还使用目标产物及更细的条件记录，不能用跨行差值直接证明贪心或单个特征有效。',598)
    sec(616,'样本流向和适用边界')
    block(641,'4,684 条原记录中有 4,627 条可用于产率预测。沿用净变换复核，排除 14 条后剩 4,613 条，其中 1,284 条实测产率不低于 80%。两种单侧留出另排除 4 条角色不唯一的记录，各为 4,609 条。',9.9,0,695)
    block(712,'六种留出都只在开发池拟合，独立校准池未加入本轮训练。相邻块按数据行的结构或条件连续性定义。缺少论文或专利族标识，因此不能证明跨来源泛化。六种留出共享同一批数据。',9.9,0,775)
    end()
    page(4,'固定输入和核，逐项区分收益来源','相似度决定哪些历史反应可以相互借鉴，核岭回归再根据训练标签求解预测系数。')
    sec(139,'对照一　只给两种方法相同的底物与条件信息')
    table(156,bh,b_test(),[144,91,91,91,91],21,(5,),9.5)
    block(324,f"固定粗类含配体的输入，不加入产物。设 S 为两侧底物的平均相似度，C 为条件高斯核。将 (S+C)/2 改为 (S+C)/4 + SC/2，核岭正则和读出不变。条件组合未见时，MAE 改善 {gain('Xadd','Xjoint')}。",9.9,0,386)
    sec(404,'对照二　固定课题联合核，只改变历史产率的使用方式')
    table(420,shead,solver(),[85,75,74,62,65,136],21,(),9.3)
    note(585,'直接加权把相似度归一化。内层从 1、2、4、8、16、32、64 中选择幂次，30 折均选 4。差值为内层选幂 MAE 减核岭 MAE。未见条件组合上改善 0.349，区间跨零，单靠换求解器的优势尚不确定。',645)
    sec(670,'核岭回归应放在什么位置？')
    block(696,'核函数定义样本之间的相似程度。核岭回归用训练产率求解带正则项的线性方程，输出预测值。它是监督回归器。两者可以写在一章，因为本研究检验的主要变化在核函数上，求解器承担了验证和预测的作用。',10.1,0,772)
    end()
    page(5,'限定组件齐备范围，再检验集成收益','先核对同一批反应能否提供文献所需组分，再比较同一批候选预测的选择方式。')
    sec(141,'Reaxtica 可对齐的 1,950 条记录　｜　覆盖 42.3%')
    table(158,header,common(),[135,66,66,62,62,61,54],21,(1,6),9.2)
    block(327,f"按首次排除原因，2,045 条配体无法保守映射，358 条溶剂不匹配，另有 260 条涉及反应柄、碱或钯。两边只用共同训练行和测试行。条件组合留出中，九列 RF 的 MAE 为 {fmt9('Rea')}，相同九列换高斯核岭均值为 {fmt9('Q9mean')}。完整联合核为 {fmt9('K')}，它还使用目标产物和更多条件。",9.8,0,391)
    sec(419,'固定 33 个候选预测　｜　12 步贪心相对内层最佳单项')
    table(435,ghead,greedy(),[85,60,60,60,85,130],21,(),9.3)
    block(606,'11 种核及正则配置分别输出均值、中位数和二者平均。单项取内层折外 MAE 最小的一列，等权直接平均全部 33 列。贪心逐步加入使当前组合 MAE 最小的一列，允许重复。三者用相同候选库。',9.9,0,660)
    rect(L,679,W,89,ice)
    block(703,'六种留出中，贪心相对最佳单项的区间均跨零。贪心有时好于随机森林，但这包含表征、回归和集成的共同作用。固定联合核 K 不在原候选库中，不能用 K 和贪心的差值衡量权重选择贡献。',10.2,13,765,navy,18)
    end()
    page(6,'估值更准，能否多选中高产反应？','同一预算下分别考察筛选效果和估值。前者允许选择不同反应，后者固定原随机森林的名单。')
    sec(144,'主任务　｜　未见条件组合按预测产率选前 10%')
    table(160,uhead,utility(),[111,55,56,54,62,68,102],20,(),9.15)
    note(359,'严重率为绝对误差超过 20 个百分点的比例。每折向上取整，命中含实测 80%。最后一列固定 RF 名单，未达标记录仍参与估值。这里按点预测排序，和原先按达标概率排序的实验分开。',404)
    sec(436,'同样名额下，贪心集成相对随机森林的结果')
    table(452,apphead,appdata(),[91,53,45,48,112,148],21,(3,),9.15)
    note(619,'两项差值依次为 ST 多选中的高产数、原 RF 名单上估值 MAE 的降幅。按测试折内的结构组重抽样 3,000 次。命中在每次抽样中重新排序，估值保持入选身份。此为追加的探索性分析。',665)
    block(694,'含硼侧未见时，集成在 463 个名额中比 RF 多命中 27 条。但内层最佳单项已命中 391 条，贪心为 390 条。完整系统相对 RF 的优势不能归给贪心。在条件组合未见时，集成和 RF 只相差 1 条。',10.1,0,767)
    end()
    page(7,'第三章回答怎样预测，第四章回答怎样使用','建议合并原有建模部分。第四章只有在独立决策问题具备实验证据时才单列。')
    sec(144,'第三章　结构与实验条件联合表征及跨反应产率预测')
    block(170,'3.1–3.2　承接第二章的角色、成键位点和数据核验。分清学习对齐与固定含硼分槽，保留有代表性的量化特征对照，完整筛选清单放附录。',10,0,213)
    block(221,'3.3–3.5　合并原 3.8–3.9 与 4.1–4.3、4.7。依次说明结构与条件相似度、联合核、核岭求解及读出，最后安排文献迁移、同输入、同核与同预测库对照。贪心只占消融小节。',10,0,285)
    sec(310,'第四章　历史支持不足时的预测可靠性与有限预算筛选')
    block(336,'接收第三章冻结的预测及历史支持信息，重排原 4.4–4.6 和 4.8。独立校准池只用于已经选定的模型。固定输入、划分及预算，比较不同复核和筛选规则。',10,0,389)
    table(402,['小节','要回答的问题','主要对照与指标'],[
         ['4.1  预测风险','哪些反应要优先复核？','同一复核比例下的严重错误召回'],
         ['4.2  拒绝预测','少报多少，误差能降多少？','覆盖率与保留记录的 MAE'],
         ['4.3  候选筛选','有限名额能找到多少高产反应？','命中数、命中率与低产误选'],
         ['4.4  固定名单估值','推荐以后，估产是否更准？','同一名单的配对 MAE 与高估率']], [112,188,213],25,(),9.5,1)
    note(551,'第二节建议补完整风险与覆盖率曲线。已有预警实验中，同样复核 20%，含硼侧严重误差召回从 27.9% 提至 34.7%，未见条件组合却从 21.0% 变为 20.8%。',601)
    sec(626,'向导师说明时，可用这一组对照')
    rect(L,646,W,89,ice)
    block(670,'联合核在未见条件组合上的总体误差降低了 0.448 个百分点。但按同一预算排序，加法核命中 240 条，联合核命中 231 条。这说明总体误差和候选价值需要分别验证。若决策方法没有可重复的收益，就将第四章缩成应用验证节。',10.2,13,730,navy,18)
    link(L,767,'查看实验代码、逐折结果与复现说明',base)
    link(L+267,767,'查看原 TD2 风险与筛选结果',base.replace('reaxys_bench_v1','transfer_decision_v2'))
    end();c.save()
if __name__=='__main__':
    markdown();svg()
    if len(sys.argv)>1:pdf(sys.argv[1])

