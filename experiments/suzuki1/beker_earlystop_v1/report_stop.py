"""Render an aggregate-only report from saved, checked metrics."""
import csv,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
def read(n):
 with (D/(n+'.csv')).open(encoding='utf-8-sig') as z:return list(csv.DictReader(z))
metrics={(v['protocol'],v['method']):v for v in read('metrics')}
pair={(v['protocol'],v['reference'],v['target']):v for v in read('paired')}
runs=read('epochs')
assert len(runs)==280 and all(float(i['max_abs_old30'])==0 for i in runs)
curve=read('overfit_check')
assert int(curve[29]['both_lower_train_mse_and_higher_val_mae_than_epoch4'])==20
proto=dict(recipe='条件组合',product_scaffold='产物骨架',boryl_unseen='含硼侧',leaving_unseen='离去侧',block='相邻块',random='随机',B80='编号顺序')
label={'coarseLig':'粗类含配体','coarse':'粗类','fineLig':'细类含配体','fine':'细类'}
names=[m0+u for m0 in ['','paper'] for u in label]
def alias(name):return ('正文 · ' if name.startswith('paper') else '代码 · ')+label[name.replace('paper','')]
def n(x):return f'{float(x):.3f}'
def val(k,m,f='mae'):return n(metrics[k,m][f])
def delta(k,a,b):
 d=pair[k,a,b]
 return n(d['gain'])+' ['+n(d['lo'])+', '+n(d['hi'])+']'
def epochs(k,name):
 return ', '.join(r['best'] for r in runs if r['protocol']==k and r['model']==name)
def table(headers,rows):
 join=lambda a:'| '+' | '.join(a)+' |'
 return '\n'.join([join(headers),join(['---']*len(headers))]+[join(row) for row in rows])+'\n'
best=[int(v['best']) for v in runs];last=[int(v['stopped']) for v in runs]
assert max(last)==min(last)==50
assert max(best)<30
early='coarseLig_stop';original='coarseLig_e30'
t=['''# Suzuki1 · 30轮是否足够？Beker 网络的验证集早停对照

2026-12-26　[复算](README.md) · [冻结协议](protocol.json) · [划分校验](audit.json) · [原始训练设置](../reaxys_bench_v1/REPORT.md)

**在本次训练设置下，第30轮已经晚于验证误差最低点。** 预设主比较为条件组合留出、作者源码版粗类溶剂含配体网络。固定30轮的外层MAE为19.927，验证集选轮后为17.402，改善2.526个产率百分点，折内分组配对95%区间为[1.794, 3.246]，五折均改善。这里用未取整的预测计算差值。

## 训练边界

[Beker等（2022）](https://doi.org/10.1021/jacs.1c12005) 的四种编码各检验源代码与论文正文两个版本。两侧各512位、半径3的Morgan，温度按(T−90)/100处理。输入包括碱类型、细类或粗类溶剂和可选配体变量。网络保持40个ELU单元，第二层10个单元，代码版sigmoid、正文版linear，Dropout 0.05，输出ReLU。Adam学习率0.001，批量20，种子10，损失为产率除以100的均方误差。未改动模型容量、损失、学习率或输入。其他文献方法仍采用[Lin等的Reaxtica预印本](https://doi.org/10.26434/chemrxiv-2022-lb8b8-v2)对应实现，主模型500棵树，DRFP和RXNFP配套XGBoost各999轮。

沿用净变换复核后4613条记录，单侧底物留出4609条。六种划分各五折，仅在开发集内部按原分组做四折。编号顺序五折B80作为独立的敏感性对照，在每次80%训练记录内按顺序划四折。逐轮合并四折验证样本计算MAE。最少观察50轮，连续20轮未出现严格更小的MAE后停止，平局取第一次。早停选轮不使用校准池或测试标签。根据选中的轮次，用全部开发数据重训，同时在同一条训练轨迹记录第30轮和所选轮的预测。旧检查点缺少Adam状态，故按原初始化与洗牌流程重训。逐条验证原30轮预测时最大绝对差为0。
''']
t.append(f'共{len(runs)}个模型外折、{len(runs)*4}次内层拟合。所有内层拟合都实际观察到50轮。按四折验证误差选中的最优轮次范围为{min(best)}至{max(best)}，中位数{statistics.median(best):g}。有{sum(v>30 for v in best)}个模型外折在第30轮后刷新验证最低值。外层重训保留30轮的目的仅为同轨迹对照，早停预测使用已冻结的检查点。')
t.append('''## 为什么继续训练未必更好

![条件组合留出下各外折内的平均验证曲线](validation.svg)

每个外折都使用自己的验证曲线。图中五个外折的验证MAE取算术平均，仅用来展示趋势。主比较选中第5、4、3、4、4轮。考虑四折内的20次拟合，第4轮至第30轮每次都出现训练MSE下降、验证MAE上升。训练MSE的均值从0.03736降至0.00591。图中验证MAE则从17.280升至20.599，第50轮为20.968。两项损失单位不同，只比较各自的变化。训练日志使用批次平均损失，验证时关闭Dropout。20次拟合共享数据，不构成20个独立研究样本。[过拟合诊断](overfit_check.csv)

## 固定同一网络后，选轮对外层预测的影响

改善为原30轮减去早停。各项均在相同测试记录上计算，按外层折内的留出组做3000次配对重抽样。括号为未校正的95%百分位区间。条件组合外的划分与其他输入均为探索性分析。''')
t.append(table(['留出','选中轮次','30轮MAE','早停MAE','改善 [95%区间]','早停RMSE','早停R²'], [[s,epochs(k,'coarseLig'),val(k,original),val(k,early),delta(k,original,early),val(k,early,'rmse'),val(k,early,'r2')] for k,s in proto.items()]))
t.append('## 不同编码和激活函数的早停结果\n\n表内为外层测试MAE。各行独立展示，未按测试成绩挑选配置。')
t.append(table(['配置']+list(proto.values()),[[alias(m)]+[val(k,m+'_stop') for k in proto] for m in names]))
t.append('## 调整训练时长后如何看待联合核\n\n同输入联合核只使用Beker粗类含配体的输入。正差表示同输入联合核的MAE低于早停网络。完整联合核、RF和ST还使用指定产物和完整计划条件，输入不同。')
t.append(table(['留出','早停','同输入联合核','差值 [95%区间]','完整联合核','RF','ST'], [[s,val(k,early),val(k,'Xjoint'),delta(k,early,'Xjoint'),val(k,'K'),val(k,'RF'),val(k,'ST')] for k,s in proto.items() if k!='B80']))
t.append('新条件组合下，同输入联合核相对网络的差距从2.920缩小到0.395，区间跨零。不能再把固定30轮的差距当作网络充分调节后的优势。产物骨架、含硼和离去侧留出仍观察到同输入联合核误差较低。相邻块下早停网络点估计更低。固定求解器，比较同输入联合与加法的独立对照未改变，主划分改善0.460 [0.144, 0.783]。')
t.append('## 候选筛选与估值\n\n按各自预测产率选每折前10%，向上取整并按编号破同分，实测至少80%计为命中。最后两列把原RF所选记录全部保留，包含低产和未达标样本。该对照只按全体MAE选轮。')
t.append(table(['留出','名额','原命中','早停命中','原固定名单MAE','早停固定名单MAE'],[[s,metrics[k,early]['budget'],metrics[k,original]['hits'],metrics[k,early]['hits'],val(k,original,'rf_list_mae'),val(k,early,'rf_list_mae')] for k,s in proto.items() if k!='B80']))
t.append('''主对照在465个名额中少命中18条。整体估值MAE下降没有带来排名同步改善。收益仅针对上述输入、优化器、随机种子、选轮准则与Suzuki1开发语料。无法排除改变其他训练参数后出现不同曲线。保留历史复现与全部负结果。

[每个外折的选轮及模型参数量](epochs.csv) · [验证曲线](dev_curves.csv) · [逐折测试](fold_metrics.csv) · [合并测试](metrics.csv) · [配对区间](paired.csv) · [恢复校验](restore.json)''')
(D/'REPORT.md').write_bytes(('\n\n'.join(x.strip() for x in t)+'\n').encode('utf8'))
print(len(runs),min(best),max(best),statistics.median(best))
