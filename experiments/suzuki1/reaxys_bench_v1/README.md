# Suzuki1 同类文献对照与贡献分解

[主要结论及章节调整](REPORT.md) · [完整汇总](metrics.csv) · [逐折指标](fold_metrics.csv) · [配对差](paired.csv)

起点为 [TD2](../transfer_decision_v2/REPORT.md) 的 0790993。表格和代码不包含反应记录。\
[冻结设置](protocol.json) · [正文差异补充](supplement.md) · [样本审核](audit.json) · [40 个划分](splits.json) · [九属性覆盖](rea_coverage.json)

## 两个独立问题

1. 换数据后，已在 Reaxys Suzuki 上发表或公开报告的产率回归方法能达到什么水平？固定原作者公开训练预算，分别用相应的划分规则和课题的统一三池划分。作者的原始数据与本地数据并不相同。
2. 在相同输入和候选预测下，收益来自交互项、预测器还是贪心权重？通过三组受控实验回答。不用与别人的误差差值替代内部消融。

## 上游文件

在授权电脑从 [TT1](../trusted_transfer_v1/README.md) 与 [TD2](../transfer_decision_v2/README.md) 恢复原设定目录。核对 [原始来源](../source_transfer_v1/provenance.json)。研究目录外新建 S1Lit25/private、refs、backup。P0 已核对 main 为 c929753，TD2 为 0790993。工作区代码以 git blob 的 LF 字节为准，尤其旧检查点会核对源码签名。上游脚本未改写。若在 Windows 克隆，建议使用 git -c core.autocrlf=false clone。

从下列固定版本取原文件，放在 refs 下，只保留文件名，不随公开实验再分发。先审阅源码。训练时仅本地读写。

- [Beker 团队](https://github.com/rmrmg/SuzukiConditions/tree/7ec3cbab269f2e769b4451571775d1fc6e547c45) 的 dataPreparation/parseReaxsysFile_v2.py、dataPreparation/makeDataForKeras_v2.py、regression/regressor.py。按原始字节校验后只使用所需函数。未执行作者脚本中读取文本的 eval。
- [Reaxtica](https://github.com/PKUMDL-AI/Reaxtica/tree/004290f8e620dd3ae683bc5393eafe2f8c8b76a1) 的 Utils/TSEI.py、Utils/analyzed_descriptor.xlsx、SMC/predict_SMC_Reaxys.py 和 SMC/predict_rxnfp+drfp.py。保留作者逐原子、逐键的循环选点规则，不用本课题结果反向校正作者选点。多个候选原子时这一规则有歧义。TSEI 和 qmdesc 仅缓存相同输入的确定性运算。
- 课题同一数据库不等于同一批样本。上轮核对 Beker 筛选前清单与原始 CSV 有 70 个编号相交，最终纳入及文献级重合未知。无论文来源键，不把相邻块写成文献独立留出。

## 环境与顺序

使用三套独立解释器。主环境 Python 3.9，RDKit 2023.09.6、numpy 1.26.4、scipy 1.13.1、scikit-learn 1.6.1、torch 2.6.0、qmdesc 1.0.6、drfp 0.3.6、rxnfp 0.1.0、xgboost 1.5.0。保留完整 TD2 依赖。TF 环境 Python 3.9，tensorflow-cpu 2.8.4、keras 2.8.0、numpy 1.22.4、protobuf 3.19.6。原版森林环境 Python 3.8，scikit-learn 0.23.1、numpy 1.21.6。qmdesc 内置参数只额外允许反序列化 argparse.Namespace。离线运行，禁止把受限记录送往外部服务。使用主环境时应先检查依赖路径下实际导入的版本。

从 524 根目录执行，复用已核验的同一版本文件时可以跳过已通过的阶段。全新复算请在另一副本中进行。下面将各环境的 python 可执行文件分别记为 $py、$tf、$rfpy，独立的包目录只在对应环境设置。

~~~powershell
$env:PG_SOURCE="$PWD/RSAY_resume/private"
$env:PG_OUT="$PWD/S1Pair17/private"
$env:BY_OUT="$PWD/S1Budget/private"
$env:ST_OUT="$PWD/S1Source/private"
$env:AUDIT_FILE="$PWD/S1Identity/private/checked.csv"
$env:TR_ROOT="$PWD/S1Clean/private"
$env:TD_OUT="$PWD/S1Verify/private"
$env:BENCH="$PWD/S1Lit25/private"
$env:PYTHONUTF8="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:TF_NUM_INTEROP_THREADS="1"
$env:TF_NUM_INTRAOP_THREADS="1"
$env:TF_ENABLE_ONEDNN_OPTS="0"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:HF_HUB_DISABLE_TELEMETRY="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$e="S1Lit25/public/experiments/suzuki1/reaxys_bench_v1"
& $py "$e/prepare.py"
foreach ($v in 'fine','fineLig','coarse','coarseLig') { & $tf "$e/beker.py" $v }
& $tf "$e/beker_paper.py" 0 1
& $py "$e/beker_summary.py"
foreach ($v in 'fine','fineLig','coarse','coarseLig') { & $tf "$e/literal.py" $v }
& $tf "$e/literal.py"
& $py "$e/rea.py"
& $rfpy "$e/forest023.py"
& $py "$e/match.py" bank 0 1
& $py "$e/match.py" common 0 1
& $py "$e/solver.py"
& $py "$e/same9.py"
& $py "$e/fps.py" DRFP 0 1
$env:CUDA_VISIBLE_DEVICES="0"
& $py "$e/fps.py" RXNFP 0 1
& $py "$e/same_fps.py"
& $py "$e/evaluate.py"
& $py "$e/application.py"
& $py "$e/verify.py"
& $py "$e/backup.py" Final
# 生成 Markdown 与 SVG。另指定 PDF 输出路径时使用支持微软雅黑及 reportlab 的 Python 3.11 或更高版本
& $reportPython "$e/report.py"
~~~

## 额外诊断和续算

- [求解器对照](solver_plan.md)固定联合核与读出，用内层选择的核平滑作比较。另在同样的 9 列上把森林换成高斯核岭。这两项均在观察到部分主表后增补。
- literal.py 另按公开脚本的做法逐次调用 30 次单轮 fit，保留逐轮验证前向计算及跨折 Adam 状态。只在 B80 检查调用方式和优化器状态，见 b80_diagnostic.csv。跨折状态会传递先前训练信息，该版本不进入正式结论。
- same_fps.py 在 Reaxtica 可用子集上增加两种指纹的训练，只检验条件组合未见和 90% 随机训练口径。此项为增加的同样本对照，预先限定这两种划分，未据此修改主实验。
- 全部指纹先离线准备。中断后可在确认上个同名训练进程退出后按原命令重启，也可在两个缓存齐全时用 resume.py 分配未完成的折。*.claim 是计算中标志，只有确认原任务退出时才清理相应标志。所有完成的模型由临时文件原子改名，调度不改变随机种子、树数或拟合数据。
- application.py 是追加的决策验证。只用原始冻结点预测。在主指标已知后补充，使用 5241225 为随机种子，3000 次重抽样。各测试折按结构组配对抽取，按重抽样后折大小向上取整选 10%，对每个方法重新排序。估值差保持原 RF 名单的入选状态。严重误差为绝对误差超过 20 个百分点，低产误选为产率低于 50%。未据此调参。
- 验证脚本从缓存重新载入所有指纹模型，独立以矩阵运算复算前馈网络，根据原索引验证同折同记录，交叉检查合并统计和配对差。森林保存划分、描述符、参数和预测，重新预测新记录须在原环境重拟合。
- 本地备份在 S1Lit25/backup 下。先对照 Final_private.json 校验同名 zip 的 SHA-256，在新的 S1Lit25 目录内恢复 private、refs 与日志，并逐项比对成员散列。原始工作簿和 TD2 上游环境仍需从既有授权副本提供。切勿把私有压缩包、逐条记录或路径清单提交到远端。

## 必须区分的口径

- B80 依次按原记录号分五段，80% 拟合，20% 测试。原文专属输入文件顺序无法照搬。R90 每次按 8∶1∶1 建池，依代码将前两池合并，实际训练 90%，测试 10%，重复 5 次。各次测试集可重叠，取指标算术均值。R90 的 common 是在可用子集重新划分。对 B80、R90 的补充 ST 在各自训练池内另做 4 折。所有六种正式留出均只拟合开发集，原校准池不参与本研究。
- Beker 代码只提取了与产率回归有关的部分，没有把作者逐样本枚举溶剂和碱的条件推荐准确率当产率指标。复核版每折同时重置权重与 Adam 状态。另按原脚本跨折重用优化器对象，见 beker_checks.csv 中 legacy 行，只作实现诊断。按公式保留未裁剪网络输出。主对照不读取测试误差选轮数。训练按原批量洗牌，省略逐轮测试集推断。TF 具体版本、并行和随机数流无法保证与作者机器逐位一致。
- 借用原函数从本地 Excel 的实际字段识别碱、溶剂和温度。缺失温度按作者允许缺温选项处理。配体只按已记录名称映射，未识别时使用空配体编码。无条件类别回退到 other。为与既有研究配对，全量比较不套用文献的杂环筛选、专利排除和组分齐备筛选。Reaxtica 在可对齐的适用域重训两边，详细映射在 rea.py。
- 在同一批原始信息上，Xridge 是中心化线性岭，Xadd 将两侧 Morgan 平均 Tanimoto 的 S 与条件向量的高斯核 C 等权相加。Xjoint 用 0.25S + 0.25C + 0.5SC，C=exp(−||u−v||²/2)。Xmean 仅取联合核均值。Xadd、Xjoint 与父研究采用同一均值和分布中位数平均读出及 0.12 正则。严格同输入比较的对方为 coarseLig。K、ST 具有目标产物等额外信息。Reaxtica 子集的 K 也有完整条件和目标产物。
- 另固定原 11 个核配置 × 3 个读出。single 为内层折外 MAE 最小的一列，equal 平均全部 33 列，ST 允许重复的 12 步前向平均。另列的固定核 K 来自 TD2，不能把 ST 与 K 相减当作纯权重效应。
- 估计误差越小越好。折内结构组配对自助法重复 3,000 次。正增量表示目标方法减小 MAE。区间以已有训练为条件，多项比较属于开发期探索。附加排序统一按点预测，折内向上取整、记录号破同分，阈值含 80，固定 RF 候选保留未命中者。与既有按概率及其他取整口径的预警和候选实验分开。
