# Suzuki1 迁移、预测可靠性与筛选的配对验证

[冻结方案](protocol.json) ｜ [父研究](../trusted_transfer_v1/REPORT.md) ｜ [划分散列](../trusted_transfer_v1/splits.json) ｜ [分池统计](../trusted_transfer_v1/pools.csv)

本实验在父研究的独立分支中继续。原始反应、映射、模型、预测、校准数据和清单留在授权私有目录。复现需要原有授权和相同的上游缓存，不包含新增量化计算。基线 ST 是上轮使用内层折外误差和 Brier 分数分别选定的融合点预测和概率预测。RF 是上轮清洗后重训的随机森林。

## 复现

从 524 目录设置下列环境。需要检出完整研究分支，保留脚本原始字节和 LF 换行。按 [TT1 恢复说明](../trusted_transfer_v1/README.md) 恢复上游文件，TR_ROOT 指向 TT1 的完整私有目录，TD_OUT 指向独立可写目录。启动时检查上游输入、核查表、划分和旧预测签名。Windows 已测环境为 RDKit 2023.09.6、NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.6.1。

```powershell
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:PG_SOURCE="$PWD/RSAY_resume/private"
$env:PG_OUT="$PWD/S1Pair17/private"
$env:BY_OUT="$PWD/S1Budget/private"
$env:ST_OUT="$PWD/S1Source/private"
$env:AUDIT_FILE="$PWD/S1Identity/private/checked.csv"
$env:TR_ROOT="$PWD/S1Clean/private"
$env:TD_OUT="$PWD/S1Verify/replay"
$exp="S1Verify/public/experiments/suzuki1/transfer_decision_v2"
python "$exp/fit_td.py"
python "$exp/test_td.py"
python "$exp/score_td.py"
```

fit_td.py 接受可选折名，例如 recipe_1。无参时补完剩余折并生成锁定清单。test_td.py 从固定特征及上游预测恢复后屏蔽外层产率，重拟合二级修正和决策校准。此检查不包括重新拟合上游模型。score_td.py 核对锁定文件后单独评分，独立校准池中按自身标签校准的概率绝不进入测试指标。恢复已有数据时，在新副本中解压并逐个核对 S1Verify/backup 内私有清单的 SHA-256，认准 TD_OUT 下的 inner、state、dec 和 lists 文件。恢复后直接运行 test_td.py 及 score_td.py。重新拟合可能因数值库及文件格式细节导致文件哈希变化，须比较同一记录上的数值。

## 模型定义

1. 已知两侧底物、指定目标产物和实验计划。A、B、P 是三个整分子的 Morgan 相似度。S = 0.30A + 0.30B + 0.40P。条件的四个分量分别为试剂、催化剂和溶剂的集合交并比，以及温度中点按百摄氏度缩放后差值绝对值的指数核 exp(−5|Δt|)。缺失不计分，空集不匹配。C 为四项均值，D₂ 为六对分量乘积的均值。只用字段字面值，未推测缺失的配体或配比。
2. E 表示四项编码整体相同，可能包含共同缺失。N 是归一试剂名称交并比，T 额外要求温度记录类型相同。L = 0.50C + 0.25E + 0.15N + 0.10T，H = 0.50L + 0.50D₂。相似度均针对同一条开发库历史反应计算。
3. K = 0.15S + 0.10H + 0.45SH + 0.10AB + 0.10ABH + 0.10SE。Kadd 将 SH、(AB)H、SE 分别替换为两个因子的平均，保留 AB 和条件内部的相互作用。Klinear 仅把 D₂ 换成 C。三者系数总量、输入、核岭回归惩罚 0.12 及均值与分布中位数的平均读出相同。替换乘积会改变相似度的实际尺度，不能据此推断因果机理。K、Kadd 和 Klinear 均不使用后续修正。
4. K 在开发集四折产生逐条折外预测，联合 0.65 惩罚下的读出、冻结 S/J/W 分歧和分布特征，拟合残差岭回归。通用版 generic 使用 10 个预测特征，adaptive 增加 11 个支持特征，具体见 fit_td.py 中的 sup。残差截至正负30，校正上限8，标准化后岭惩罚200。点预测均提前冻结。
5. 每折在独立校准池对上述 adaptive 与原 ST 进行同构决策校准。分别估计绝对误差超过20、产率至少80、产率低于50的概率。基础输入为各自点预测、原始达标分数、共用 K 的分布摘要和分歧，共5维。扩展版增加相同的11维支持量。固定逻辑回归 C=0.05，无调参。概率采用 80 的左极限，风险标签依赖被监测模型，跨预测器的召回率不能直接作配对归因。
6. 每折在原测试池内按最近整数、半数取偶确定名额。并列按固定 ID 散列。风险复核 20%，候选 10% 为主，5% 与20%为敏感性。收益示例按命中数减去低产数的一半计算，阈值与折价是研究设置，不代表工艺标准或实际货币价值。

## 文件读法

- performance.csv 给出合并折外结果，novel 与 shared 相对于各自开发库。fixed_mae 只在共同 RF 名单上评价。folds.csv 同步提供外层逐折结果。
- alarms.csv 的 A 和 S 分别监测 adaptive 和 ST，b 与 f 对应基础及增加支持变量，bad 为严重误差。kept_mae 只针对未要求复核的记录。
- selection.csv 中 hi 按校准达标概率排序，util 按达标概率减 0.5 倍低产概率排序。RFcls 使用同一编码与开发库的 100 棵树分类森林。AP 为多折合并分数的描述统计。第二个阈值用于低产风险，不调整高产定义。
- paired.csv 对主预算折内重抽样，原固定名单估值仅重抽权重，不改变名单。正差表示 method 较 reference 改善。普通百分位区间未校正。sign_tail 为带加一修正的双侧经验符号尾概率，四项主比较另列 Holm 调整值，仅为探索性近似。工程门槛见冻结协议。所有结果基于一份多轮使用的 Suzuki1 数据，未视为独立验证。
