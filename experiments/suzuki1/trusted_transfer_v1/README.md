# Suzuki1 可信表征和结构条件迁移实验

从 [反应身份审计](../identity_audit_v1/REPORT.md) 接续 [ST1](../source_transfer_v1/README.md)。数据范围、主要检验和停止规则见 [protocol.json](protocol.json)。这是重复使用 Suzuki1 的开发期研究。原始文件、身份核查明细、名单、拟合中间量和逐条预测均仅存于私有目录。

## 复现顺序

在同一版本检出整个仓库。先按上游说明恢复已授权的 RSAY、配对几何、预算评价和 ST1 归档与 identity_audit_v1 的 checked.csv。此次没有重算量化属性。已运行环境为 RDKit 2023.09.6、NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.6.1。cohort.json 内 rdkit 为空指上游摘要缺少此键。

从 524 工作区执行以下 PowerShell 命令。替换实际 Python 入口及私有根目录，首次复现务必使用新的 TR_ROOT，不改写先前实验。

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
$env:TR_ROOT="$PWD/S1Clean/replay_private"
$exp="S1Clean/public/experiments/suzuki1/trusted_transfer_v1"
python "$exp/cohort_clean.py"
python "$exp/refit.py" 0 1
python "$exp/score.py"
```

核对 cohort.json 的文件散列和 splits.json 的逐折散列。refit 用签名检查并跳过已完成的外层折，保留 dev 文件以便从中断处续跑。若通过 Git 换行转换检出脚本，需按原始 Git blob 的 LF 字节复原后才能复用旧签名。score 可按名称先做单一留出，最后无参数执行生成全量指标。正式评分逐折核对上游锁定的预测散列。verification.json 中 labels_in_train 为全集可用标签计数，逐折实际开发、校准与测试数量以 pools.csv 为准。

## 文件口径

- metrics.csv 为逐折、汇总和亚组回归误差。fold=0 为合并折外记录。single 在同一模型上仅改变评分范围，novel 和 shared 按开发库是否出现条件组合分组。
- risk.csv 为严重误差预警和保留样本风险。intervals.csv 为独立校准后的区间覆盖与宽度。
- ranking.csv 为分折选取后的统计，合并 AP 使用池化折外分数。paired.csv 为折内按组重抽样，效应大于零表示箭头右侧改善。
- 旧 ST 与新 ST 使用同一建模流程。旧 RF 在结构协议中读自 RSAY，在其余协议中读自 ST1。清洗的主要归因使用同流程 ST，不把 RF 差异归因于清洗。
- 私有备份按阶段存放于 524/S1Clean/backup。对照同名 private_manifest.json 的档案及成员 SHA-256，在新的目录解压并逐一核验后，才可将 TR_ROOT 指向恢复目录。仅恢复本轮模型输出仍需上游私有输入和旧锁定预测。
