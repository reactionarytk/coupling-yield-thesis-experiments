# Suzuki1 有限预算与跨结构产率预测

先读 [REPORT.md](REPORT.md) 和 [protocol.json](protocol.json)。本目录以 45d266250ccb9435248bdb6fcee71acff8edb88e 为基线。结果来自开发期的三套结构留出。未修改学位论文。公开目录只含代码、配置、哈希及汇总结果。

## 私有依赖

需授权的 RSAY 输入与归档、同源分子缓存及上一阶段配对几何数据。请在完整仓库的独立副本操作，保留相邻的 paired_geometry_v1、role_site_feature_selection_v11 和 rsay_v1。仅打开来源可信且通过哈希检查的历史 pickle。不要在带有原实验结果的工作树重跑写入步骤。

|路径或变量|用途|
|---|---|
|PG_SOURCE|RSAY_resume/private，含 suzuki1/input、work 下的分子缓存和 rsay 下 p0、p3、p5、scratch、replay|
|PG_OUT|S1Pair17/private，含 features.npz 及 reference_checksums.json|
|BY_OUT|与仓库及以上输入隔离的私有目录。本次为 S1Budget/private|
|S1Budget/backup/private_P6.zip|195 个基础分组、15 个锁定外层结果、15 个机制对照、15 个稳健性对照、1 个电子属性缓存及 sha256.json|
|03_数据与结果/S1Budget_private_20261218|本机第二份私有归档和校验记录，与首份在同一块磁盘|
|S1Budget/backup|阶段 Git bundle、补丁与公开归档，最终文件前缀 BY|

压缩包内含逐条状态与预测，禁止上传公开仓库。P6 包没有复制历史原始反应、分子库、RSAY 模型或可部署的全部系数。它支持恢复本轮结果，彻底重训仍需上述历史依赖。核回归直接求解，由训练数据、哈希及冻结配置重建。本次使用 Windows Python 3.9.21、RDKit 2023.09.6、NumPy 1.26.4、SciPy 1.13.1、pandas 2.2.3、scikit-learn 1.6.1，另需 threadpoolctl 和 matplotlib。不可用 python -O 关闭断言。

## 快速恢复核验

在授权的 524 工作区使用 PowerShell。若从 Git bundle 恢复，令 $d 指向恢复仓库下相同的实验目录。下列核验直接读取私有 ZIP，无需把旧的逐条结果展开到代码库。refit.py 需要全新路径。

~~~powershell
$root=(Get-Location).Path
$py='D:\Anaconda\envs\rdkitlearning\python.exe'
$d="$root/S1Budget/public/experiments/suzuki1/budget_yield_v1"
$env:PG_SOURCE="$root/RSAY_resume/private"
$env:PG_OUT="$root/S1Pair17/private"
$env:BY_OUT="$root/S1Budget/private"
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$archive="$root/S1Budget/backup/private_P6.zip"
& $py "$d/verify.py" $archive
if($LASTEXITCODE){throw 'archive replay failed'}
$env:BY_OUT="$root/S1Budget/refit_$([guid]::NewGuid())"
& $py "$d/refit.py" $archive
if($LASTEXITCODE){throw 'cold refit failed'}
~~~

verify.py 逐成员校验 SHA-256 和 195 组记录划分，按冻结选择从基础输出重建 15 个外层点预测与高低产排序，核对 MAE、命中数和入选标记。refit.py 读取归档的电子属性与原有可信库，在产物骨架第 1 折重拟合并检验数值。verify.py 的 --record 仅供初次生成验收记录使用。新代码副本中换行字节可能与原始工作区不同，旧缓存逐字节签名会拒绝混用。归档回放使用 verify.py，全量新算从空目录开始。

## 从授权数据重新计算

在**可写的独立代码副本**中沿用以上变量，并设置 $d 为副本路径。以下命令会在该副本更新汇总文件。计算期间不能改动协议或源码。阶段内断点恢复使用相同 BY_OUT，直接重启中断的步骤，fit.py 仅跳过签名和索引一致的分组。生成新 ZIP 时 snapshot.py 拒绝覆盖同名归档。

~~~powershell
$env:BY_OUT="$root/S1Budget/rerun_$([guid]::NewGuid())/private"
function Invoke-BudgetStage([string]$scriptName,[string[]]$paramsList=@()){
  & $py "$d/$scriptName" @paramsList
  if($LASTEXITCODE){throw $scriptName}
}
Invoke-BudgetStage 'common_data.py'
Invoke-BudgetStage 'fit.py' @('dev')
Invoke-BudgetStage 'policy.py'
Invoke-BudgetStage 'fit.py' @('test')
Invoke-BudgetStage 'lock.py'
Invoke-BudgetStage 'score.py'
Invoke-BudgetStage 'sensitivity_check.py' @('mechanism','rank','time')
Invoke-BudgetStage 'controls.py'
Invoke-BudgetStage 'plot.py'
Invoke-BudgetStage 'snapshot.py' @('NEW')
~~~

score.py 读取旧 RSAY 外测预测，核对记录与固定名单后评分。sensitivity_check.py 与 controls.py 只作事后诊断。按阶段检查 decisions.csv、locked.json、metrics.csv、paired_intervals.csv。fold=0 为五折逐条合并，fold=1 至 5 为各折。historical 是原 RF，RF 是训练内调参版本，ens 是本轮估值，highAP 和 lowAP 是各自独立的排序分数。筛选指标按每折名额计算，汇总 AP 用合并分数计算。cost.csv 的 gain 对照为 site0mean，正值表示误差降低。时间日志与 ZIP 字节可随机器和时间戳变化。

保持已有实验只读。任何后续研究另建分支，先冻结协议，再按阶段提交代码、汇总和恢复说明，推送并读回提交与文件树。私有归档应单独校验。未得到授权前不得迁移至外部存储。
