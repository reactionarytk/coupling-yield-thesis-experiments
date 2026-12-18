# ST1 · Suzuki1 来源审计与跨条件预测

[结果与讨论](REPORT.md) · [主协议](protocol.json) · [补充说明](supplement.json) · [逐折划分哈希](splits.json) · [恢复记录](verification.json)

该目录属于独立分支 research/suzuki1-source-transfer-v1，以 9cd643e 为基线。附带公开汇总，不包含 Reaxys 行、反应编号、结构及模型逐条输出。请勿通过公开议题发送这些材料。只在授权的历史环境打开受信任的本地文件。本次没有新增量化计算、外部大模型调用或付费 API。没有改动正式论文。

## 数据和运行环境

在 Windows 524 工作区运行。历史数据位置和 BY 复现环境见 [上轮说明](../budget_yield_v1/README.md)。需要 Python 3.9.21、RDKit 2023.09.6、scikit-learn 1.6.1、NumPy 1.26.4、SciPy 1.13.1、pandas 2.2.3、openpyxl、matplotlib、threadpoolctl、xgboost。历史模块读入既有缓存，ST1 不在模型中使用新的量化字段。绝对路径和查询参数均不写入公开输出。

- PG_SOURCE 提供授权两个输入文件、RSAY 的输入表、相似度矩阵及 P5 折外归档。
- PG_OUT、BY_OUT 分别提供既有配对几何模块依赖和前次的冻结预测。
- ST_OUT 为新的私有工作目录，不得置于仓库内。归档另存于其父目录的 backup。主要研究结果可用 private_P2.zip 还原。每个 dev 文件含四折预估和选择信息，每个 out 文件含独立校正和外测预测。原模型只保存可重复生成所需的输入指纹、参数、索引及预测，未序列化树或求解器。历史输入另行保管。
- BEKER_LIST 是 [作者公开的抽取编号清单](https://github.com/rmrmg/SuzukiConditions/blob/master/dataPreparation/SuzukiCouplingReactionRXID.txt)的原始字节。SHA-256 与 Git blob 见 [编号对照](id_intersection.json)。用它作本地交集核验，未上传私有清单。文件说明见 [原仓说明](https://github.com/rmrmg/SuzukiConditions/blob/master/dataPreparation/readme.md)。
- LB3 提供文献模型已落盘的外层预测，研究结论仅覆盖文件可核验的测试折。代码不推断缺失折或未完成模型。

## 只读恢复

在 524 根目录运行以下 PowerShell 命令。使用完整仓库，以便导入相邻实验模块。不要禁用 Python assert。

~~~powershell
$root=(Get-Location).Path
$py='D:\Anaconda\envs\rdkitlearning\python.exe'
$d="$root/S1Source/public/experiments/suzuki1/source_transfer_v1"
$env:PG_SOURCE="$root/RSAY_resume/private"
$env:PG_OUT="$root/S1Pair17/private"
$env:BY_OUT="$root/S1Budget/private"
$env:ST_OUT="$root/S1Source/private"
$env:BEKER_LIST="$root/S1Source/Beker_public.txt"
$env:LB3="$root/benchmark_v2/private/lb3"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
& $py "$d/verify.py" "S1Source/backup/private_P2.zip"
if($LASTEXITCODE){throw 'verification failed'}
~~~

该测试从归档内存读回全部 60 个数据成员，重新按开发预测选择 30 组权重，核对六套折外 MAE、RMSE、R² 及估值排序命中数，重拟合产物骨架第 1 折的 11 组核和四种组合输出。它需要授权的历史来源和矩阵。私有第二副本在 03_数据与结果/S1Source_private_20261218，同一磁盘，不能防范整盘故障。

## 完整重跑

在**独立可写副本**中设置 $d 和全新的 ST_OUT，保留上述依赖。程序会写入该副本的汇总表。不要在原实验目录覆盖数据。训练支持中断恢复，在同一份源码、同一组输入和签名下可重启。并行时可将 dev 0 1 改为两个独立进程 dev 0 2 和 dev 1 2，均完成后再 seal。out 步骤同理。不同机器上的计算耗时或二进制存档哈希可能变化。

~~~powershell
$env:ST_OUT="$root/ST_new_$([guid]::NewGuid())/private"
function Invoke-SourceStudy([string]$script,[string[]]$options=@()){
  & $py "$d/$script" @options
  if($LASTEXITCODE){throw $script}
}
Invoke-SourceStudy 'audit.py'
Invoke-SourceStudy 'id_check.py'
Invoke-SourceStudy 'train.py' @('check')
Invoke-SourceStudy 'train.py' @('dev','0','1')
Invoke-SourceStudy 'train.py' @('seal')
Invoke-SourceStudy 'train.py' @('out','0','1')
Invoke-SourceStudy 'freeze.py'
Invoke-SourceStudy 'snapshot.py' @('new')
Invoke-SourceStudy 'assessment.py' @('test','matched')
Invoke-SourceStudy 'diagnostic.py'
Invoke-SourceStudy 'plot.py'
~~~

没有文献归档时只运行 assessment.py test，不能据此填充 matched.csv。P4 附加诊断另存 private_P4.zip，包含与 P2 相同的 60 个成员和另外 30 个机制文件。若需复算，在上面步骤后依次运行 term.py 0、term.py 1、term.py report，并另用 snapshot.py 保存新阶段。主表使用测试折评分前固定的决策，freeze.py 在产生 out 文件后、assessment.py 评分前计算快照哈希。单次重跑产生新批次，不要替换已提交的 receipt_P2.json 或 verification.json。图表只读汇总。

## 交接

汇总表中 fold=0 表示合并五折逐条预测。paired.csv 的正向差值按误差降低或 R² 增加计算。风险覆盖与候选筛选在各自的测试折重新排序。分组区间没有包含训练重采样和多重比较修正。历史三种结构划分为主要比较对象，随机、连续块和条件组合分组均为诊断。缺少真实文献和专利家族键，应在有来源键后以独立分支做进一步验证。继续研究时每阶段保持代码和公开指标提交、核验远端 SHA，另存并实测私有快照。
