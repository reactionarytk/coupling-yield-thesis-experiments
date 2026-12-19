# 复现与恢复

仅在获授权的 524 本机使用同一份 RSAY、配对几何与 ST1 归档，使用 RDKit 2023.09.6、NumPy、SciPy、openpyxl。配对几何模块校验受信任的 RSAY 快照。输入 SHA-256 见相邻 rsay_v1/data_audit.json。不得载入不可信的 pickle。IDENTITY_PRIVATE 必须在 Git 目录之外，复跑时用一个新的空目录，避免覆盖原复核表。

从 524 根目录运行 PowerShell。公开仓库工作树位于 S1Identity/public。必要时按本地目录修改路径。各脚本以非零状态退出时停止。

```powershell
$env:PG_SOURCE="$PWD/RSAY_resume/private"
$env:PG_OUT="$PWD/S1Pair17/private"
$env:ST_OUT="$PWD/S1Source/private"
$env:IDENTITY_PRIVATE="$PWD/S1Identity/replay_private"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONUTF8="1"
$d="S1Identity/public/experiments/suzuki1/identity_audit_v1"
foreach ($script in @("check.py","identity.py","review.py","summarize.py")) {
  & 'D:\Anaconda\envs\rdkitlearning\python.exe' "$d/$script"
  if ($LASTEXITCODE) { throw $script }
}
```

check.py 使用 9 项合成检查。identity.py 只读源文件并在私有目录生成 audit.csv。review.py 进一步生成 refined.csv。summarize.py 在私有目录生成 checked.csv、带原行号与归档候选编号的 Suzuki1_review.csv 以及本地 SVG 结构网页 Suzuki1_review.html，在脚本旁生成两份汇总 CSV。若工作簿匹配键不唯一则保留候选集合。逐条人工说明和图表补充保存在原私有包，公开版只自动生成结构与类别。

汇总对照中的 MAE 表示 ST1 以绝对误差选择的组合，RF 为历史对照。without_no_CB 暂不计算缺少可转移 C–B 的记录，without_review14 暂不计算五类优先复核项。single_connectivity 要求标准解析和单次拼接拓扑相容，single_stereo 进一步要求立体标注相容。各协议的分组为历史开发集是否出现相同编码条件，主表看 band=all。输出为评分快照，不用于重新选择样本或调参。

私有恢复入口在 524/S1Identity/backup/private_manifest.json，校验其中归档和成员哈希后解压到全新目录。当前快照已逐成员读回。私有包只含本次核查结果，重跑仍需要上述历史私有输入。禁止将私有目录、逐条注释、结构图、预测与原数据提交。
