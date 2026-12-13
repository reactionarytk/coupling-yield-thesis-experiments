# Suzuki1 文献对照 LB2
本地分支以 RSGT 86a6f20 为基准。所有命令从含 repo、author_gnan、private 的工作区执行。设 X 为 repo/experiments/suzuki1/literature_benchmark_gnn_v2，RSAY 指向本人归档 rsay，suzuki1 为其同级目录。仅加载本人已核验的归档。按 data.py、restore_audit.py、gn.py 15 的顺序运行。为作者源码附加其 070fc45 Git API 递归 tree.json 以核对内容。正式评估在全部折及数据核验完成后进行，未完成折不得用于统计外层结果。校正池隔离。
P0 冻结协议，核对数据及全部划分。GNAN 首折开发训练已启动。凭据预检失败，使用本地增量包。
P1 归档并核对两个作者实现及预训练参数。旧 GNAN 仅为 C 级。新实验独立保存开发组检查点。
P2a GNAN 完成首个外层折，四组开发与独立测试分开。早停与容量实验、Y1 和精简模型继续运行。
P3pilot 完成首次开发组八项容量对照和检查点读回。GNAN 骨架前两折可配对，仍不足五折。详见 historical_audit.md。


## 断点恢复

使用本人的受限输入及可信模型文件。新进程均从 benchmark_v2 目录启动。环境参考 environment.json。RSAY 指向含 p0 和 p5 的目录。不要在已有训练进程仍写入时重启同一任务。以下命令按 PowerShell 编写，先激活 rdkitlearning。

```powershell
$exp='repo/experiments/suzuki1/literature_benchmark_gnn_v2'
$env:PYTHONUTF8='1'
$env:HF_HOME=(Resolve-Path private).Path
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:PYTHONPATH=(Resolve-Path $exp).Path
python $exp/data.py
python $exp/restore_audit.py
python $exp/yield_input.py
python $exp/gn_lowmem.py 15
python $exp/yield_train.py 1 1 Y0 Y1
python $exp/yield_train.py 15 0 Y0 Y1
python $exp/capacity.py 1
python $exp/instrument.py
python $exp/small.py 4
python $exp/control_test.py
python $exp/score.py outer
python $exp/paired_eval.py
python $exp/partial.py
python $exp/refresh.py
python $exp/receipts.py
```

GNAN 需支持 CUDA 的 DGL、作者源码和 tree.json。Yield-BERT 需 private/rxnfp 下的预训练目录与分词器、private/y_auth 下的作者增强工具。参阅 literature_reproduction_audit.md。原始代码和受限参数不随公开包分发。Y1 每轮保存完整优化器、调度器和随机状态。Y2 复用 Y1。迭代步数等于已完成轮数乘每轮批次数，中断的当前轮从上轮末尾重做。内层早停仅用于对应开发池，Y 系列固定 10 轮，不凭验证或测试上最有利的轮次改动结果。

小模型可在内存充足时用 bank_worker.py 4 独立计算第 4 组。该进程写入 private/bank4，只有完成时才发布到标准位置，并拒绝覆盖已有文件。未用此入口时只需 small.py 4。编号 F2 等在开发表与历史 RSAY 表分别解释。原始种子检查点与恢复版本均保存在 Git 目录外。

### 备份与验证

本地历史基底为 86a6f20b5f1666df7454233ad126121b9fe8601f。未取得远端读回 SHA 前，所有本次提交均按本地提交处理。公开发布包内含累积补丁、增量 Git bundle 和可直接阅读的公开文件。恢复需先获取历史基底。在干净副本上从 bundle 的 HEAD 建新分支或应用补丁，二者选一。restore_test.py 接受 backup/restore 下的文件名，验证下载的包及按基底应用补丁后的逐文件内容。

私有增量包位于工作区 backup，逐个包的成员和哈希保存在同名 JSON，并在压缩包内写入 manifest.json。先按 recovery_manifest.json 中顺序验证整体摘要，运行 archive.py verify 对应路径，再解到新的受限目录。勿覆盖运行中的检查点。先检查命令日志、文件时间及 training_status.csv，后者仅代表最后一次汇总时的状态。archive.py 仅在指定新的阶段名和要归档的文件模式时创建快照。训练进程不依赖 GitHub 可用性。

P45pilot 首个开发组的七项精简对照完成。原子注意力与等参数前馈已检查。GNAN 骨架三折。新增公开包恢复测试和六张图。


### 阶段监测

另开一个同环境的前台进程执行 `python $exp/milestones.py`。该进程每 90 秒检查一次已完成状态，独立于训练，不启动第二个训练实例，也不安装系统服务。监测进程中断可用相同命令重启。加 --once 只执行一轮。不要同时开两个监测进程。

启用前请确认代码已提交且当前分支正确。当首次完成一个文献协议、增强试验或四组对照时，生成公开汇总、增量 Git 归档和私有预测备份，并核对补丁与版本。分支写入失败记录在 backup 下的阶段状态文件。完整训练检查点留在 private。checkpoint_export.py 为完成的检查点另存可做推断的精简副本，路径为 private/finished，仅移除训练状态或重复权重。禁止用精简版恢复仍在优化的模型。归档恢复时优先保留最新完整检查点。只在独立的空目录验证恢复。

Check4 骨架前四折可比较。核验全部 4627 条记录的 3072 维 Morgan 输入。加入独立阶段监测、私有推断副本和便携报告生成。


### 额外条件信息口径

n2_protocol.json 是在部分 N0 记录已有结果后单列的探索性扩展。N0 与 N1 使用同一作者预算，只训练一次。N2 在 N0 的四个组分向量中加入共享的条件偏移，初始偏移为零。执行 `python $exp/n2.py`，只处理首个骨架开发池的四组。该实验不用于调整任何外层模型。N0 全部完成前优先分配显存给两种主文献模型。N2 未产出独立结果前不对其作任何性能判断。

独立阅读版使用 `python $exp/brief.py backup/LB2_report.html` 生成。图表内嵌在网页中，不含逐记录信息。
N2protocol 独立记录输入信息扩展的开发对照。N0 和 Y 的原定设置不变，N2 尚未评价。


LB2 N0fold5 N0 已完成前 5 个外层折，按协议分别统计，不跨方向合并。
G1stop G1 与 G0 在四个开发组的平均 MAE 分别为 15.180 和 15.089，仅两组改善。已不满足扩展门槛，停止 G2、G3 和 F6，继续其余对照。


LB2 Ypilot 已完成首个开发组的 Y0、Y1 和 Y2。开发指标不作为外层成绩。
Ycheck 发现 Y1 首个开发组预测标准差仅 0.0022。单独冻结分词、精度及未增强版失活率诊断，不更改文献主配置。


### 异常输出诊断

在 Y0 和 Y1 首个开发组均完成后，执行 `python $exp/yield_diagnostic.py`。Y0-D 只在第一开发组将 hidden_dropout_prob 调整为 0.1。保留同一批原始输入、训练划分、学习率及训练轮数，另存检查点到 private/Yprobe。原始适配与开发诊断分别报告。重组已获授权的 Y1 首开发组完整检查点时，把三个分包放在 backup/restore 下，运行 `python $exp/reassemble.py`。程序将比较每一段及全包的哈希并试解压验证。

YprobeAudit 确认验证组分词输入各不相同。全精度复核仍然输出近常数。保留原权重及未增强失活率对照独立目录。

### 云端交接

公开恢复基准为 a721e0630fcca5e72042375af2ab50d5681f57f2。按其中的 README 恢复 15 组划分和 RSGT。将 snapshot3、N0fold5 和 G1stop 的受限归档在独立目录恢复至 private/finished。未取得 Windows 最新训练目录，云端没有覆盖本机文件。以 CPU、Python 3.12、PyTorch 2.6.0、RDKit 2023.09.6 和 NumPy 1.26.4 验证旧预测。先运行 recover_prefix.py 校验两个受信分包并仅读取完成的开发预测，缺少的 23 个权重张量不能用于训练或推断。完整分包到齐后使用 reassemble.py。dropout_cpu.py 用独立目录重放失活率诊断，FP32 路径与本机的混合精度分开处理。

原汇总缺第二开发组 F5 和 F-FFN。对这两项分别运行 small.fit_small(small.plain(small.dataset('product_scaffold_1',2)), mode, 2)，沿用种子 524 和训练协议。随后执行 cloud_check.py check merge。该脚本按历史检查点签名及测试记录逐一验证，复算 3,000 次配对区间，保留原 26 组的完整汇总及曲线，只补入这两组结果。跨平台优化轨迹可能有差异。本地 Windows 训练日志显示第二组 F5 最佳误差约 15.339，完整权重未收到，统一补跑表使用 Linux 的 15.402。两者均保留，不以较优者替换。不要在只有部分归档时直接运行全量 score.py 覆盖汇总。


LB2 Cloud28　完成 28 组精简对照。骨架 GNAN 五折与 28 项配对结果已在云端独立复算。Y1 仅恢复首开发组预测，缺完整权重及优化器。

### CPU 续跑

在 lb2 上一级保留原 runtime、private/rsay_restore/private/rsay 与 private/rsgt。lb2 中使用 repo、private、backup、extra 和 author_gnan。需先还原 rxnfp-0.1.0 的分词器和 bert_pretrained 以及指定的作者增强源码，按 pretrained_manifest.json 核对 SHA-256。PyTorch 2.6.0 CPU、DGL 2.1.0、torchdata 0.7.1、Transformers 4.49.0、tokenizers 0.21.1。GraphBolt 扩展与 PyTorch 2.6 不匹配，本地非分布式 DGL 图不使用 GraphBolt。cpu_gnan.py 仅禁用该未调用的可选导入，保留标准 DGL 图算子并核对转换前后输出及梯度。

```bash
X=repo/experiments/suzuki1/literature_benchmark_gnn_v2
export PYTHONPATH="$PWD/$X:$PWD/../runtime:$PWD/extra"
export RSAY="$PWD/../private/rsay_restore/private/rsay"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
python -u "$X/dropout_cpu.py"
python -u "$X/control_cpu.py"
python -u "$X/cpu_gnan.py" 6 15
python "$X/cloud_rollup.py" transfer
python "$X/brief.py" backup/Suzuki1_LB2_progress.html
```

前三条训练命令彼此独立。仅在对应进程停止后用同一命令恢复，检查点保存在 private 的 Yprobe_cpu、Ycontrol_cpu、cpuN0。脚本按配置和划分摘要核对完成轮次，缺失的当前轮重新运行。两个文本模型只回放第一开发组，禁止将其当成全部外层成绩。CPU 路径替换设备、随机状态、签名及输出目录。GNAN 骨架记录沿用 Windows 结果，其他结构划分从第六折开始独立运行，不能从两台设备挑成绩更好的一版。


LB2 CPUReplay　已建立独立 CPU 重放和正式划分核验。首个开发组失活率对照、其他两种结构留出的 GNAN 正在训练，未完成项不报外层成绩。

### 同名单开发诊断

设置 SCAY 指向私有 scay 目录，默认 ../private/scay。保留其中的 base、oof 以及 private/rsgt/runs/dev、private/finished。执行 cloud_rollup.py 后运行 python "$X/dev_report.py"，最后运行 brief.py。matched_dev.py 对首组和四个开发组分别生成公开汇总，不读取外层测试产率调参。GNAN 首个开发组只有上一阶段汇总，缺少原预测时不填补固定名单指标。不同技术路线中的 F2、F4 采用不同命名空间，开发诊断中的 Morgan-MLP 对应精简模型 F2。各组均以点预测排序。


LB2 DevMatched　补全开发池同记录诊断。纯 Morgan 在固定 RF 名单上 MAE 为 9.131，普通动态融合为 8.865。七种精简架构均未达到三组竞争力扩展标准。

### CPU 末轮核验及报告重建

每条命令从 lb2 启动，沿用上方的环境变量。原始 Windows 设备和云端运行依赖分别见 environment.json 和 cpu_environment.json。私有压缩包须按 recovery_manifest.json 的 cloud_cpu 顺序在干净工作目录恢复，避免用早期文件覆盖后续结果。backup/restore 放独立读回的压缩包。若缺少同名侧车 JSON，可用 cloud_cpu 各条记录按 archive 字段把 .zip 后缀替换为 .json 后保存到 backup。完整依赖还包括原 RSAY、SCAY 和 RSGT 归档、经核查的作者代码、分词器和预训练权重。Y1_development_predictions_only.pt 只有用于复算的预测，不能代替训练检查点。

```bash
export SCAY="$PWD/../private/scay"
python "$X/restore_test.py" LB2_Cloud28_private.zip LB2_CPUstart_private.zip LB2_DevCPU_private.zip LB2_CPUResult_private.zip
python "$X/cpu_manifest.py"
python "$X/cpu_readback.py"
python "$X/cloud_rollup.py" transfer
python "$X/dev_report.py"
python "$X/cpu_release.py" backup/Suzuki1_LB2_CPU_rebuilt.html
```

按上述次序生成报告。文本模型必须在两组均完成第 10 轮后汇总。CPU 推断的数值容差是 0.001 个产率百分点。检查点包含参数、优化器、学习率调度器和随机状态。私有包恢复时须使用本人可信的原始归档。公开包不含逐条产率、入选名单、映射或模型参数。

若只有 Git 公开包，先在已有基准 86a6f20 的仓库从 bundle 的 HEAD 导入到新分支，或在同一基准上应用二进制补丁，二者任选其一。可直接阅读内层 public.zip 中的汇总和方法。远端分支只有在 SHA 读回一致后方可视为已上传。

本次 CPU 归档中的 DevCPU 保存低失活率末轮和含硼未见第一折第一验证组，CPUResult 保存高失活率末轮和第二验证组。两组 GNAN 分别在第 57 和 67 轮结束，尚缺第三、四组和整开发池重拟合。按上方命令从第六个外层划分恢复，已完成组通过签名验证后自动跳过。不得选择 Windows 与 CPU 中较好的结果。增强版只有首个开发组预测及汇总，缺完整末段时仍需按原协议从公开预训练参数启动正式外层训练。

云端环境没有 CUDA。当前每个 GNAN 完整检查点约 55 MB，文本模型末轮文件约 107 MB。完整迁移需为检查点和备份预留独立存储，分批读回核验，严禁将受限内容放入公开包。DevMatched 公共补丁已基于 86a6f20 验证，复原 93 个文件。该阶段及此后推送状态须通过远端 SHA 单独确认。


LB2 CPUResult　两组未增强 Y0 在 CPU 上完成 10 轮。低失活率使首组验证 MAE 从 16.346 降至 15.082，依然高于 RF。两个私有包已读回，两次各 740 条复算与保存值完全一致。含硼未见第一折已备份前两个 GNAN 验证组。尚无增强版完整外层结果。
