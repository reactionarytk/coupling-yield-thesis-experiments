# Suzuki1 RSGT-Yield v1

以 57738aa 为基准，读取经核验的 RSAY 与第三章私有归档，见 ../rsay_v1/README.md 和 ../scay_v1/README.md。沿用其中环境变量，RSG 指向独立的仓库外私有目录。用 CPU 版 PyTorch 2.6.0 与原生张量实现，不依赖 DGL。设 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 为 1。PYTHONPATH 包含仓库 scripts、experiments/suzuki1/rsay_v1 以及原 RSAY 依赖。禁用 python -O。

P0 运行 python geometry.py 和 python prepare_graphs.py。已有 xyz 文件跳过。禁止对非本人可信来源使用 pickle。沿用 RSAY 已归档的拟合折角色及模板，逐折验证训练与查询记录。只在给定目标物与重建图完全匹配时使用对应信息，允许同一目标的对称原子保留未映射状态。结构回退保留全体预测记录。

P1 运行 python tensors.py 和 python engineering.py。检查点写到 RSG/runs，临时 .part 每四轮原子替换，最后将权重、优化器、调度器、随机状态、历史和预测写入 .pt。恢复时加载相同签名的中间状态或跳过已完成项。

P2 运行 WORKERS=8 python experiment.py dev 和 python development.py。仅第一个骨架折开发集四折，同折 SCAY 原 RF 与 RSAY 150 树 XGB。未达追加位点扰动门槛，冻结配置不调整。P3 分别执行 python experiment.py seed524、seed525、seed526，每个命令使用相同脚本名。P5 运行 python experiment.py ablate。每次重跑仅续训未完成的同配置任务。禁止以不同源代码版本复用目录。

主种子完成后运行 python summarize.py 1。完成全部种子及消融后运行 python trees.py 和 python summarize.py 3 abl tree。RFplus 与 XGBplus 在既有共同输入上追加分子内节点、边、径向基的均值及标准差，以及仅在中心双重核验通过时可用的局部汇总。它们属于额外信息对照，不等价于原子级图输入。早期试跑的树模型未完全屏蔽重建失败记录的中心电荷，在计算评价前已隔离，使用 extra 目录的修正版。

P3 三种子均完成。P4 运行 python intervals.py，重抽样针对主种子与固定对照，筛选按回归点预测重排。python independent.py 不使用归档映射编号，通过输入图切割独立核查已经启用的中心对应。训练诊断采用真实条件执行工程测试。跨种子标准差采用样本标准差，均值没有集成。

## 验收与回放

详情见 [报告](REPORT.md) 和 [模型维度](architecture.md)。原环境 Linux Python 3.12，按 ../rsay_v1/README.md 的固定版本安装依赖，另需 torch 2.6.0+cpu、joblib 1.6.0，绘图需要 Graphviz、Noto Sans CJK。工作目录为本目录。只读取可信的本人归档。REPO、TOP 分别是仓库绝对路径和仓库外私有工作区。先恢复上游结构数据、RSAY 私有包和 SCAY 的 P0dev 包。SCAY 指向含 base 子目录的恢复根，RSAY 指向含 p0 至 p5 的恢复根。RSGT 的 8 个压缩包从个人恢复清单定位，放入 TOP/private/rsgt_read。无需重新计算量化或训练。

    set -eu
    umask 077
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$REPO/scripts:$REPO/experiments/suzuki1/rsay_v1:${PYTHONPATH:-}"
    export RSG="$TOP/private/rsgt_restore/private/rsgt"
    for s in P0 P1 P2 P3_524 P3_525 P3_526 trees P5
    do
        python "$REPO/scripts/backup_private_experiment.py" restore --root "$TOP/private/rsgt_restore" --archive "$TOP/private/rsgt_read/RSGT_${s}.tar.gz"
    done
    python restore.py index
    python restore.py dev seed524 seed525 seed526
    python restore.py extra
    python restore.py ablate
    python summarize.py 3 abl tree
    python intervals.py abl tree
    python plot_results.py
    python acceptance.py

对照 git diff 检查重放差异。中断续训应当指向原始的 RSG 工作目录，已完成训练项按文件名跳过。在读取结果时再核对所有折和模型签名。独立复算应使用空目录，防止同名旧权重干扰。补充实验请新建版本并单独冻结协议。

每个外折的测试记录及逐条估值只在私有 .pt、.joblib 和上游 RSAY 预测中保存，可根据固定排序、索引和每折预算重建选择名单。公开汇总中 seed=0 为历史或树模型标记，实际树种子由拟合代码确定，模型重放表另记。
