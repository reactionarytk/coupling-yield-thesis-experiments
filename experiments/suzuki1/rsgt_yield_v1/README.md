# Suzuki1 RSGT-Yield v1

以 57738aa 为基准，读取经核验的 RSAY 与第三章私有归档，见 ../rsay_v1/README.md 和 ../scay_v1/README.md。沿用其中环境变量，RSG 指向独立的仓库外私有目录。用 CPU 版 PyTorch 2.6.0 与原生张量实现，不依赖 DGL。设 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 为 1。PYTHONPATH 包含仓库 scripts、experiments/suzuki1/rsay_v1 以及原 RSAY 依赖。禁用 python -O。

P0 运行 python geometry.py 和 python prepare_graphs.py。已有 xyz 文件跳过。禁止对非本人可信来源使用 pickle。沿用 RSAY 已归档的拟合折角色及模板，逐折验证训练与查询记录。只在给定目标物与重建图完全匹配时使用对应信息，允许同一目标的对称原子保留未映射状态。结构回退保留全体预测记录。

P1 运行 python tensors.py 和 python engineering.py。检查点写到 RSG/runs，临时 .part 每四轮原子替换，最后将权重、优化器、调度器、随机状态、历史和预测写入 .pt。恢复时加载相同签名的中间状态或跳过已完成项。

P2 运行 WORKERS=8 python experiment.py dev 和 python development.py。仅第一个骨架折开发集四折，同折 SCAY 原 RF 与 RSAY 150 树 XGB。未达追加位点扰动门槛，冻结配置不调整。P3 分别执行 python experiment.py seed524、seed525、seed526，每个命令使用相同脚本名。P5 运行 python experiment.py ablate。每次重跑仅续训未完成的同配置任务。禁止以不同源代码版本复用目录。

主种子完成后运行 python summarize.py 1。完成全部种子及消融后运行 python trees.py 和 python summarize.py 3 abl tree。RFplus 与 XGBplus 在既有共同输入上追加分子内节点、边、径向基的均值及标准差，以及仅在中心双重核验通过时可用的局部汇总。它们属于额外信息对照，不等价于原子级图输入。早期试跑的树模型未完全屏蔽重建失败记录的中心电荷，在计算评价前已隔离，使用 extra 目录的修正版。

P3 三种子均完成。P4 运行 python intervals.py，重抽样针对主种子与固定对照，筛选按回归点预测重排。python independent.py 不使用归档映射编号，通过输入图切割独立核查已经启用的中心对应。训练诊断采用真实条件执行工程测试。跨种子标准差采用样本标准差，均值没有集成。
