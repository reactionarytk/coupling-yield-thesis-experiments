# LB3 恢复
从 benchmark_v2 工作目录执行，v3 为 0e48138 派生工作树，gnan 和 bert 是作者仓库，使用 rdkitlearning。设置 PYTHONPATH 为本实验目录，先运行 audit.py。private/lb3 和 backup/lb3 在 Git 之外。公开包需要基准提交，使用 bundle 的 HEAD 恢复，或将补丁应用到基准，勿覆盖独立历史分支。


LB3 P0　GPU、历史检查点及十份划分核验通过。保留 Windows 分叉。
从 benchmark_v2 运行 perera.py 重推断十折，fit_gnan.py 0 1 首轮存档，fit_gnan.py 0 从最新完整轮续跑至 500。首次拟合结束后按序替换编号 1 至 9。不要同时启动同一编号。每个独立训练需要 15500 次更新。snapshot.py 接收归档名和 private/lb3 相对模式。


LB3 P1replay　GNAN 十份作者权重重推断 MAE 5.96255，独立训练首折从断点恢复。
在 benchmark_v2 下激活 rdkitlearning 后，以实验目录为 PYTHONPATH。保留已有授权源文件和私有目录。以下命令仅复算本次已完成范围，使用独立副本以保留原输出。

    python v3/experiments/suzuki1/literature_reproduction_v3/bert_replay.py 1
    python v3/experiments/suzuki1/literature_reproduction_v3/coverage.py
    python v3/experiments/suzuki1/literature_reproduction_v3/summarize.py

恢复时以 recovery_manifest.json 对照 replay、stop30、audit2 的私有归档 SHA-256 和成员哈希，按成员相对路径恢复到独立 benchmark_v2。训练需在获准环境下恢复，先核对 fresh_0.pt 的 930 次更新。公开包不含私有数据。远端状态以 backup/lb3/P1audit.json 为准。


LB3 P1audit　十份GNAN权重和一份普通BERT复算，独立训练停于30轮，已保存结构覆盖诊断。增强版和正式预算对照待完成。
