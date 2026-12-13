# LB3 恢复
从 benchmark_v2 工作目录执行，v3 为 0e48138 派生工作树，gnan 和 bert 是作者仓库，使用 rdkitlearning。设置 PYTHONPATH 为本实验目录，先运行 audit.py。private/lb3 和 backup/lb3 在 Git 之外。公开包需要基准提交，使用 bundle 的 HEAD 恢复，或将补丁应用到基准，勿覆盖独立历史分支。


LB3 P0　GPU、历史检查点及十份划分核验通过。保留 Windows 分叉。
