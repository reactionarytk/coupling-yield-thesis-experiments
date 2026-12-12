# Suzuki1 文献对照 LB2
本地分支以 RSGT 86a6f20 为基准。所有命令从含 repo、author_gnan、private 的工作区执行。设 X 为 repo/experiments/suzuki1/literature_benchmark_gnn_v2，RSAY 指向本人归档 rsay，suzuki1 为其同级目录。仅加载本人已核验的归档。按 data.py、restore_audit.py、gn.py 15 的顺序运行。为作者源码附加其 070fc45 Git API 递归 tree.json 以核对内容。正式评估在全部折及数据核验完成后进行，未完成折不得用于统计外层结果。校正池隔离。
P0 冻结协议，核对数据及全部划分。GNAN 首折开发训练已启动。凭据预检失败，使用本地增量包。
P1 归档并核对两个作者实现及预训练参数。旧 GNAN 仅为 C 级。新实验独立保存开发组检查点。
P2a GNAN 完成首个外层折，四组开发与独立测试分开。早停与容量实验、Y1 和精简模型继续运行。
P3pilot 完成首次开发组八项容量对照和检查点读回。GNAN 骨架前两折可配对，仍不足五折。详见 historical_audit.md。
