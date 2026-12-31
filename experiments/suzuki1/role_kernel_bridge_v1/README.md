# Suzuki1 第二章与第三章联合验证 RB1

[完整报告](REPORT.md) · [算法、证明与复杂度](proofs.md) · [预设协议](protocol.json) · [划分统计](partitions.csv) · [交接记录](../../../docs/实验交接_RB1.md)

只画图时，从本目录运行 `python graph.py`。只依赖标准库和公开的配对结果。完整计算要求具有相应许可的输入和可信历史缓存。未提交逐条反应、映射、原型参数、预测或训练权重。

## 数据准备与版本

使用 Python 3.9.21、NumPy 1.26.4、SciPy 1.13.1、scikit-learn 1.6.1、pandas 2.2.3、RDKit 2023.09.6、PyTorch 2.6.0 cu118 和 RTX 4070 Laptop。保留仓库的 LF 文本字节。旧缓存按源码散列和记录顺序核对，Windows 上建议使用禁用自动换行转换的独立检出目录。

从 [上游 TD2](../transfer_decision_v2/README.md)、[主语料与划分](../trusted_transfer_v1/REPORT.md) 恢复已有结果。各环境变量指向授权的私有文件夹，均在公开代码树之外。

|环境变量|已有内容或用途|
|---|---|
|PG_SOURCE|RSAY 归档的父目录，含 suzuki1 原始工程及 rsay 的 p0 输入、scratch 矩阵|
|SUZUKI1_INPUT_DIR / SUZUKI1_OUTPUT_DIR|PG_SOURCE 下 suzuki1 的 input 与 work|
|PG_OUT、BY_OUT、ST_OUT|依次为 paired_geometry_v1、budget_yield_v1、source_transfer_v1 已核验输出|
|AUDIT_FILE|identity_audit_v1 的逐条结构审查表|
|TR_ROOT、TD_OUT|trusted_transfer_v1 与 transfer_decision_v2 的私有折文件|
|MKL_RUN|mkl_feasibility_v1 工作路径。只引入其核函数及求解代码|
|BRIDGE_ROOT、IDENTITY_PRIVATE|指向本次专用输出目录。新复算用新目录，先建目录再运行|

BLAS、MKL、OMP 线程数均设为 1。不要加载来历不明的序列化文件。执行前先在授权本地核实旧归档哈希。公开哈希只用于对应版本核对，不能从汇总结果还原原始反应。

## 执行顺序

在本实验目录依次运行。下列命令按阶段分开，遇到断言失败先排查输入，不得跳过。

```sh
python -B base.py
python -B align.py
python -B kernels.py
python -B score.py 1
python -B test_bridge.py
python -B haywood.py 0 1
python -B haywood.py seal
python -B infer.py
python -B score.py 2
python -B verify.py
python -B analysis.py
python -B support.py
python -B graph.py
```

本次开发搜索并行为四个独立进程，分别运行 `haywood.py i 4`，i 为 0 至 3，全部完成后才执行 seal。与上面的单进程命令二选一。seal 要求 30 份完整清单，每折 2 个核、12 组参数、4 个内折。训练内使用逐条绝对误差合并选择，平局先取较小 C，再取较小 epsilon。全量 KRR 参数固定，不根据外层结果重新搜索。

## 恢复与核验

1. 将经过成员哈希核验的私有快照恢复到独立空目录。先比对 audit.json、lock.json、selection.json、validation.json 的哈希。原快照含 adapter 数据、30 份原型和路由、30 份 P1 预测、30 份搜索清单、30 份 P2 预测、30 份多输出权重与支持向量系数、30 份计时文件，共 211 个成员。
2. 原样恢复后可直接运行 verify.py，再运行两次 score.py、analysis.py 和 graph.py。核验必须使用同一版公开文件。按折续算时，align.py、kernels.py、haywood.py 和 infer.py 只接受与当前签名一致的已完成折。请勿在恢复目录中重跑 base.py 覆盖原有适配结果。
3. 从零拟合使用独立目录。新环境中的墙钟时间、浮点末位和由计时生成的哈希可以改变。应核对划分散列、选参、相同记录的预测差及合并指标。若已有折损坏，保留旧快照并在独立副本中重算对应折。
4. 复核脚本最初对稀疏矩阵使用 len 导致类型异常，修正为显式行数后完成全部核对。未因此修改训练代码、参数或结果。检查结果见 [独立复核](independent.json) 与 [顺序测试](bench.json)。

## 表格索引

- P0 见 [输入审计](audit.json) 与 [分池](partitions.csv)。
- P1 见 [路由统计](role_summary.csv)、[合并指标](role_metrics.csv)、[逐折结果](role_fold_metrics.csv)、[配对区间](role_paired.csv)、[交叉划分](role_by_support.csv)。实际交换的有效映射数看 prepared_reordered 列，endpoints_reordered 是查询总数。
- P2 见 [全部开发网格](train_grid.csv)、[冻结记录](selection.json)、[合并指标](metrics.csv)、[逐折结果](fold_metrics.csv)、[配对区间](paired.csv)、[交叉划分](by_support.csv)、[核诊断](diagnostics.csv)、[读出对照](ablation.csv) 与 [事后分解](support.csv)。
- 所有差值均为 ref 的 MAE 减 method 的 MAE。分层表 delta 是另一因素未见组的改善减已见组的改善。仅 primary=1 的三行按预设多重性解释。Bias 是预测减真实。
