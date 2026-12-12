# SCAY-v1 实验交接

分支 research/suzuki1-scay-v1。已完成 P0 至 P5 和配对统计。基于开发门槛停止追加校正器，保留全部回退和负结果。下一次从授权的 SCAY_Recovery_Manifest.json 及 [回放说明](../experiments/suzuki1/scay_v1/README.md) 加载，先验 7 包与 432 份文件。未经新数据及协议，不在原测试集重选参数。[报告](../experiments/suzuki1/scay_v1/REPORT.md)


- SCAY freeze · 冻结原 RF 选单和 F2 主估值器，下一阶段核对三池预测。前序 d92c615。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P0 · 核对 105 组命中并复现固定名单 MAE，已补足校正池和 60 份开发折外预测。前序 17b9115。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P1 · 候选状态初筛通过 F2 十五折和 RF 十四折，保留未通过折回退，下一步冻结各预算名单。前序 e11ce24。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P2 · 固定七种筛选器三档预算的独立名单，下一阶段拟合强基线。前序 05f7afb。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P3 · 五个估值器的 C0 至 C4 校正已锁定，开始严格分组二级验证。前序 d48ace7。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P4 · 锁定自适应策略，30 份决策中仅含硼未见 F2 两折通过，限这两折进行 P5。前序 b2b1a3a。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY P5 · 已冻结全部外层估值，仅含硼未见第二和第五折开展匹配位点消融。前序 1513f43。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY evaluation · 完成 3000 次组配对重抽样，RF 简单校正降低 MAE，主任务未选入自适应方法。前序 9027474。恢复见 experiments/suzuki1/scay_v1/README.md。

- SCAY acceptance · 已读回 7 份私有归档并逐文件核验，重放 1890 份名单与 2001 组估值，未见自适应策略稳定增益，停止扩展。前序 fab1ebf。恢复见 experiments/suzuki1/scay_v1/README.md。
