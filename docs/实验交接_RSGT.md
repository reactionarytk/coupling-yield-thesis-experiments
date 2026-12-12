# RSGT-Yield 独立研究进度
research/suzuki1-rsgt-yield-v1。使用新增阶段私有快照恢复，不覆盖三个冻结分支。

- RSGT P0 · 核验历史三池及坐标，重建 4269 条可验证结构编辑并冻结训练配置。前序 57738aa。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P1 · 真实图工程测试通过，原子重编号误差小于百万分之一，完成共享编码与注意力。前序 599800c。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P2 · 开发内四折 M4 比 M3 改善 0.721 但落后 RF 1.521，冻结原配置并保留第一优先级消融。前序 1d11e6d。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P3a · 主种子两模型各 15 折完成，骨架 M4 15.847，RF 14.209，继续冻结种子及消融。前序 9b7466b。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P3b · 第二种子完成 15 折，含硼方向相对二维模型的差值改变符号，按计划继续。前序 1254dd9。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P3c · 三种子共 90 个外层模型已完成，核对 4269 条目标结构对应，保存主种子配对区间。前序 40d073b。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P4 · 扩展树对照与 3000 次分组配对评价完成，恢复 98 份图模型及 30 份树模型，预测完全一致。前序 20ad39c。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

- RSGT P5 · 完成 60 个模块消融，12 项 MAE 增量区间均跨零，8 份归档及 188 个模型通过恢复测试。前序 ba7b20d。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。

## 最终验收

P5 远端提交 79fe11caffc45e76bfdad1190e7510fe0c621c79。8 包共 4,736 项，授权私有索引为 RSGT_Recovery_Manifest.json，索引 SHA-256 为 8b94731f80d9e1e04a7f54d0459a843fce1094cb1cf169e66a7a9de8aabb4c4f。逐条记录、结构和权重不公开。重放先看 [README](../experiments/suzuki1/rsgt_yield_v1/README.md)，结果见 [报告](../experiments/suzuki1/rsgt_yield_v1/REPORT.md)。不再扩大 v1，第二优先级未触发。保留 v1 为负结果及可复用的结构输入核验。

- RSGT 验收 · 报告、八张图及复现说明完成，主任务未超过 RF，停止扩展 v1，保留固定候选相对二维对照的局部收益。前序 79fe11c。恢复见 experiments/suzuki1/rsgt_yield_v1/README.md。
