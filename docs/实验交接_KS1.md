

## 2026-12-27 KS1 P0

从 cefa61ff 新建 KS1。复核 4627 条记录，重建正、近错、远错三套视图，预设主比较为条件组合留出 E0 对 E6。见 experiments/suzuki1/kernel_selection_v1/protocol.json。恢复 KS_RUN 下的 views.npz 后运行 reference.py 0 1，禁止从测试集选择属性。


## 2026-12-27 KS1 P1a

P0 公开提交 1f222734ba07eac42e634fa73dd7c16070d30344 已读回。条件组合 5 折完成开发筛选，未评分。保留一次浮点距离失败并全部重跑。按 README 的 reference 及 train 继续，锁齐 30 折再预测。


## 2026-12-27 KS1 P1b

推理代码入口已修正，避免 train 模块与历史项目同名。P1a 公开提交 2e34b9b47597ff179830b28db67e9f6f9c277c5f 已核对。重复核对训练签名，CPU 用独立距离计算和线性求解抽查与复算。待 30 折定稿后运行 test.py、score.py、verify.py --outer。
