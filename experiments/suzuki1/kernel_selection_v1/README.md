# Suzuki1 特征筛选与核岭预测的一致性检验

主检验为条件组合未见下 E0 与 E6 的配对 MAE 差。协议与数据核查见 [protocol.json](protocol.json) 和 [audit.json](audit.json)。使用指定目标产物和事先给定的条件。上游实验见 [联合核对照](../mkl_feasibility_v1/REPORT.md)。

## 复算顺序

使用 PyTorch 2.6.0、CUDA 11.8 和上游相同的 Python 科学计算环境。在具有许可的实验环境中按以下次序运行，保留源文件 LF 字节。原始样本无法随代码发布。

1. prepare.py 构造每条记录的三个视图。reference.py 0 1 计算原 Ridge 和 RF 对照。
2. train.py 在开发集内选择。分组划分、门槛、混合系数和比较方向见协议。检查全部 30 折的选择均已冻结，再运行 test.py。模型接收同一份已划分输入。
3. score.py 汇总每折和合并误差。verify.py 复核开发误差，verify.py --outer 复核外层预测。analysis.py 检验对照方向与选择规则。graph.py 仅需 paired.csv 即可重新绘制配对图。
4. 在不同设备上重新实验时另存计算结果。开发期单精度核矩阵经残差修正，外层用双精度重拟合。极窄带宽与单属性改为直接计算坐标平方差，此修正发生在第一次测试推理前，所有开发折均已按同一实现运行。

## 指标

- selection 的 selection 列按加入顺序记录属性、交互形式和本步混合系数。width 为数值项数加指纹块数。
- diagnostics 汇总第一轮候选。passes、fails_gain 与 fails_mask 合计为五。first 为首轮入选次数。
- paired 的 gain 为参照减目标。随机对照按十次各自的绝对损失取平均。带 active 的行仅统计确实能替换数值项的折。
- site 中的正确、近错、远错共享同一项的可用性掩码。physics 的 removal_cost 为删除一项后重新拟合的误差增量。
