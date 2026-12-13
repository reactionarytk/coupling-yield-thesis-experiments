# 复现差异

[原文表 1](https://doi.org/10.1088/2632-2153/addfaa) 的 5.962 是 GNAN 十次随机划分平均值。原始作者代码 [070fc45](https://github.com/seokhokang/interpretable_yield_prediction/tree/070fc4540999265f389ee9c08ae21c5a32057e09) 过滤恒定钯催化剂，保留五个组分和目标产物。直接加载作者 49/10 维图、64 维三步 MPNN、Set2Set、1024 维图读出、512 维预测头。推断调用作者 inference。编码器无 dropout 或批归一化，按独立分子一次编码再索引，随机性仍在预测头。每个划分对前 12 条比较原模型和索引合批前向、梯度；初次对所有输出使用绝对 0.0001 阈值失败（第一组 0.000232），随后改为原始双输出最大差 <0.005、点产率最大差 <0.01 百分点、梯度相对差 <0.001。属事后数值核查，见 encoder_parity.json。

新训练从本机固定 SHA 的 model.training 载入优化循环，向量化逐行方差惩罚，保留作者系数、裁剪、AdamW、预热和余弦计划。为避免读测试集，不运行原脚本每十轮的测试监控。第 500 轮结束才计算测试性能。与上游可能有浮点及随机轨迹差异。

[YieldBERT 代码](https://github.com/rxn4chemistry/rxn_yields/tree/d9e6b87ce1b881978490d68bfc00021e3b48127a) 的 Suzuki 脚本普通预训练迁移和调参分支均为 15 轮、批量 16、长度 300，拟合集样本标准差。增强脚本直接针对 Buchwald–Hartwig。[Kwon 等表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8750748/) 的 Suzuki-DA 为 6.598 ± 0.270，使用随机化和测试时增强，尚未确认完全对应的 Suzuki 参数组合。后续适配结果须单列。
