# SCAY-v1 · Suzuki1 选择后估值
以 d92c615 为起点，维持 RSAY 原三池、角色来源和指定目标场景。只保存汇总结果。完整预测、模型与记录索引位于仓库外。恢复先参照 ../rsay_v1/README.md。见 protocol.json 的锁定规则。未修改正式论文。

## P0 恢复
使用 Linux 和 RSAY 验收环境。设置 TOP 为工作目录，SCAY 为单独私有目录。RSAY、SUZUKI1_INPUT_DIR、SUZUKI1_OUTPUT_DIR 按原恢复协议设置。SIM_DIR 指向原始结构相似度缓存 scratch，缺失时可在 RSAY 目录运行 python -c 'import structures as s; s.init()' 重建。输入需来自已核验的本人归档。将 ../rsay_v1、仓库 scripts 和运行环境加入 PYTHONPATH。

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=6
    python scay.py
    python infer.py cal
    python infer.py dev
    python verify.py

cal 仅以各开发库推断独立池。原有训练和测试校验采用原始 RSAY 归档。开发验证的辅助 target 用该验证池之外的内层拟合预测确定附加权重，属于诊断近似。外层与独立池始终使用原冻结 target。原有调参 RF 两个固定候选都有开发预测，合并四折选择的胜出配置不属于严格折外预测，不用于残差学习。新生成原 RF 与分类器开发预测，未重训外层基础模型。

## P1
运行 python diagnose.py。各开发验证池独立排序。每个估值器在五个预定状态的中位点分别划分，高组残差中位数减低组中位数。triggers.csv 列 0–4 按协议顺序。仅决定是否可进行后续训练内验证，不作为有效性证据。开发池有重复记录，不跨外折推断显著性。独立校正和测试池偏差在全部决策锁定后生成。

## P2
运行 python screen.py。开发、独立校正和测试三个池按七种选择器、三种预算分别保存名单。池内并列完全沿用 RSAY。开发结果仅用于描述，外层汇总在锁定后调用 screen.final。

## P3
运行 python baseline.py。锁定的简单校正对所有五个估值器和五个 10% 选择器逐折拟合。C4 的两个分段以全池百分位 0.95 为界。候选偏移先作用于原始预测，统一截断。开发诊断中的偏移为描述统计。最终校正参数仅私有存储，独立池标签不进入开发决策。所有外层成绩在冻结后汇总。

## P4

    python -c 'from scay import *; parallel(rf_dev,[t for t in archived(setup()) if t[1]>4])'
    python proxy.py
    python adaptive.py

每个开发验证组有一个完全不含该组的候选残差库。该库再分两半，分别在一半拟合、为另一半预测。RF 和 QRF 的设定保持不变。为避免原 RSAY 半分检索选择使用另一半的产率，二级训练库的 F2 代理以固定离去优先、L0 权重 0.4、K=20 重取近邻。其门控仅在该半拟合集内部的四分之一分组留出上学习，该留出的专家、角色原型和模板只用另外四分之三。此代理不用于外层预测。实际开发验证池的专家和门控仍为 RSAY 严格交叉拟合版本。

二级库约 222 条候选，两个半池分别取前 10%。开发验证时用该库模拟中位数偏移，外层部署时用四份开发折外候选拟合形状，独立校正池候选仅确定最后的偏移。两个阶段的训练规模不同，开发代理分数不能当作独立验证。A3_raw 只作消融，不参与模型选择。若未通过门槛则保留 C2。
