# Suzuki1 特征筛选与核岭预测的一致性检验

以条件组合未见的 E0 减 E6 为唯一主比较。见 [协议](protocol.json) 和 [输入检查](audit.json)。在 [原联合核实验](../mkl_feasibility_v1/REPORT.md) 独立归档后，另开本研究。原实验的权重学习停止规则与结论均保留。

## 执行顺序

保留 Git 原始 LF 字节。使用上游 [TD2](../transfer_decision_v2/README.md) 的原始依赖、PyTorch 2.6.0 CUDA 11.8、CPU 线程限一。按原实验设置 PG_SOURCE、PG_OUT、BY_OUT、ST_OUT、AUDIT_FILE、TR_ROOT、TD_OUT 以及 MKL_RUN，后者为 mkl_feasibility_v1 私有结果目录。配置 SUZUKI1_INPUT_DIR 与 SUZUKI1_OUTPUT_DIR 为 PG_SOURCE/suzuki1 下的 input 与 work。KS_RUN 为仓库外新建的私有目录。需要有权访问 RSAY 行级归档、xTB 缓存及其对应的历史检查点。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$exp='experiments/suzuki1/kernel_selection_v1'
python -B -u "$exp/prepare.py"
python -B -u "$exp/reference.py" 0 1
python -B -u "$exp/train.py"
python -B -u "$exp/test.py"
python -B -u "$exp/score.py"
```

恢复时若已有通过 SHA 校验的 views.npz，跳过 prepare。reference 可用三个进程分别运行 0 3、1 3、2 3。train 逐折等待相应参照，重跑时核查签名并跳过已完成折。全部 30 折锁定后才可运行 test。历史归档以本次实际脚本、配置、输入与锁文件的字节为准。在其他硬件上从头重建需保留原件，在独立副本另存新锁，允许浮点与序列化差别。不得公开私有目录。

## 额外的归因检查

以下项目在测试推理前确定，只作探索。E4 与 E6 各保留同路径的掩码对照，移除一个已选核后重新拟合，仍按原路径顺序递推。E4 另取十次等数量随机单项，沿用 E8 的损失平均规则，种子加 100。E4 补做同规则的位点错移。随机对照报告适用折和全部折回退结果，只有存在数值项时才会替换，掩码对照对局部指纹仅保留可用性。E7 从不以其他侧移动代替被检验侧。

开发阶段出现过一次单精度距离运算引起的非有限解。保留失败记录，全部折采用统一修正，单变量或极小带宽时直接累加坐标平方差。无测试集结果参与处理。最终以双精度重新拟合，并用 CPU Cholesky 核对 E0、E4、E6。归档元数据存在 9 条差异，统一采用与预测语料相同的 RSAY 记录级端点，未使用训练外角色原型。
