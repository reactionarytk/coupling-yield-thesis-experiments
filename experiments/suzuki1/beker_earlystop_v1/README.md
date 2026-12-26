# Suzuki1 · Beker 网络验证集选轮

原论文与源代码的配置核对、指定输入、原30轮记录和Lin方法均见[父实验](../reaxys_bench_v1/README.md)。SE1只改变训练时长的确定方式。父实验没有可直接续训的Adam状态，按相同随机种子、初始化及洗牌重训，在同一轨迹保存30轮和内层选轮的参数。原固定轮次只用于复现与对照。

## 复算

沿用父实验的工作目录、Python解释器、单线程环境及全部环境变量。主环境为Python 3.9、RDKit 2023.09.6。模型环境为TensorFlow CPU 2.8.4、Keras 2.8.0及NumPy 1.22.4。不要将其他环境的依赖目录加入TF搜索路径。新目录独立于S1Lit25。

~~~powershell
$env:STOP_OUT="$PWD/S1Stop26/private"
$x="S1Stop26/public/experiments/suzuki1/beker_earlystop_v1"
& $mainpy "$x/prepare_stop.py"
& $tf "$x/launch.py" 8
& $mainpy "$x/score.py" Final
& $tf "$x/snapshot.py" Final
& $mainpy "$x/diagnose.py"
& $mainpy "$x/curve.py"
& $mainpy "$x/restore.py"
& $mainpy "$x/report_stop.py"
~~~

复用父实验的数据与特征、part_*.npz、网络检查点、bank_*.npz、TD2的dec_*.npz及作者regressor.py。prepare_stop核对父实验训练集、测试集、校准池以及内折的成员身份。B80对应作者式本地编号顺序五折，单独列示。所有任务仅向私有位置保存逐条结果、权重、开发曲线及校验文件。无需重新跑量化、森林或指纹基线。

launch在Windows上调度独立任务，按输出文件跳过已完成的外折，已完成的内折也可复用。另可在启动时并行运行tail.py，倒序处理末64个任务，使用不同临时目录。遇到500轮仍未达到停止条件时暂停人工检查。不要在旧缓存目录中更改协议。snapshot留存独立私有压缩包，逐项解压校验，在临时目录重新载入模型权重并核对推断。已存在的同名归档只做复验。归档恢复时把private放回STOP_OUT，将parent下的private和refs对应到原BENCH及其相邻目录；复算对照还需父实验已验证的Final归档与TD2。

## 文件说明

- protocol.json 与 audit.json 记录预设比较、数据和划分签名。均为外层评价前冻结。
- epochs.csv 每行对应独立模型和外折。best为四折合并验证MAE最低点，stopped是首个满足停止条件的轮次。refit_epochs包含为复验30轮而在同一轨迹补跑的轮次。max_abs_old30是重新计算与历史30轮预测的最大绝对差。
- dev_curves.csv 对外层折内验证曲线取均值与总体标准差，仅用于展示，不能据此统一选轮。fold_metrics.csv 逐折列出选轮、同次30轮及原30轮的测试结果。
- metrics.csv 合并互斥的测试记录。正偏差表示高估。高产为实际产率至少80%，前10%逐折向上取整，按预测值降序、编号破同分。固定名单指标使用原RF选出的所有反应。
- paired.csv 给出同一批测试记录上的MAE差和折内分组Bootstrap区间，正值表示target误差更低。预设主项是条件组合留出的coarseLig代码版，余项为探索性对照。相同数据反复用于方法开发，区间不含重训随机性。

