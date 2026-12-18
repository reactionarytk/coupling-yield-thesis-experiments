# Suzuki1 双侧成键关系与几何复核

独立分支 research/suzuki1-paired-geometry-v1。起点为公开 RSAY d92c615。原论文和历史实验保留。本研究使用非高通量历史数据作开发期验证，报告见 REPORT.md。

## 在原授权环境复现

Windows PowerShell 示例从 524 根目录运行。公开 Git 里没有 Reaxys 数据或逐条预测。需要原 RSAY p0/input.pkl、views.pkl、p0/roles 与 suzuki1/input 和 work/quantum_fusion/molecules。环境为 Python 3.9.21、RDKit 2023.09.6、scikit-learn 1.6.1、xgboost 2.1.4、NumPy 1.26.4、SciPy 1.13.1 及 matplotlib 3.9.4。只在可信环境读取私有 pickle。

请在用于复现的独立副本内执行。PG_OUT 应为全新目录或相同配置与输入的受信任断点。协议与输入、划分引用见 protocol.json、quality.json、../rsay_v1/data_audit.json 和 ../role_site_feature_selection_v11/chapter4_feature_manifest.json。不同环境文件编码和压缩存档哈希可能变化，不能混用两个运行的断点。

~~~powershell
$env:PG_SOURCE = (Resolve-Path 'RSAY_resume/private').Path
$env:PG_OUT = Join-Path (Get-Location).Path 'S1Pair17_replay/private'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PG_THREADS='7'
$E='S1Pair17/public/experiments/suzuki1/paired_geometry_v1'
python "$E/geometry.py"
python "$E/sensitivity.py"
python "$E/product_shape.py"
python "$E/faults.py"
python "$E/integrity.py"
python "$E/train.py" inner
python "$E/evaluate.py" inner
python "$E/train.py" outer
python "$E/controls.py"
python "$E/evaluate.py" outer controls
python "$E/figures.py"
python "$E/snapshot.py" replay
~~~

本次按固定配置串行运行 inner 和 outer，开发集的决定只控制是否追加第四章迁移实验。网格外不择优。train.py 使用原始三份种子逐折落盘，内层只需要计算共同可用行的差值，不可用行差值严格为零。外层按三种子的预测均值计算 MAE，非三个 MAE 的平均。每个内外拟合库单独读取原 RSAY 的角色与模板核验标记并按 ID 哈希校验，用指定产物独立重现对称等价端点，规范含硼顺序。控制实验用 524 随机种子。稀疏指纹中未激活的位按稀疏矩阵默认方式处理，数值特征显式保留零。

## 归档和恢复

代码、协议、汇总及图表可公开。PG_OUT 为本地私有输出，含原子级几何、特征、构象敏感性、候选掩码可重建的逐条预测、拟合行、折号、几何及模型阶段检查点。候选按预测降序、原记录 ID 升序、每折向上取整。树对象不用于续训，保留折级重放所需的预测与随机种子，重新生成树需原数据。PG_OUT 同级 backup/private_阶段.zip 附逐成员 SHA-256。先核对 receipt 文件中的整包哈希，再在新私有目录逐成员校验和恢复。P2 与 P3 为训练中的快照，以最终包恢复全部模型。不同分支的实验沿用独立目录。

## 输出说明

- development.csv 记录训练内四折增量与停止决定。performance.csv 与 folds.csv 为外层汇总和逐折表，seeds.csv 展开种子。
- paired_bootstrap.csv 为组配对结果，gain = 前项 MAE 减后项 MAE，正值代表后者更好。interaction 为 E10−E11 再减 E00−E01。仅主比较预指定，其他探索性。
- screening.csv 为回归排序及共同 RF 名单估值。controls.csv、donor_repeats.csv 和 control_counts.csv 报告探索性机制对照。错误配对先算每轮绝对误差再平均，不以十轮预测平均替代。
- faults 与 integrity 是独立的无标签人工错误诊断，不参与预测器选择。哈希只检验归档后改动，不能证明原标注正确。

## 追加核验

主评价结束后，运行 `python "$E/invariance.py"` 验证片段交换、轴向参考反转、重算误差和探索性秩相关。运行 `python "$E/history.py"` 从原授权 PG_SOURCE/rsay/p5 的 15 份归档读回历史 RF 名单，需兼容的 pandas。两步均不改模型或选择参数。以本次 S1Pair17 原私有备份验收时可运行 `python "$E/verify.py" P4`。重放产生的新包使用对应阶段名和收据。

原断点对源码字节和输入哈希敏感。为避免误用，请保留 Git 原始换行及编码，在干净副本中复现。程序通过哈希和索引比对子集，错误输入应中止，勿禁用 Python 的断言。公开文件中的哈希不能恢复私有数据。历史候选估值和本次筛选有不同 RF 配置及预算取整，结果分别在 history.csv 与 screening.csv。
