# Suzuki1 同源产率预测实验

本实验使用第二章的 Suzuki1 文献语料，评价角色与位点信息、传统回归和图模型，以及固定候选集合上的高产率筛选与数值误差。五折产物骨架留出含 4,627 条记录。五折含硼底物未见留出含 4,623 条记录，按含硼底物结构分组。[实验协议](protocol.json) · [各折样本及分组数量](results/fold_counts.csv)

## 12 月 6 日量化与融合实验

Suzuki1 已完成电子与几何描述符扩展、原双分支和三分支迁移、训练内定权及独立校正池对照。[量化与融合实验](QUANTUM_FUSION.md) · [量化与融合协议](quantum_fusion_protocol.json)

前一轮补充实验增加五折离去侧底物留出，并用训练内四折预测估计随机森林校正量。[前期补充实验报告](FOLLOWUP.md) · [前期实验协议](followup_protocol.json)

## 首轮实验结果

| 文件 | 用途 |
| --- | --- |
| [全产率和候选回归结果](results/overall_metrics.csv) | MAE、RMSE、决定系数、分阶段回归和各候选预算下的误差 |
| [分产率区间结果](results/yield_bin_metrics.csv) · [真实产率与预测值图](results/prior_xgb_reported_vs_predicted.png) | 检查高产率低估及各区间误差 |
| [配对误差区间](results/paired_bootstrap.csv) · [目标区间角色与位点对照](results/target_role_paired.csv) | 按骨架或含硼底物组配对重抽样 |
| [筛选预算对照](results/rf_screen_by_budget.csv) · [RF 入选候选的估值](results/rf_gate_metrics.csv) | 比较不同排序方法及同候选集上的偏差校正和专用回归 |
| [xTB 小样本对照](results/xtb_pilot_summary.json) | 同一批反应的正确位点、错位点及置换结果 |

发布内容为代码、协议、聚合指标和图表。逐条反应结构、产率、Reaxys 编号、逐条预测和原子映射保留在研究环境内。

## 复跑实验

需要具有相应数据访问权限的研究人员提供下列输入。默认目录为仓库根目录的 `data-raw/suzuki1/`，可通过 `SUZUKI1_INPUT_DIR` 指向本地输入目录。

| 文件 | 内容 |
| --- | --- |
| `suzuki1.csv` | 原 4,684 条反应记录、底物和产物结构、产率及条件字段 |
| `Suzuki_after 2020_4K.xlsx` | 含 Reaxys 编号的来源表 |
| `source_cache.jsonl` | 第二章逐条结构映射归档 |
| `source_extraction_evidence.json` | 第二章结构提取审计，用于核对 4,610 条样本的口径 |

原实验环境使用 Python 3.9、RDKit、scikit-learn、XGBoost 以及 DRFP。图模型使用 PyTorch 2.6.0 和 DGL 1.1.2 的 CUDA 11.8 版本。GNAN 对照通过 `SUZUKI1_GNAN_CODE` 读取作者公开代码，默认在输入目录的 `gnan/`。xTB 小样本实验使用 6.7.1，可通过 `SUZUKI1_XTB_BIN` 指定程序，必要时配置 `XTBPATH`。[GNAN 作者代码](https://github.com/seokhokang/interpretable_yield_prediction) · [DRFP 作者代码](https://github.com/reymond-group/drfp)

从仓库根目录依次运行。各步骤产生的完整逐条结果写入 `data-raw/suzuki1-output/`，可用 `SUZUKI1_OUTPUT_DIR` 指定其他本地目录。仓库忽略默认输出目录。

```bash
python -m pip install -r experiments/suzuki1/requirements.txt
python experiments/suzuki1/code/test_role_site_yield.py
python experiments/suzuki1/code/check_suzuki_screen_baseline.py
python experiments/suzuki1/code/cohort.py
python experiments/suzuki1/code/tabular.py experts
python experiments/suzuki1/code/tabular.py experts_calibrated
python experiments/suzuki1/code/tabular.py descriptors
python experiments/suzuki1/code/target_role.py
python experiments/suzuki1/code/rf_screen.py
python experiments/suzuki1/code/refine_gate.py
python experiments/suzuki1/code/graph.py
python experiments/suzuki1/code/graph.py --protocol product_scaffold --models original --epochs 36 --refit --tag graph_long
python experiments/suzuki1/code/graph.py --protocol boryl_unseen --models original --epochs 36 --refit --tag graph_long
python experiments/suzuki1/code/xtb_pilot.py
python experiments/suzuki1/code/evaluate.py
python scripts/verify_results.py
```

图模型中的普通角色 GINE 使用仓库已有的原子和键表示。等预算消融固定同一图编码器与训练轮数上限，比较顺序对称、角色对齐、正确和错误位点及等容量整分子读出。角色图完整重训先在内层选择训练轮数，再在完整外层训练集拟合。GNAN 对照在与本实验相同的字段输入上适配作者结构，实验预算见协议。
