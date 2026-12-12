# Suzuki1 RSAY-1.0

冻结协议见 protocol.json。开发期结构留出验证，不改动 RSIFS。逐条输入、映射、支持记录、模型、预测与检查点均在仓库外。请先恢复 RSIFS-1.1 私有输入和量化缓存，参见 docs/实验交接_RSIFS_1_1.md。

## 复跑环境与 P0

Linux，基于 RSIFS-1.1 已验证的软件版本，另装 drfp==0.3.6、tqdm 和 matplotlib。在本目录运行，RSAY 指向仓库外单独的私有目录。只从已核验的本人归档加载 pickle。跨阶段使用相同 protocol.json。中间相似度 scratch 可由 structures.py 重建。

    export SUZUKI1_INPUT_DIR=/authorized/private/suzuki1/input SUZUKI1_OUTPUT_DIR=/authorized/private/suzuki1/work
    export RSAY=/authorized/private/rsay WORKERS=5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python rsay.py
    python structures.py
    python replay.py
    python audit.py
    python figures.py

每个拟合池重新学习角色和父模板。按固定角色放置，歧义时用规范顺序。结构还原只验证去映射后的原料与指定产物一致，不能确认外部映射器的原子编号唯一可重现。32 条无法通过此检查，保留整分子预测。历史首折回放独立保留原口径。60 个开发内验证池的查询有重复，不能把出现次数视作独立样本。p0_structure.csv 中 s0/s1 分别为含硼端/离去端，u1/u2 为近/远错位。sparse 表示未折叠的 Morgan id 集合，folded 是折叠后集合。K_boundary 为并列跨过 K=20 边界的次数。band0/1/2/3 分别为低低、低高、高低、高高，-1 表示位点缺失。

## P1 和 P2

    python -m unittest test_rsay test_retrieval
    python forest.py
    python retrieval.py

P1 训练统一基线和叶节点经验分布。原 RF 以历史稀疏输入、100 棵树及原种子复现。QRF 的均值与网格第一组 RF 共享森林。KNN 检索与树模型拟合相互独立，可并行。两者均保存每个外层冻结模型或相应训练库、开发折外和二级交叉拟合的预测或权重。仅保留最终训练的森林和提升树权重，内层临时拟合留预测及可复算配置。

P2 网格 direction 0/1/2/3 对应无序、对称、含硼优先、离去端优先，site=-1 为无位点，其余索引见协议。训练内确定 R1 核参数，R2 仅变方向，R3 仅变局部信息。R5 对照 R2。严格对照按角色及两侧联合分别构造相同子库，R4 完整语料上的回退单独保留。p2_development.csv 用于调参，不能作为独立证据。

开发与嵌套共 195 组拟合已经完成。p1_tuning.csv 的选择依据为开发集四折合并 MAE，rf0/rf1 与 xgb0/xgb1 对应协议两组参数，后缀 L 增加 L0 和核验掩码。外层模型以每协议 5 份独立文件私有存储。所有 MLP、GNN 及量化特征均未参与本次基线训练。

## P3 及跨平台恢复

    python -m unittest test_scores
    python complement.py

使用四个开发验证池。每池仅取其拟合集内的两次半分折外结果训练收益探针。Ridge 强度 100，报告与真实逐行收益的相关及相对拟合集平均收益的均方误差下降。oracle_mae 在两专家中位数之间逐条插值，oracle_crps 和 oracle_brier 分别对预测分布和事件概率求理想组合。三者使用真实结果，只表示事后上限。overlap 为权重逐坐标较小值之和，covered 为 QRF 叶支持覆盖的检索权重。标准差和 CRPS 使用 0 到 1 标度。

Windows 恢复时，二级 GroupKFold 等大小组排序与原环境不一致。nested.py 以训练库两半并集的结构最大值及原检索相似度匹配顺序，逐一验证原有训练与查询哈希才允许使用。优先恢复私有 p3/indices，缺少时先运行 python -c "import structures as s; s.init()"。所有划分均通过。原 P1 预测大包在本机读回等待较久，独立 recover_p1.py 可从原模型和开发参数重放，重放折的两项 QRF 开发 MAE 均须和原提交吻合。Windows 使用 Python 3.9.21、NumPy 1.26.4、sklearn 1.6.1、SciPy 1.13.1、RDKit 2023.09.6、XGBoost 2.1.4。存档脚本 snapshot.py 需 Python 3.11+，保留原格式并在 Windows 用拒绝重名的 rename。

