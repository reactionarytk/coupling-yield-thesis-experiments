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
