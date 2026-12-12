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

## P5 和策略冻结

运行 python freeze.py，只使用开发折外残差拟合形状，只用校正池估计末端位移，生成全部无标签测试候选估值。policy 为按 decisions.csv 执行的主策略。通过初筛的折另保留 A1、A2、开发内最佳带收缩 A3 与同设置无收缩诊断，不能用这些测试结果重选方法。P5 仅在通过改善门槛的折运行，所有 B 臂沿用同一估值器和开发内确定的核参数，共用相同训练池、校正池和测试名单。正确和近错位的 L0 仅在两侧均可移动的共同历史库和查询上计算，其他记录同样编码为缺失。B3 不改变基础专家。B4 仅去掉收缩。固定含硼角色分槽不等于学习角色。

## 外层评价

    python evaluate_scay.py
    python rank_ci.py

只在 P5 特征及预测冻结后运行。estimate 或 model 的 RF 指原历史森林，Q 指 QRF 中位数或其对应概率。selector 表示产生名单的模型。候选估值表采用原 RF 名单为主，附带四组敏感性名单。未单列的排名预算只影响筛选实验。C0 为原值，C1 至 C4 对应协议，policy 为开发内选出的策略。A、B 是辅助消融，必须核对 folds、n 和 groups。Bias 统一为 y 减估值。候选误差区间按对照减待测，Bias 差保留正负。筛选表各预算按折取整，合并名单报告，AP 按总体分数计算。screening_bootstrap 的 absolute 为单模型区间，其余为待测减对照，Brier 方向相反。所有区间均为结构组配对百分位区间。yield_bands 不导出不足五条的真实产率细分组。

## 已完成实验的快捷恢复与验收

最终结果见 [REPORT.md](REPORT.md)。只回放时跳过所有拟合。系统依赖沿用 RSAY 的 Linux 软件环境，图表还需要 Noto CJK 字体。仓库外的授权目录记作 TOP，REPO 为本仓库的绝对路径。先根据本人私有 SCAY_Recovery_Manifest.json 定位 7 包及其上游 RSAY_Recovery_Manifest.json。将前者对应的包放到 $TOP/private/scay_read，后者清单和 RSAY 包放到 $TOP/private/rsay_read，另两份 RSIFS 包放到 $TOP/private/rsifs11_persistence_readback。历史包按 RSAY 说明恢复。只从本人已验证的快照加载模型。

    set -eu
    umask 077
    export SCAY="$TOP/private/scay_restore/private/scay"
    for stage in P0cal P0dev P1 P2 P3 P4 P5
    do
        python "$REPO/scripts/backup_private_experiment.py" restore --archive "$TOP/private/scay_read/SCAY_${stage}.tar.gz" --root "$TOP/private/scay_restore"
    done
    cd "$REPO/experiments/suzuki1/scay_v1"
    export PYTHONPATH="$REPO/scripts:$REPO/experiments/suzuki1/rsay_v1:${PYTHONPATH:-}"
    python check_restore.py
    python verify.py
    python validate.py
    python evaluate_scay.py
    python rank_ci.py
    python plots.py

使用上文 P0 中的 RSAY、SIM_DIR、输入输出及单线程设置。不要以 python -O 运行，验证器使用断言。公开摘要的 protocol_sha256 哈希文件原始字节，检查点协议签名则哈希键排序并紧凑序列化后的 JSON。P0dev 与 P4 重复保存 60 个相同基础预测文件。成员数不计归档内部的清单文件。重放后用 git diff 检查汇总。若要从头复算请改用新的私有 SCAY 路径，保留验收副本不动。
