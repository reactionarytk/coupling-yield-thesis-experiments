"""Render the research memorandum from frozen results."""
from collections import Counter

import pandas as pd

PROTOCOLS = dict(zip(("product_scaffold", "boryl_unseen", "leaving_unseen"),
                     ("产物骨架", "含硼底物未见", "离去侧底物未见")))
MODELS = {"ridge": "Ridge", "xgb": "XGBoost", "rf": "随机森林"}
HYP = {"H1": "筛选收益", "H2_full_input": "基础之后的增量", "H2_quantum_given_site": "正确位点指纹之后的数值增量",
       "H3": "位点特异性", "RSIFS_vs_RF_top_k": "相对普通 RF Top-K"}
CONTROL = ("local_morgan_near", "local_morgan_far", "ranked_local_near", "ranked_local_far")


def interval(row):
    if pd.isna(row["gain_pp"]):
        return "—"
    return f'{row["gain_pp"]:+.3f} [{row["ci_low"]:+.3f}, {row["ci_high"]:+.3f}]'


def format_table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def generate(pub, audit, splits, selections, metrics, ci):
    info = ["# Suzuki1 第三章 RSIFS 补充研究", "", "## 数据、范围与来源", "",
            "核查的材料包括《论文第3—4章研究交接_20261209》《周报12月6日_Suzuki1量化与多分支融合修订版》及 GitHub 实验协议。远端 main 的最新提交为 c929753faddccc648cfa419908213160816f35a6，与指定历史参考一致。Windows 工作区若有尚未同步的新稿，本轮无法核对。",
            "",
            f"Suzuki1 原始反应 {audit['original_rows']:,} 条，第二章档案中的历史技术成功 {audit['historical_chapter2_success']:,} 条，预测可用 {audit['prediction_rows']:,} 条。预测记录与 Reaxys ID 均唯一。"
            f"至少 80% 产率的反应有 {audit['yield_gte_80']:,} 条。{audit['unique_substrates']:,} 种底物中 {audit['xtb_success']:,} 种 xTB 成功，"
            f"双侧成功 {audit['bilateral_xtb']:,} 条。归档缓存的 24 个失败底物为自由基或不连通。没有重算 xTB。",
            ""]
    rows = []
    for p, label in PROTOCOLS.items():
        x = [r for r in splits if r["protocol"] == p]
        provenance = Counter()
        for r in x:
            provenance.update(r["test_role_provenance"])
        rows.append((label, *(sum(r[k] for r in x) for k in ("test_size", "test_B", "test_B2")),
                     provenance["learned_agrees_fixed"], provenance["learned_reverse_fixed"], provenance["fixed_fallback"]))
    info.extend(format_table(("留出", "A", "B", "B2", "学习同序", "学习逆序", "固定回退"), rows))
    info.extend(["A 为预测语料，两种底物协议排除含硼角色不唯一的四条记录。B 要求两侧正、近错位均能构造且归档 xTB 成功，列对照按共同可用掩码处理。B2 要求远规则至少改变一侧。单角色属性在 B2 上的效应可能被只改变另一侧的记录稀释。",
                 "",
                 "## 特征、控制与训练边界", "",
                 "固定 B 包括双侧与指定产物三个 1,024 位手性整分子 Morgan 块、试剂／催化剂／溶剂编码和温度。固定角色按含硼结构规则排序，第二章折内角色与父模板用于核验成键位点。局部 Morgan 按两侧完整 2,048 位块评价。数值候选为历史 34 项 xTB、几何描述符和 12 项既有几何属性。按真实物理语义分别处理局部属性及整分子属性，包括独立计算的重原子非球形度。",
                 "",
                 "构象来自 ETKDGv3 与 MMFF94s／UFF 松弛。电子属性来自 GFN2-xTB 6.7.1 单点。Perera、Angello、AI_RCP 和既有 ORCA DFT 只在历史外部实验有证据，本轮找不到能逐条对齐到 Suzuki1 的 DFT 文件。历史指纹的半径、位数和计数配置列入字典备查。",
                 "",
                 "三种结构留出各五个外层折，训练内做四折 GroupKFold。每次从拟合集估计角色、父模板、条件词典、数值中位数及有限值标准差。数值和位点均留有缺失掩码。质量检查含缺失、常量、近零方差、离群和绝对 Spearman 相关≥0.90。具有明确联系的轨道、邻接电荷、键级、键长和键角组联合置换。",
                 "",
                 "RF 验证折每项 10 次置换，以平均 MAE 上升且至少 3/4 折贡献为正入围，最多 8 个数值组，局部 Morgan 作为额外独立候选。关键候选增加角色内分子或分子–位点–柄实体置换，保留缺失模式并报告实际交换比例。E2 采用常规 RF MDI Top-K，与 E6 的角色、类型、数值列数和指纹块维数匹配，E3 以同约束随机重复十次。",
                 "",
                 "Ridge 固定 alpha 20。XGBoost 为固定预算版本（48 树、深度 3）。候选分别在 B 与 B 加正确位点指纹的背景下验证，并有仅掩码对照。近／远错位在同一底物上匹配元素、芳香性、环、度数和尽可能匹配柄环境。局部数值对照始终保留正确的局部指纹，整分子属性恒定。置换对照在同一训练或验证分区生成供体映射，然后在对应的匹配记录上拟合和评分。",
                 "",
                 "E5 对稳定候选做最多六轮增加、两轮剔除。E6 还要求数值或局部指纹相对同掩码有增量，局部项需同时通过训练内两条错位规则。内层加项门槛为平均 MAE 改善至少 0.05 个百分点且 3/4 折改善。候选按一般有效 A、位点特异有效 B、尚待验证 C 及筛选未保留 D 记录。D 类的含义限于当前候选预算。外层数据只用于冻结后评价。",
                 "",
                 "## 全产率结果",
                 "",
                 "MAE 单位为产率百分点。E3 是十次随机对照的指标均值。RF 补充性能使用 Ridge 冻结的输入清单。E0–E6 的主表使用 A，另外在 B 上重复比较相同 A 训练模型的预测。B 与 B2 的主要位点模型按共同训练记录成对独立重训。", ""])
    chosen = metrics[(metrics.cohort == "A") & (metrics["fold"] == "all") & (metrics.yield_band == "all")]
    arms = ("E0", "E1", "E2", "E3_mean", "E4", "E5", "E6")
    rows = []
    for (p, model), frame in chosen.groupby(["protocol", "predictor"], sort=False):
        mae = frame.set_index("arm").mae
        rows.append((PROTOCOLS[p], MODELS[model], *(f"{mae[k]:.3f}" if k in mae else "—" for k in arms)))
    info.extend(format_table(("留出", "模型", "E0 基础", "E1 全量", "E2 Top-K", "E3 随机",
                              "E4 初筛", "E5 增量", "E6 RSIFS"), rows))
    info.extend(["下面各差值为对照 MAE 减处理 MAE。95% 区间以结构组做 3,000 次配对重抽样。空白位点比较表示对应折没有选出局部特征。H3 仅覆盖选出局部项的外层折，且与全记录 H1、H2 的样本口径不同。结果属开发期证据。", ""])
    rows = []
    for p in PROTOCOLS:
        for m in ("ridge", "xgb"):
            g = ci[(ci.protocol == p) & (ci.predictor == m) & (ci.level == "primary")].set_index("contrast")
            rows.append((PROTOCOLS[p], MODELS[m], *(interval(g.loc[key]) for key in HYP)))
    info.extend(format_table(("留出", "模型", "H1 全部→RSIFS", "H2 基础→RSIFS", "H2 正确位点指纹之后的数值",
                              "H3 近错位→正确", "普通 Top-K→RSIFS"), rows))
    for key, label in HYP.items():
        g = ci[(ci.contrast == key) & (ci.level == "primary") & (ci.predictor != "rf")]
        info.append(f"- **{label}**。{g.gain_pp.notna().sum()} 个可比较的划分×预测器中，"
                    f"{(g.ci_low > 0).sum()} 个区间为正，{(g.ci_high < 0).sum()} 个区间为负。")
    info.extend(["", "### 两条错位规则的诊断对照", "",
                 "局部 Morgan 比较完整块。排名局部数值为各折先用训练数据确定的一个候选，跨折名称可能不同。其配对结果、E6 远错位敏感性与各置换臂均在配对表中。", ""])
    rows = []
    for p in PROTOCOLS:
        for m in ("ridge", "xgb"):
            g = ci[(ci.protocol == p) & (ci.predictor == m) & (ci.level == "diagnostic")].set_index("contrast")
            rows.append((PROTOCOLS[p], MODELS[m], *(interval(g.loc[key]) for key in CONTROL)))
    info.extend(format_table(("留出", "模型", "Morgan／近", "Morgan／远", "量化／近", "量化／远"), rows))
    info.extend(["### 具体候选与第四章", ""])
    for model in ("ridge", "xgb"):
        c = Counter(key for row in selections if row["predictor"] == model for key in row["final"])
        outcome = "、".join(f"{key}（{n} 折）" for key, n in c.items()) if c else "所有折均为空集"
        info.append(f"- {MODELS[model]} 的 15 个外层折中，最终入选为 {outcome}。")
    info.extend(["",
                 "下表是已通过训练内验证入口的具体候选。比较限定在对应入围的外层折。可作为线索，不能用该结果在同批测试数据上反向统一特征。",
                 ""])
    rows = [(PROTOCOLS[r.protocol], MODELS[r.predictor], r.contrast.partition(":")[2], int(r.n_folds), interval(r._asdict()))
            for r in ci[ci.contrast.str.startswith("candidate:") & ci.gain_pp.notna()].itertuples()]
    info.extend(format_table(("留出", "模型", "候选", "可评价外层折", "配对增量"), rows or [("—",) * 5]))
    info.extend(["第四章使用 chapter4_feature_manifest.json 中的对应外层训练集哈希。若有独立校正池，只在开发集重新筛选。后续需比较第四章原自研模型及随机森林分别在固定基础输入和相同冻结输入下的结果。本轮未重训第四章自研模型。",
                 "", "## 高产率补充", "",
                 "阈值固定为 80%。回归器使用全部训练标签，按预测分数排序，以 AP 作为 PR-AUC 估计。下面为外层五折等权汇总，另报告前 10% 的命中率、召回率和富集倍数。",
                 ""])
    rows = []
    high = pd.read_csv(pub / "high_yield_metrics.csv")
    for (p, model, tag), frame in high.groupby(["protocol", "predictor", "arm"], sort=False):
        m = frame[["pr_auc_ap", "precision_at_10pct", "recall_at_10pct", "enrichment_at_10pct"]].mean()
        rows.append((PROTOCOLS[p], MODELS[model], tag, f"{m.iloc[0]:.3f}", f"{m.iloc[1]:.1%}",
                     f"{m.iloc[2]:.1%}", f"{m.iloc[3]:.2f}"))
    info.extend(format_table(("留出", "模型", "输入", "PR-AUC", "Top-10% 命中率", "Top-10% 召回率", "富集"), rows))
    info.extend(["## 第三章建议写法", "",
                 "本章以角色保持的 RF 置换贡献度缩小候选范围，并在 Ridge 和 XGBoost 中分别检验预测增量与位点特异性。Suzuki1 的 30 个外层折×预测器方案中有 28 个最终回到基础输入。相对全部描述符，RSIFS 的六组 MAE 差异区间均跨零。离去侧邻接键角均值和标准差在一个产物骨架留出折上改善了已有正确位点指纹的 XGBoost 预测，但正确与匹配错位的差异未获得外层支持。相对普通 RF Top-K 也未观察到稳定优势。该流程提供了保留或剔除描述符的可核验证据，并为第四章保留了按训练折定义的对照输入。", "",
                 "建议以固定基础输入作为第四章的主对照，保留双侧正确位点 Morgan 和离去侧邻接键角统计作为对应折的探索性输入。仅凭当前结果，无法把几何属性的预测增量归因于第二章定位，也无法将其扩展为普适的 xTB 电子特征收益。", "",
                 "## 复现与判读", "",
                 "本轮使用既定目标产物与归档成键映射。用分组重抽样处理同一留出组内的相关误差，三种留出仍共享大量原始数据。0.05 用于内层搜索停止，0.2 个百分点只作探索性幅度参考。若最终特征为空，E2、E3 和 E6 可能在该折等同基础输入。判断筛选收益时同时检查 H2。",
                 "",
                 "在仓库根目录保留原有 Suzuki1 模块。在当前目录运行下列命令。按匹配协议与缓存哈希恢复每折。授权目录需含 input、原产物骨架划分和已计算的量化缓存。",
                 "", "    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py --workspace /path/to/authorized-phase2 --output /path/to/private-rsifs --workers 7",
                 "    OPENBLAS_NUM_THREADS=1 python summarize.py --private /path/to/private-rsifs --workspace /path/to/authorized-phase2 --public .",
                 "    OPENBLAS_NUM_THREADS=1 python export_site_index.py --workspace /path/to/authorized-phase2 --private /path/to/private-rsifs",
                 "",
                 "逐条折外预测、原始 ID、位点映射和划分成员保存于私有运行目录。代码、协议、汇总表和图可公开。",
                 "", "## 图表", ""])
    for filename, label in (("01_rsifs_flow", "筛选流程"), ("02_descriptor_correlations", "相关性热力图"),
                            ("03_rf_importance_stability", "RF 贡献和稳定性"), ("04_subset_error_curve", "特征数与内层 MAE"),
                            ("05_ablation_outer", "外层消融"), ("06_paired_site_effects", "正确与错位点配对增量")):
        info.append(f"- [{label}](figures/{filename}.svg)")
    (pub / "FEATURE_SELECTION.md").write_text("\n".join(info) + "\n", encoding="utf-8")
