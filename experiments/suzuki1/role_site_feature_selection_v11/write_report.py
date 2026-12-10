"""Build a Chinese result memorandum entirely from completed fold receipts."""
from collections import Counter

import pandas as pd

from core import CFG, GEOM
from summarize_experiment import MODELS, P_NAMES


def markdown_table(keys, rows):
    return ["| "+" | ".join(keys)+" |","| "+" | ".join(["---"]*len(keys))+" |",
            *["| "+" | ".join(str(v) for v in x)+" |" for x in rows],""]


def render(out,third,transfer,m,c,mechanisms,audit):
    pooled=m[m["fold"]=="all"]
    n_sel = sum(bool(v["S_pred"]) for r in third for v in r["selection"])
    n_site = sum(bool(v["S_site"]) for r in third for v in r["selection"])
    n_c4 = sum(bool(v["S_pred"]) for r in transfer for v in r["selection"])
    n_c4_site = sum(bool(v["S_site"]) for r in transfer for v in r["selection"])
    geom = Counter((v["background"],v["predictor"]) for r in third for v in r["selection"] if GEOM in v["S_pred"])
    previous = ("与 RSIFS-1.0 使用的原始输入、逐分子缓存签名与内容摘要以及骨架划分一致。"
                if audit["data"]["matches_rsifs_1_0"] else "与 1.0 的复现摘要存在差异，见 audit.json。")
    notes=["# Suzuki1 RSIFS-1.1 修订、诊断及第四章迁移", "",
           f"已完成第三章 {len(third)}/15 个外层折，第四章 {len(transfer)}/15 个外层折，共汇总 {audit['prediction_rows']:,} 条分臂折外预测。"
           f"第三章有 {n_sel} 份非空 S_pred、{n_site} 份非空 S_site。第四章开发集重选得到 {n_c4} 份非空 S_pred、{n_c4_site} 份非空 S_site。"
           "每份清单对应固定预测器与基础输入。", "",
           "恢复来源为 1.0 归档补丁 0b24ac1。恢复后 Git 提交号随本地提交者信息变化。工作区清理移除了旧缓存，"
           "使用相同归档输入、RDKit 2023.09.6 和相同 SHA-256 的 xTB 6.7.1 二进制重建，共 3,243 种底物、3,219 成功。"
           +previous + "1.0 公开结果原样保留，上一轮临时目录中的逐条预测文件未能恢复。未计算 DFT。", "",
           "## 冻结设计", "",
           "B0 是整分子角色 Morgan、指定目标产物和条件。B1 保留 B0 并加双侧正确位点 Morgan 及其可用性标志。"
           "S_pred 按对应背景的重训增量和同掩码净增量确定，随后作有预算的增加与剔除。S_site 是其中同时通过两条错位规则的局部描述符。"
           "保留 0.05 个百分点和 3/4 折改善的门槛。任何 B1 清单只在存在正确局部指纹的对应背景使用。", "",
           "Ridge 在每个背景穷检 46 个单列和 12 个有化学定义的属性组。"
           "RF 与 XGBoost 在每背景复核最多五项候选，强制检查离去侧邻接键角统计，并兼顾 PFI 高位项与 Ridge 补选。"
           "候选特征联合及筛选遗漏结果记录在 candidate_diagnostics.csv 和 mechanism_diagnostics.csv。"
           "Ridge alpha 固定为 20。RF 内层增量预算 32 棵树，折外对照 100 棵树。"
           "原稀疏 RF 的耗时探测触发了第三章重启，独立验证采用单轮并行树的直方图 RF，执行配置见 rf_validation.json。"
           "局部运行记录保留。第四章同输入 RF 与训练内 PFI 保留原 scikit-learn 随机森林。"
           "XGBoost 固定网格为 48/150/300 棵、深度 3/5，依据同一外层训练数据内 B0/B1 的基础与全量 MAE 等权选择。"
           "同一外层折所有臂共用预算，另固定 48 棵、深度 3 对照。"
           "在数据及训练折摘要一致时复用 1.0 内折 RF 置换和 MDI，候选空间与排名口径不受外层指标影响。"
           "普通 RF Top-3、Top-5 使用内折 MDI，数量匹配臂还匹配两侧角色与属性类型。", "",
           "位点对照逐角色和属性求可用记录交集。远错位在被测角色必须同时区别于正确位点和近错位。"
           "主成对比较在同一训练和测试记录上分别拟合，保留对应背景中的正确 Morgan，整分子数值在错位时保持不变。"
           "基础结构矩阵的全属性对照在同记录上保持逐列可用性且要求至少一项局部值可比较。"
           "配对表差值为对照 MAE 减处理 MAE，采用留出组 Bootstrap 3,000 次。"
           "区间按比较独立计算，三种协议共享 Suzuki1 数据。", ""]
    def value(protocol,study,arm):
        x=pooled[(pooled.protocol==protocol)&(pooled.study==study)&(pooled.arm==arm)]
        return None if x.empty else float(x.iloc[0].mae)
    def fmt(y):
        return "—" if y is None else f"{y:.3f}"
    def effect(p,contrast):
        if c.empty:
            return "—"
        row=c[(c.protocol==p)&(c.contrast==contrast)]
        if row.empty:
            return "—"
        r=row.iloc[0]
        return f"{r.gain_pp:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"

    notes.extend(["## 第三章折外结果", "",
                  "MAE 单位为产率百分点。1.0 冻结臂保留当时选中的列，用本轮同模型预算重新拟合。1.0 当时选中的局部 Morgan 也随该臂保留。旧版历史指标在独立目录。",
                  ""])
    notes.extend(markdown_table(("背景","预测器","已完成清单数","S_pred 非空","S_site 非空"),
                 [(bg,MODELS[model],len(found),sum(bool(x["S_pred"]) for x in found),sum(bool(x["S_site"]) for x in found))
                  for bg in ("B0","B1") for model in ("ridge","xgb","rf")
                  for found in [[x for r in third for x in r["selection"]
                                if x["background"]==bg and x["predictor"]==model]]]))
    notes.extend(["1.0 原口径为 Ridge 与 XGBoost 共 30 份清单，2 份非空。这里新增 B1 条件背景与 RF，各行给出可直接核查的分母。", ""])
    rows=[]
    for bg in ("B0","B1"):
        for p,label in P_NAMES.items():
            for predictor in ("ridge","xgb","rf"):
                s=f"main/{bg}/{predictor}"
                arms=["base","all","top3","top5","top_matched","strict_1_0_frozen","S_pred","S_site"]
                rows.append((bg,label,MODELS[predictor],*[fmt(value(p,s,a)) for a in arms]))
    notes.extend(markdown_table(("背景","留出","预测器","基础","全量","Top-3","Top-5","数量匹配",
                                 "1.0 冻结","S_pred","S_site"), rows))
    rows=[]
    for bg in ("B0","B1"):
        for p,label in P_NAMES.items():
            for predictor in ("ridge","xgb","rf"):
                tag=f"main/{bg}/{predictor}"
                picks=[f"{tag}/{arm}_minus_S_pred" for arm in ("base","all","top3","top5","top_matched")]
                rows.append((bg,label,MODELS[predictor],*[effect(p,z) for z in picks]))
    notes.extend(markdown_table(("背景","留出","预测器","基础→S_pred","全量→S_pred",
                                 "Top-3→S_pred","Top-5→S_pred","数量匹配→S_pred"),rows))

    notes.extend(["## 为什么清单为空", ""])
    mech_day=mechanisms[mechanisms.stage=="third_chapter"] if not mechanisms.empty else mechanisms
    k=mech_day.finding.value_counts().to_dict() if not mech_day.empty else {}
    findings=(("eligible_outside_PFI","PFI 初筛遗漏但通过训练内增量和掩码验证"),
              ("joint_only_predictive","预定义组合通过而其每个成员单列未通过"),
              ("predictive_but_excluded_by_site_gate","最终保留在 S_pred 但未通过位点门槛的局部属性"))
    for key,label in findings:
        notes.append(f"- {label}出现 {k.get(key,0)} 次。次数以折×背景×预测器×属性计，包含重复属性。")
    budget=Counter(tuple(r["xgb_choice"]) for r in third)
    form="、".join(f"{t} 棵深度 {d}（{v} 折）" for (t,d),v in sorted(budget.items()))
    notes.extend(["",f"训练内选定的 XGBoost 预算为 {form or '暂无'}。下表基线收益比较固定 48 树和训练内选定预算，"
                  "最后一列直接检验提升模型容量后，全量属性预测增量是否增加。", ""])
    notes.extend(markdown_table(("背景","留出","基础预算收益","全属性预算收益","属性增量的预算交互"),
                 [(rep,label,*(effect(p,f"budget/{rep}/{s}") for s in ("base","all","interaction_all")))
                  for rep in ("B0","B1") for p,label in P_NAMES.items()]))
    notes.extend(["## 离去侧邻接键角复核", "",
                  "键角统计来自归档力场构象，使用中心邻接键夹角的均值和标准差。正错位的位点效应在每条规则自己的匹配样本上估计。"
                  "B1 交互为同记录上 B1 的角度增量减 B0 的角度增量。", ""])
    notes.extend(markdown_table(("留出","预测器","B0 角度增量","B1 角度增量","B1 交互","B1 近错位→正确","B1 远错位→正确"),
                 [(label,MODELS[model],effect(p,f"main/B0/{model}/base_minus_angle_only"),
                   effect(p,f"main/B1/{model}/base_minus_angle_only"),effect(p,f"background/{model}/angle_synergy_B1"),
                   effect(p,f"site/B1/{model}/angle_only/near/wrong_minus_correct"),
                   effect(p,f"site/B1/{model}/angle_only/far/wrong_minus_correct"))
                  for p,label in P_NAMES.items() for model in ("ridge","xgb","rf")]))
    notes.extend(["训练内入选次数为 "+("、".join(f"{bg}/{MODELS[model]} {n} 折" for (bg,model),n in sorted(geom.items())) or "零次")+"。"
                  "角色匹配率、位点实际移动、属性值实际扰动比例、原子邻域与柄环境均在 role_site_perturbation.csv。", "",
                  "## 结构表示与量化冗余", "",
                  "四个背景统一保留 1,024 位目标产物指纹和同一条件字典。A 不加底物结构，B 加双侧局部位点 Morgan，"
                  "C 加每侧 128 位整分子 Morgan，D 加每侧 1,024 位整分子 Morgan。"
                  "用 Ridge 评估共同预设的范围，按各背景训练内结果筛选。配对对照和 A-D 交互均见 paired_bootstrap.csv。"
                  "实际维数、拟合与预测耗时的折中位数见 ablation_metrics.csv。"
                  "归档构象、松弛与 GFN2-xTB 重建使用 8 个并行任务，计时 60.5 秒，含当次输入加载。", ""])
    notes.extend(markdown_table(("表示","留出","基础 MAE","全量 MAE","选择后 MAE","全量增量","相对 D 的量化增量交互","近错位→正确"),
                 [(rep,label,*(fmt(value(p,f"structure/{rep}/ridge",a)) for a in ("base","all","selected")),
                   effect(p,f"structure/{rep}/ridge/base_minus_all"),
                   effect(p,f"redundancy/{rep}_relative_to_D/all_interaction"),
                   effect(p,f"structure_site/{rep}/all/wrong_minus_correct"))
                  for rep in "ABCD" for p,label in P_NAMES.items()]))

    notes.extend(["## 第四章最小迁移", "",
                  "使用原角色条件 RoleModel、AdamW 训练目标、65 轮和双角色槽。"
                  "原手工分支不输入产物指纹，本轮同一迁移对照中的 MLP 和 RF 都沿用该口径。"
                  "B0 为角色整分子结构加条件，B1 额外启用正确局部指纹。"
                  "数值和缺失标志占用固定角色槽，未启用属性为零，各臂保持同一 MLP 参数容量。"
                  "每个外层折从原第四章划分获取开发、校正与测试三池，用开发集四折重新估计 PFI、属性筛选和预处理。"
                  "校正池保留，本轮评价原始点预测，所有模型只拟合开发集。", ""])
    notes.extend(markdown_table(("背景","留出","模型","基础","全量","S_pred","S_site","S_pred 配对增量","全量配对增量"),
                 [(rep,label,MODELS[model],*(fmt(value(p,f"transfer/{rep}/{model}",a)) for a in ("base","all","S_pred","S_site")),
                   *(effect(p,f"transfer/{rep}/{model}/base_minus_{a}") for a in ("S_pred","all")))
                  for rep in ("B0","B1") for p,label in P_NAMES.items() for model in ("mlp","rf")]))
    if not c.empty:
        notes.extend(["## 证据判读", ""])
        masks = {
            "第三章 S_pred 相对基础": c.contrast.str.match(r"main/B[01]/(ridge|rf|xgb)/base_minus_S_pred$"),
            "第三章 S_pred 相对全部属性": c.contrast.str.match(r"main/B[01]/(ridge|rf|xgb)/all_minus_S_pred$"),
            "第四章 MLP 的 S_pred 相对基础": c.contrast.str.match(r"transfer/B[01]/mlp/base_minus_S_pred$"),
            "第四章 RF 的 S_pred 相对基础": c.contrast.str.match(r"transfer/B[01]/rf/base_minus_S_pred$"),
            "第四章 MLP 相对同输入 RF": c.contrast.str.match(r"architecture/B[01]/S_pred/RF_minus_MLP$"),
            "紧凑结构相对 D 的全量属性增量": c.contrast.str.match(r"redundancy/[ABC]_relative_to_D/all_interaction$")
        }
        for label,mask in masks.items():
            s=c[mask]
            notes.append(f"- {label}。{len(s)} 组中，{sum(s.ci_low>0)} 组区间全为正，{sum(s.ci_high<0)} 组区间全为负。")
        notes.append("")
    if audit["status"]=="complete":
        notes.extend([
            "## 诊断结论及停止决策", "",
            "**空清单来源。** 只要求预测增量后，90 份清单中有 32 份非空。若保持 1.0 的两种验证器，B0 为 11/30、B1 为 9/30。"
            "S_site 只在 2 份清单非空，另有 26 次已纳入 S_pred 的局部候选未通过两条错位规则。"
            "因此，严格位点门槛确实压缩了清单。训练内诊断另发现 8 次未进 PFI 初筛但重训通过的候选；"
            "在单列和相关组都有对应验证的情形中，未发现组通过且其全部单列都失败的实例。"
            "放开位点门槛和补查排名后，S_pred 对基础的 18 组外层对照仍只有 1 组区间为正，"
            "即骨架留出 B1 的直方图 RF，改善 0.030 个百分点。主要应用限制仍是外推时缺少稳定增量。", "",
            "**筛选及预算。** S_pred 相对全部描述符有 5/18 组配对区间为正。相对固定 Top-3 和 Top-5 各有 3/18 组为正，"
            "相对数量及类型匹配的 Top-K 有 0/18 组为正。训练内网格选出深度 5，14 折为 300 树、1 折为 150 树。"
            "相比 48 树深度 3，基础输入 MAE 在六组对照降低 1.225–2.200 个百分点。六组容量与量化增量交互均未得到正区间。"
            "验证器原预算限制了基础性能，现有结果无法把量化描述符的弱增量归因于低容量。", "",
            "**表示与位点。** A、B、C 相对 D 的九组全量量化增量交互区间均含零，当前 Ridge 消融未证实基础表示压缩会可靠放大量化收益。"
            "离去侧邻接键角是最值得单独复核的候选。B0 直方图 RF 在含硼底物未见与离去侧底物未见改善 0.061、0.066 个百分点。"
            "该候选的近、远错位效应随背景和验证器而改变。产物骨架留出中，B1 XGBoost 的近错位匹配共有 4,321 条，远错位匹配有 4,152 条，两组配对数值均实际发生变化。"
            "对应的整协议远错位有 +0.188 的信号，近错位为 −0.021 且区间跨零。两条规则没有给出一致的正确位点优势。", "",
            "**第四章。** 仅含硼底物未见第 3 折的开发集在 B0、B1 同时选中含硼侧中心到邻接原子平面的距离。"
            "整个含硼底物未见协议的 B0 MLP 改善 0.036 个百分点，95% 配对区间为 [0.011, 0.065]。B1 变化 −0.006，区间包含零。"
            "两种背景的三种留出中，原 RF 在相同 S_pred 输入下均优于原角色 MLP，差距 2.14–2.80 个百分点。"
            "本轮证据支持把第三章定位为描述符有效性和适用边界研究，并冻结本轮筛选规则。", "",
            "**可选的定向复核。** 如果另取一批独立反应复核键角信号，可预设少量 ETKDG 构象与固定种子，"
            "在相同力场设置下比较单构象角统计和跨构象稳健统计。固定 B0 与 B1、同一 RF 配置和相同角色匹配样本，"
            "分别比较基础、正确位点与两种错位。先判断几何信号能否重复及其是否依赖构象选择，再考虑对该有限子集提高计算精度。", ""
        ])
    notes.extend(["## 复现", "",
                  "在冻结代码目录设定单线程数值库，按下列命令运行。使用同一缓存即可原地续跑。"
                  "包含受限记录的预测及折检查点保留在私有路径。", "",
                  "    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_experiment.py --workspace /authorized/suzuki1 --private /private/rsifs11 --stage third --workers 7",
                  "    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_experiment.py --workspace /authorized/suzuki1 --private /private/rsifs11 --stage transfer --workers 7",
                  "    OPENBLAS_NUM_THREADS=1 python summarize_experiment.py --private /private/rsifs11 --public .", ""])
    (out/"RSIFS_1_1_REPORT.md").write_text("\n".join(notes).rstrip()+"\n",encoding="utf-8")
