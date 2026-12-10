# Suzuki1 RSIFS-1.1 实验交接

## 已完成阶段

RSIFS-1.1 实验提交为 `44ea3ce2d8b325c7c1a18f7e267ddbaab59027b5`，基于远端 `main` 的 `c929753faddccc648cfa419908213160816f35a6` 和恢复的 RSIFS-1.0 实验提交。维护分支为 `research/suzuki1-rsifs-1.1`。在云环境无法验证远端分支时，以可离线恢复的 Git bundle 和补丁作为交接载体。

第三章和第四章最小迁移各完成三种结构留出的 15 个外层折。公开汇总记录了 1,848,967 条折外预测的统计，保留了完整的 30 份逐折检查点。下一步可以直接查阅配对结果、撰写适用边界，或使用冻结的第四章接口。批量重算 xTB 和重训已有折都不属于恢复步骤。

- [实验报告](../experiments/suzuki1/role_site_feature_selection_v11/RSIFS_1_1_REPORT.md)
- [实验协议与固定参数](../experiments/suzuki1/role_site_feature_selection_v11/protocol.json)
- [抽样和数据划分审计](../experiments/suzuki1/role_site_feature_selection_v11/audit.json)
- [冻结的第四章开发集特征](../experiments/suzuki1/role_site_feature_selection_v11/chapter4_feature_manifest.json)
- [位点特异性与备选模型配对结果](../experiments/suzuki1/role_site_feature_selection_v11/paired_bootstrap.csv)

## 恢复目录

数据持有人可在个人私有备份目录取得受限归档和恢复清单。私有恢复清单记录授权位置、下载引用及归档 SHA-256。每个归档内另有成员级 SHA-256 和字节数。公开仓库保存协议、划分摘要和允许公开的汇总。

| 私有归档 | 还原到恢复根目录的相对路径 | 验收内容 |
| --- | --- | --- |
| `RSIFS11_private_inputs.tar.gz` | `private/suzuki1/input`、`private/suzuki1/work/pilot` | 实验输入和划分原件 |
| `RSIFS11_private_xTB.tar.gz` | `private/suzuki1/work/quantum_fusion`、`recovery/xtb-6.7.1.tar.xz` | 3,243 份分子缓存、覆盖率和已用 Linux xTB 分发包 |
| `RSIFS11_private_checkpoints.tar.gz` | `private/rsifs11` | 15 个第三章折、15 个迁移折、30 个 B0/B1 中间检查点及运行日志 |
| `RSIFS11_private_OOF.tar.gz` | `private/rsifs11/oof_private.csv.gz` | 完整逐条折外预测 |

本轮未执行 DFT，训练脚本没有保存独立的 MLP 或 RF 权重文件。第四章的持久恢复点是冻结接口、数据、逐折预测与训练参数。如后续实验生成 DFT 缓存或权重，将其作为单独私有归档加入同一清单。

## 恢复与续跑

先在新建目录恢复公开代码。对已有公共仓库的克隆可以用补丁，对离线环境可以直接用 bundle。

```bash
git clone -b research/suzuki1-rsifs-1.1 Suzuki1_RSIFS11_public.bundle thesis-repo
git -C thesis-repo rev-parse HEAD
```

由数据持有人把私有包下载到授权目录，核对私有清单中的归档哈希，再恢复到仓库外的私有目录。

```bash
mkdir -m 700 /authorized/rsifs11-restored
for f in /authorized/downloads/RSIFS11_private_*.tar.gz; do
  python thesis-repo/scripts/backup_private_experiment.py restore \
    --archive "$f" --root /authorized/rsifs11-restored
done
```

恢复程序核对每个成员及已存在的目标文件，保留已核对的同哈希文件。已从持久位置读回并恢复四个私有归档，确认 3,321 个成员在续跑后仍与各自的归档 SHA-256 一致。两章入口各复用 15 个已完成折，实际读取了归档缓存。[恢复验收记录](rsifs11_recovery_verification.json)运行 `verify` 可单独核验每个归档。已有完整折时，直接使用公开的汇总报告。需要从逐条结果复算表格时，从恢复目录另复制一份检查点作为复算输入，汇总入口会重建其私有 OOF 文件。

有缺折时，在与归档一致的环境内指向 `/authorized/rsifs11-restored/private/suzuki1` 和 `/authorized/rsifs11-restored/private/rsifs11`，分别以 `--stage third` 或 `--stage transfer` 运行报告的命令。入口读入冻协议和数据划分，已完整的折按检查点跳过，第三章也能按已保存的 B0 或 B1 接续。第四章选择和预处理继续限于开发集，独立校正池保留。

已用环境为 Linux、Python 3.12、RDKit 2023.9.6、NumPy 1.26.4、SciPy 1.17.1、pandas 2.2.3、scikit-learn 1.6.1、XGBoost 2.1.4、openpyxl 3.1.5、joblib 1.6.0 和 PyTorch 2.6.0+cpu。GFN2-xTB 6.7.1 可执行文件的 SHA-256 为 `debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a`。现有缓存足以读取描述符。需要新增分子时才解开归档的 xTB 分发包并显式配置 `SUZUKI1_XTB_BIN`。

## 每个实验阶段的验收

1. 开始时获取目标上游，核对远端提交、历史报告、输入哈希、划分和可复用缓存。新设独立实验分支。
2. 一个阶段收尾时，从现有实验目录导出协议、验证器参数、随机种子、划分摘要、汇总结果、图表和复现说明。显式复核拟提交路径和待推送历史，排除逐条数据与凭据。
3. 在当前实验分支运行 [阶段提交脚本](../scripts/publish_experiment_checkpoint.py)。脚本先提交显式路径，再推送并用远端分支哈希验证。已有本地提交时使用 `--push-only`。保留返回的实际分支和 SHA。
4. 用 [私有归档脚本](../scripts/backup_private_experiment.py) 按阶段生成受限归档，保存到获授权的私有位置。从该位置重新读取并核对归档哈希。更新恢复清单与交接中的阶段状态、可复用检查点和下一项工作。
5. GitHub 鉴权受阻时，当阶段即保存可恢复的 Git bundle、补丁和公开结果，记录本地 SHA 与未推送状态。共同的仓库分支由远端读回验证后才能标为已推送。
6. 清理临时工作区前，从持久位置核对全部恢复件和清单。将逐条预测、私有原子映射、Reaxys 输入、计算缓存与权重留在批准的私有目录。

阶段提交示例

```bash
python scripts/publish_experiment_checkpoint.py \
  --branch research/suzuki1-rsifs-1.1 \
  --message "Checkpoint reviewed public Suzuki1 results" \
  experiments/suzuki1/role_site_feature_selection_v11 docs/当前论文进度.md
```
