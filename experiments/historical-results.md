# 最新 150 条对照结果

2026-12-11 00:54:52（北京时间），模型 `deepseek-flash`。两组实跑，三组沿用 12 月 10 日同样本的成绩。五组共 750 条终止记录，使用相同的冻结输入、评分协议和任务成功条件。

| 配置 | 记录 | Accuracy | Precision | Recall | F1 | TSR | 全样本 TSR | FER | NCR | 模型调用次数 | Token 花费 | 分母 | 原组别 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 基线＋最小格式 v2 | 沿用 | 81.89% | 85.32% | 80.62% | 82.41% | 74.80% | 63.33%（95/150） | 20.00% | 84.67% | 5,938 | 49,202,837 | 127/150 · 127 / 70 | `B000_MinimalV2` |
| 最小格式 v2＋SCIC v2 | 本轮实跑 | 85.48% | 88.52% | 86.19% | 86.67% | 85.48% | 70.67%（106/150） | 20.29% | 82.67% | 5,852 | 60,585,998 | 124/150 · 124 / 69 | `B100_MinimalV2_SCICv2` |
| 最小格式 v2＋H2.7 | 沿用 | 87.27% | 92.93% | 88.33% | 88.97% | 85.45% | 62.67%（94/150） | 24.14% | 73.33% | 3,964 | 18,291,002 | 110/150 · 110 / 58 | `B010_MinimalV2_H2_27` |
| 最小格式 v2＋H3.5 | 沿用 | 100.00% | 100.00% | 100.00% | 100.00% | 99.08% | 72.00%（108/150） | 0.00% | 72.67% | 5,228 | 28,045,465（5,227/5,228） | 109/150 · 109 / 64 | `B001_MinimalV2_How35` |
| 三合一 · 最小格式 v2＋SCIC v2＋H2.7＋H3.5 | 本轮实跑 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 92.67%（139/150） | 0.00% | 92.67% | 4,005 | 23,752,554 | 139/150 · 139 / 77 | `B111_SCICv2_H2_27_How35` |

分母列顺序为正常／分配、TSR、FER。TSR 按正常完成且有任务参考的样本计算。全样本 TSR 的分母为该组全部 150 条。模型调用数含中断尝试的启动事件。Token 花费括号内为回传用量的 HTTP 请求数／总请求数。

## 冻结输入

150 条样本按 0、1、2 次更新分别抽取 45、75、30 条。两批输入逐字节一致。用仓库内的冻结输入可离线准备同样本的新对照。 [运行命令](../README.md#离线准备)

| 文件 | SHA-256 |
|---|---|
| [150 条冻结输入](../datasets/netpolicyshift/test_150.jsonl) | `f57367409b4faa43ef6b87bafcc3fdfdda75840aa0e4282c94422b473a9a3fb4` |
| [评分协议](protocols/evaluation_v1/protocol.json) | `1a746d3dfe38579d8670854194d5af6f206b9e2f7d753626dc6167e9d443018a` |
| [任务成功条件](protocols/task_success_conditions.json) | `3b02ea3fe6a27918a541c0c08d428d01db0b20b14adc45aa6719fa68957254ca` |

## 本地归档

本地 `outputs/results.md` 展示「2026-12-11 00:54:52 · 每组 150 条」的五组对照。原总表保存在 `outputs/netpolicyshift_test150_archive/results.md`，SHA-256 为 `121442dae36a234f53840d8afb80dd1010ba8774b815afa1786c6669b22aefd5`。200 条父批、抽样后的 150 条续跑和最新的两组实跑均归入同一目录。可用 `--watch <批次目录> --once` 按原样本定义和评分实现核对逐例记录。

| 来源 | 相对于项目根目录的批次路径 |
|---|---|
| 12 月 11 日两组实跑 | `outputs/netpolicyshift_test150_archive/netpolicyshift_test150_scic_v2_official_20261210_184630/minimal_format_scic_v2_h2_7_how3_5_official_20261210_184630/` |
| 12 月 10 日三组沿用结果的来源批次 | `outputs/netpolicyshift_test150_archive/netconfeval_v02_test150_h27_h35_official_20261209_232006/minimal_format_h2_7_how3_5_official_20261209_232108/` |
| 12 月 9 日 200 条父批 | `outputs/netpolicyshift_test150_archive/netconfeval_v02_test200_h27_h35_official_20261209_223536/minimal_format_h2_7_how3_5_official_20261209_223612/` |

两份 150 条批次的 `results.md` 和 `comparison.json` 记录原指标。12 月 10 日批次上一级的 `selection.json` 记录抽样，批次内的 `terminal_sources.json` 记录逐例预测来源及 SHA-256。最新对照沿用的基线、H2.7 和 H3.5 组分别有 5、34、23 条记录来自 200 条父批。原审计符号链接保留 TAPay 的绝对目标。可在本地归档目录内按原 TAPay `outputs/` 的相对路径找到对应文件。

新批次的模型提示与轨迹使用网络角色名。上表中的原跑成绩和逐例角色名来自历史归档。

12 月 11 日批次的 `source_identity.json` 记录了原分支 `research/scic-v2`、原提交 `97611deebab4482783bc424c886e6583cd343d04`，以及 `source_snapshot.tar` 内 119 个文件的 SHA-256。源码快照的 SHA-256 为 `4c94227a0a53c1f8c6fc032ff62df122b751be53fbecfb81b8561a95964d90a4`。导入时记载的原 Git 树为 `87f992c67b6a9f2530ef3abfa5722f218c327212`，当前本地 Git 对象库无法独立核验该树。12 月 10 日来源批次的原源码标识为 `research/seven-metric-report@db6353a`，可用该批次的快照和清单做文件级核对。
