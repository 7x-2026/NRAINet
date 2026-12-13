# ERAINet

ERAINet 在分阶段变化的合成网络环境中评测网络意图编译、派工和联合可行性核验。评测输出是只读环境中的决策、澄清或阻断。

源码整理自 TAPay 的 `research/scic-v2`。12 月 11 日的两组实跑使用的源码提交和快照见结果页。同轮另有三组沿用 12 月 10 日的原批记录。 [最新 150 条对照结果](experiments/historical-results.md)

## 运行配置

| 组 | 最小格式 v2 | SCIC v2 | H2.7 | H3.5 |
|---|---|---|---|---|
| `B000` 纯基线 | 关 | 关 | 关 | 关 |
| `B000_MinimalV2` | 开 | 关 | 关 | 关 |
| `B100_MinimalV2_SCICv2` | 开 | 开 | 关 | 关 |
| `B010_MinimalV2_H2_27` | 开 | 关 | 开 | 关 |
| `B001_MinimalV2_How35` | 开 | 关 | 关 | 开 |
| `B111_SCICv2_H2_27_How35` | 开 | 开 | 开 | 开 |

纯基线暂无同批 150 条成绩。其余五组均使用最小格式 v2。 [组别配置](config/experiment_groups.json)

H2.7 单开负责 E1 来源评估与定向补评。H3.5 单开负责发起当前候选的独立 E1 评估。联开时由 H2.7 派工，H3.5 复用已验收的当前候选证据。运行器随 H3.5 自动启用非法前缀的来源校验。H2.7 的相同拒绝回执复用在其单开和联开时均启用。

## 从哪里读代码

```text
config/                    运行配置、组别和模型档位
datasets/netpolicyshift/   全量样本、冻结测试样本和数据说明
experiments/               评分协议、终端显示规则和历史结果
src/
  network/
    intent/                意图提取、字段校验和编译接口
    dispatch/              候选派工、来源复核和补评
    verification/          环境账本、网络工具和联合可行性
    workflow/              角色提示、单样本运行和脚本回放
  agents/                  多代理协作与消息传递
  language_models/         模型配置、请求、传输和审计
  scoring/                 结果评分与进度指标
  experiments/             批次工作器和运行记录
scripts/                   批次准备、执行、查看和续跑
provenance/                源码清单、历史来源和许可
tests/                     网络行为、批次执行、模型接入、评分和源码校验
```

| 阅读顺序 | 文件 |
|---|---|
| 六种配置如何冻结成批次 | [命令行](scripts/run_experiment_terminal.py) · [批次准备与执行](scripts/batch_runner.py) · [批次记录](scripts/batch_records.py) |
| 单条样本如何进入各模块 | [运行器](src/network/workflow/case_runner.py) · [模块装配](src/network/workflow/component_setup.py) |
| 网络角色、工具与最小格式 | [角色定义](src/network/roles.py) · [网络工具](src/network/verification/tools.py) · [网络提示](src/network/workflow/team_prompts.py) |
| 三个模块的主要实现 | [SCIC v2](src/network/intent/compiler.py) · [H2.7](src/network/dispatch/dispatcher.py) · [H3.5](src/network/verification/joint_feasibility.py) |
| 样本加载与评分 | [数据说明](datasets/netpolicyshift/README.md) · [评分器](src/scoring/fixed_metrics_v1.py) · [冻结指标定义](experiments/protocols/evaluation_v1/protocol.json) |

## 离线准备

在 Git 检出目录中用 Python 3.11 环境安装 `requirements.txt`。下面的命令用 1,000 条 NetPolicyShift 输入准备纯基线，生成冻结批次时无模型调用。

```bash
python scripts/run_experiment_terminal.py --prepare \
  --input datasets/netpolicyshift/network_1000.jsonl \
  --group B000 --llm-mode official
```

使用同一批 150 条测试样本准备最新对照的五组配置。 [冻结输入](datasets/netpolicyshift/test_150.jsonl)

```bash
python scripts/run_experiment_terminal.py --prepare \
  --input datasets/netpolicyshift/test_150.jsonl \
  --llm-mode official
```

新批次保存于 `outputs/erainet_<组别或comparison>_<模式>_<YYYYMMDD_HHMMSS>/`，时间为北京时间。

经授权的真实运行使用 `--execute --batch <已准备目录>`。凭据从本地环境或配置读取。自定义模型配置的 `base_url` 使用 HTTPS。 [运行配置](config/runtime.ini) · [公开模型参数](config/llm_profiles.ini) · [自定义模型示例](config/custom_llm.example.ini)

使用 `--watch <批次目录> --once` 查看一次进度。ERAINet 批次续跑前可用 `--resume <批次目录> --dry-run` 核对待完成样本。源码或解释器变更后，在目标检出中重新准备批次。 [TAPay 原批次归档位置](experiments/historical-results.md#本地归档)

离线回归入口为 `python -m unittest discover -s tests`。回归测试同时核对当前 `src/` 下 Python 源码的清单覆盖范围和文件哈希。 [当前源码清单](provenance/source_manifest.json) · [历史来源清单](provenance/legacy_source_manifest.json) · [TalkHier 许可](provenance/talkhier_license.txt)
