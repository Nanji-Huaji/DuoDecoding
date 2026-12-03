# 解码模式索引：从论文方法名找到实现和测试

要复现实验，先看[实验入口](<experiments.md>)；要追踪一次解码调用，先看[仓库结构](<architecture.md>)。这里回答三个问题：配置里填哪个 `eval_mode`、它落到哪段实现、它是否属于论文主表。

当前注册表有 25 个名称，对应 18 个实现。主表只选下面五种。第一列先列矩阵实际使用的名称，再列指向同一函数的别名；别名不算另一种方法。

## `main46`：五种默认方法

| 方法与注册名 | 模型和方法特征 | 实现；先看的测试 |
|---|---|---|
| DSD：`dist_spec`、`dsd` | 双模型；矩阵用端侧小模型起草，按完整概率行计费 | [分布式双模型实现](<../src/baselines/dual.py>)；[Target 放置](<../test/test_dsd_target_placement.py>) |
| DSSD：`dist_split_spec`、`dssd` | 双模型；矩阵用中间模型起草，拒绝时的下行载荷与 DSD 不同 | [分布式双模型实现](<../src/baselines/dual.py>)；[DSSD 载荷](<../test/test_dssd_payload.py>) |
| CUHLM：`uncertainty_decoding`、`cuhlm` | 双模型；不确定度决定是否调用 Target | [CUHLM](<../src/baselines/cuhlm.py>)；[CPU 行为测试](<../test/test_cuhlm_cpu_contracts.py>) |
| TK-SLT：`tk_slt`、`tkslt` | 双模型；上行传稀疏概率值，无 RL 或验收头 | [TK-SLT](<../src/baselines/tk_slt.py>)；[CPU 行为测试](<../test/test_tk_slt_cpu_contracts.py>) |
| CEE-SD：`adaptive_tridecoding`、`cee_sd` | Little→Draft→Target；完整方法用两级 RL 和两个验收头 | [CEE-SD](<../src/baselines/cee.py>)；[解码行为测试](<../test/test_cee_sd_contracts.py>) |

各方法的窗口、top-k 和通信计费见[实验协议](<protocol.md>)。不要为了“统一条件”把 CEE-SD 的压缩参数也套给 DSD。

## 组合与消融：不能互换的对照

| 注册名 | 与完整方法的关系 | 实现与核对入口 |
|---|---|---|
| `tridecoding` | 论文 Static：走当前 CEE-SD 验证路径，关 RL 和验收头，使用固定窗口与 top-k。它同时改变两项机制，不能单独归因给验收头。 | [Static 包装入口](<../src/baselines/cee.py#L58-L100>)；[能力声明测试](<../test/test_mode_features.py>) |
| `cee_sd_no_arp` | 当前无 ARP 消融：保留 RL top-k，关闭验收头。不是 Static。 | [无 ARP 包装入口](<../src/baselines/cee.py#L101-L138>)；[能力声明测试](<../test/test_mode_features.py>) |
| `cee_sd_opportunistic` | CEE-SD 的机会式变体，不是主表中的完整方法 | [CEE 实现](<../src/baselines/cee.py>)；[注册与能力一致性](<../test/test_mode_features_registry.py>) |
| `cee_cuhlm` | 三级组合；外层对单个候选采用 CUHLM 规则，不能与独立 CUHLM 合并成一行 | [CEE-CUHLM](<../src/baselines/cee_cuhlm.py>)；[外层行为测试](<../test/test_cee_cuhlm_contracts.py>) |
| `cee_dsd`、`cee_dssd` | 两个不同的三级组合，不是别名。分别把内层生成接到 DSD、DSSD 外层。 | [两种组合的实现](<../src/baselines/cee_distributed.py>)；[CEE 回归测试](<../test/test_cee_refactor.py>) |

`cee-plus46` 选择后三种组合方法（CEE-CUHLM、CEE-DSD、CEE-DSSD）。[能力表](<../src/mode_features.py>)描述一个模式支持哪些模型、RL 和验收头，不表示每个阶段都启用它们。判断一行实际需要的权重，要看[阶段配置](<../src/experiments/matrix.py>)和该行预检；例如 `cee-plus46` 不开启 RL adapter。

## 可选方法、参考线和兼容入口

| 注册名 | 何时使用 | 实现与核对入口 |
|---|---|---|
| `specedge` | 可选双模型单请求链；双向只传 token ID。不使用 RL 或验收头，不在 `main46`。 | [SpecEdge](<../src/baselines/specedge.py>)；[token 传输测试](<../test/test_specedge.py>) |
| `adaptive_decoding` | 独立双模型方法，支持主 RL 和 Draft→Target 验收头；不是三级 CEE 的消融 | [双模型自适应解码](<../src/baselines/adaptive.py>)；[轮次测试](<../test/test_adaptive_decoding_rounds.py>) |
| `sd` | 标准双模型投机解码 | [标准 SD](<../src/dual_decoding.py>)；[能力与注册](<../test/test_mode_features_registry.py>) |
| `small`、`large` | 共用自回归函数，分别选择小模型或大模型。`quality` 矩阵中的 Target 自回归参考用 `large`。 | [自回归采样](<../src/autoregressive.py>)；[角色声明](<../src/mode_features.py>) |
| `target_only` | 三级模型路径里的 Target-only 对照。只有 Target 解码，但加载入口不是 `large`，不要当别名。 | [三级对照入口](<../src/baselines/core.py>)；[角色声明](<../src/mode_features.py>) |
| `ceesd_without_arp`、`ceesd_w/o_arp` | 旧无 ARP 路径的两种拼写。读历史结果时保留原名；做新消融用 `cee_sd_no_arp`。 | [兼容入口](<../src/baselines/core.py>)、[旧实现](<../src/legacy/ceesd_without_arp.py>)；[兼容提示测试](<../test/test_legacy_modes.py>) |
| `speculative_decoding_with_bandwidth` | 历史带宽感知 SD；不是主表 DSD 的别名 | [旧带宽实现](<../src/legacy/bandwidth_sd.py>)；[能力与注册](<../test/test_mode_features_registry.py>) |

表中标成“能力”或“注册”的测试只核对角色或路由，不证明解码输出相同。新增注册名时，更新本页，并运行[模式索引覆盖测试](<../test/test_legacy_modes.py#L47-L58>)：它从固定路径读取本页，逐项检查注册名是否用反引号列出。
