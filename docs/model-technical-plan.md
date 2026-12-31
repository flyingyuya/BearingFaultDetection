# 轴承故障检测：模型技术方案与基线对比计划

本文整理当前仓库中可运行设计的代码事实、尚未验证的假设，以及后续模型与预处理对比方案。**完整基线比较尚未完成；B0–B2 已有固定时间块验证结果，B3 另有一次 test 评估，不据此声称跨记录泛化。**

## 0. 当前实现进度

- `Datasets/CWRU/` 下是原始 `.mat` 文件；raw-STFT 缓存已生成在 `Datasets/ProcessedCWRU_py/raw-stft/`。
- 当前任务选中的 10 个 DE 信号字段均已确认存在。故障类原始长度约为 121k–123k，正常类约 244k；原 MATLAB 入口只取每类前 119,808 点。
- 旧 [`dataset.py`](../archive/legacy/datasets/dataset.py) 和 [`utils.py`](../archive/legacy/datasets/utils.py) 不属于当前训练路径，已移入归档。当前 CWRU 读取、缓存和预处理代码集中在 [`data/cwru/`](../data/cwru/)。
- [`data/cwru/pipeline.py`](../data/cwru/pipeline.py) 和 [`data/cwru/preprocess.py`](../data/cwru/preprocess.py) 按原始时间范围先拆分再切窗，支持 raw-STFT 和 Python ICEEMDAN-STFT 缓存；STFT 归一化参数只从训练特征拟合。默认 4,096 点窗口、2,048 点步长、70/15/15 时间块拆分、边界总隔离 4,096 点；当前每类生成 38/5/6 个 train/validation/test 窗口。该拆分仍是同一采集记录内的时间块留出，不等于独立轴承/独立采集测试。
- [`data/cwru/iceemdan.py`](../data/cwru/iceemdan.py) 实现可固定随机种子的 Python ICEEMDAN/EMD；其三次样条及边界处理不保证与 MATLAB `emd.m` 数值等价。真实数据低预算（1 realization、20 次迭代、2 IMF）ICEEMDAN-STFT 缓存和双通道 KAT 推理已验证；这不是正式参数的性能或速度结论。
- [`experiments/cwru/train.py`](../experiments/cwru/train.py) 已切换到缓存数据集并只用 train/validation；KAT-Tiny raw-STFT 已完成 50 epoch 训练，验证集 Top-1 为 100%，最佳 checkpoint 为 epoch 3。根目录 [`train.py`](../train.py) 保留兼容入口。
- [`data/cwru/evaluate.py`](../data/cwru/evaluate.py) 对冻结 checkpoint 的 test split 做过一次评估：60/60 正确，Top-1、balanced accuracy、macro-F1 均为 100%，每类 6 个样本；根目录 [`evaluate_cwru.py`](../evaluate_cwru.py) 保留兼容入口。此 test split 仍来自同一采集记录的时间块，不能代表跨轴承/跨采集泛化，也不再用于调参。
- 2026-12-29 使用未参与训练/调参的 CWRU `1772 RPM` 记录做过一次跨转速评估：KAT-Tiny accuracy 83.68%；B2 ResNet-18 三个 checkpoint accuracy 为 66.49%/70.00%/63.68%，均值 66.73% ± 3.16%（样本标准差）。评估使用 570 个重叠窗口（每类 57 个），但实际只有每类一条采集记录；这不是 570 个独立试验。
- 1750/1730 RPM 已纳入一次冻结模型的留出评估。多工况训练后，ResNet-18 在 1750/1730 RPM 的三种子 Accuracy 均值分别为 96.20% ± 4.50% 和 94.09% ± 4.99%；KAT-Tiny 分别为 75.96% ± 1.98% 和 73.39% ± 18.74%。这些速度现在也已查看，不能再作为新的最终 holdout。
- [`tests/cwru/`](../tests/cwru/) 覆盖原始 MAT 读取、类标签顺序、时间窗口不跨集合、归一化、STFT 和 test 指标。
- [`pyproject.toml`](../pyproject.toml) 与 `uv.lock` 已声明并锁定运行验证过的 `timm`、`PyYAML` 依赖；新缓存链路不依赖 `h5py`。
- **尚未完成：** B0–B2 已完成固定 train/validation 时间块上的基线实验，但都来自同一组原始记录，不能证明独立记录泛化；当前 test 不参与这些实验。未用正式 ICEEMDAN 参数处理全量数据，B4 尚未运行，KAT 尚未做多随机种子复跑，因此完整比较仍未完成。

## 1. 当前项目范围与数据流

当前 CWRU 训练实验使用 [`data/cwru/dataset.py`](../data/cwru/dataset.py) 读取预处理缓存。训练实现暂位于 [`experiments/cwru/train.py`](../experiments/cwru/train.py)，根目录 [`train.py`](../train.py) 仅保留兼容入口。任务选择 `12DriveEndFault` 和 `NormalBaseline`、1797 RPM、0.007/0.014/0.021 英寸故障尺寸，以及正常、滚动体、内圈和外圈故障，共 10 类。

旧 MATLAB 链路（仅作历史记录）会先全局归一化再运行 ICEEMDAN，并将复数 STFT 写入 `.mat`；旧训练端读取 IMF 实/虚部作为图像通道。当前可从原始文件运行的新链路为：

```text
CWRU .mat (DE_time)
  -> 每类取前 119,808 个采样点
  -> 在原始时间轴按 70/15/15 划分并隔离边界，再切 4,096 点窗口
  -> raw-STFT：log 幅值 STFT，1 x 256 x 128
     或 ICEEMDAN-STFT：固定 IMF 数，按 IMF 输出 log 幅值通道
  -> 只用训练特征拟合逐通道均值/标准差，保存 train/validation/test 缓存
  -> KAT-Tiny 输入 256 x 128，10 类
```

代码依据：旧链路见 [`ICEEMDAN/main.m`](../ICEEMDAN/main.m)、[`ICEEMDAN/DataLoad.m`](../ICEEMDAN/DataLoad.m)、[`ICEEMDAN/DataSave.m`](../ICEEMDAN/DataSave.m)；新链路见 [`data/cwru/`](../data/cwru/)、[`experiments/cwru/train.py`](../experiments/cwru/train.py) 和 [`models/kavisiontransformer.py`](../models/kavisiontransformer.py)。

### 当前 KAT 模型规格

新启动脚本 [`scripts/cwru/train_kat_raw_stft.sh`](../scripts/cwru/train_kat_raw_stft.sh) 调用 `kat_tiny_swish_patch16_256x128`：输入 1×256×128，patch 大小 16，embedding 维度 192，4 层、4 头；Transformer 的 MLP 使用仓库中的 `KAN` 和 `KAT_Group` 有理激活，输出 10 类。模型定义见 [`models/kavisiontransformer.py`](../models/kavisiontransformer.py)。仅当前使用的架构保留在 `models/`，旧模型已归档。

旧 [`archive/legacy/scripts/train_kat_tiny_1x32.sh`](../archive/legacy/scripts/train_kat_tiny_1x32.sh) 配置为 30 通道、batch size 4 和 50 epochs，但依赖旧 IMF 实/虚部布局。新 [`scripts/cwru/train_kat_raw_stft.sh`](../scripts/cwru/train_kat_raw_stft.sh) 使用 1 通道 raw-STFT、batch size 32、AdamW、学习率 1e-3 和 50 epochs，从头训练。

旧 Small/Base 脚本的通道数和 IMF 配置不一致，现已移入 [`archive/legacy/scripts/`](../archive/legacy/scripts/)；不要用于当前缓存管线。

### 代码组织

- CWRU 专用数据读取、预处理、ICEEMDAN 和测试评估集中在 [`data/cwru/`](../data/cwru/)；CWRU 训练实验位于 [`experiments/cwru/`](../experiments/cwru/)。
- 当前模型定义集中在 [`models/`](../models/)，CWRU 下载和训练启动脚本集中在 [`scripts/cwru/`](../scripts/cwru/)。
- 根目录的 `train.py`、`preprocess_cwru.py` 和 `evaluate_cwru.py` 仅为兼容入口；确认未被当前管线使用的旧实现移至 [`archive/legacy/`](../archive/legacy/) 而非删除。此轮保持训练实现原样，通用训练引擎拆分留待后续。
- 下载其他 CWRU 转速/测点可运行 `uv run --frozen python scripts/cwru/download_raw.py --experiments 12DriveEndFault --rpms 1797 1772 --data-dir Datasets`；支持 12 kHz DE、12 kHz FE、48 kHz DE 以及 1797/1772/1750/1730 RPM。该脚本会下载所选实验与转速的故障数据以及对应 NormalBaseline 记录。

## 2. 现状与优先风险

| 优先级 | 代码现状 | 影响与处理建议 |
|---|---|---|
| P0 | 旧 `STFTDataset` 已归档；当前 CWRU 缓存先在原始时间轴拆分，再切窗。 | 当前每类仍只有一个采集文件，时间块留出只能评估同记录泛化；外部测试仍需独立采集记录/工况。 |
| P0 | 训练入口只读取 train/validation；[`data/cwru/evaluate.py`](../data/cwru/evaluate.py) 单独读取 test split。 | 当前 test checkpoint 已评估一次，不再用于调参。后续要反复比较模型，应增加新的独立采集 holdout。 |
| P0 | 新 raw-STFT 和 ICEEMDAN-STFT 特征归一化只从训练特征拟合并保存在缓存中。 | 旧 MATLAB 全数据归一化流程仍有泄漏风险，不应复用；任何新预处理/基线必须继续遵守训练统计量只由 train 拟合的约束。 |
| P0 | 新 ICEEMDAN 缓存固定 IMF 通道数，不足时补零，并在元数据记录各 split 的 IMF 数；低预算流程已通过真实数据 smoke test。 | MATLAB `emd.m` 数值一致性未验证，正式参数的耗时也未测；结果应标注 Python ICEEMDAN 实现，不能声称逐值复现 MATLAB。 |
| P0 | 新 raw-STFT KAT 配置为单通道；ICEEMDAN-STFT 通道数由 `n_imfs` 决定，训练输入尺寸必须与缓存相符。 | 已归档的 Tiny/Small/Base 脚本有输入通道不匹配，不适用于新缓存管线；逐通道统计由训练特征生成。 |
| P1 | ICEEMDAN 默认 200 次噪声实现和最多 500 次筛分迭代，正式全量运行尚未进行。 | 低预算烟测只证明代码链路可运行，不用于替代正式参数或作性能结论；先跑 raw-STFT 基线，再决定是否付出完整分解成本。 |
| P1 | 训练验证目前报告 loss、top-1、top-5；没有宏平均 F1、平衡准确率或混淆矩阵汇总。 | 类别不平衡时 top-1 不够；top-5 对 10 类问题区分力较弱。增加每类 precision/recall/F1、macro-F1、balanced accuracy 和混淆矩阵。 |
| P1 | `timm`、`PyYAML` 已加入 [`pyproject.toml`](../pyproject.toml) 并锁入 `uv.lock`；新缓存路径不需要 `h5py`。 | 本地 KAT rational 模块仍随仓库代码使用；依赖同步后需在全新环境继续验证可复现安装。 |

## 3. 推荐实验协议

1. **冻结任务定义。** 第一阶段只做当前 CWRU 10 类设置：DE 传感器、1797 RPM、同一故障尺寸范围。该设置不能据此宣称跨转速、跨负载或跨数据集泛化。
2. **先拆分再切窗。** 优先按独立采集文件/运行记录分组；当前每类只有一条长记录，因此采用记录内连续时间块拆分，并在边界设置 4,096 点隔离区。缓存中的 `split_manifest.json` 记录每条源文件、信号长度、train/validation/test 半开区间和每个窗口起点；全部模型复用同一份清单。该方式隔离了重叠窗口，但不是独立采集记录级泛化验证。
3. **归一化无泄漏。** 标准化参数只从训练分区估计；验证和测试只应用训练参数。若预处理本身为逐记录归一化，须明确这属于输入变换并记录是否会使用整个待测记录。
4. **固定评估集。** 验证集做模型选择，测试集不参与调参。报告至少 3 个随机种子的均值和标准差；尽量用分组/分层分割维持各类覆盖。
5. **统一训练预算。** 固定输入、采样范围、分割、停止准则和调参预算；对比模型按验证集选择超参数，而不是让不同模型共享未经验证的同一组超参数。保存配置、依赖、数据清单、随机种子、最佳 checkpoint 和训练日志。
6. **报告指标。** Accuracy、balanced accuracy、macro-F1、每类 precision/recall/F1、混淆矩阵；同时报告参数量、推理延迟、训练时长和显存峰值。最终测试指标只报告一次冻结模型的结果。

## 4. 基线与消融矩阵

下表是建议的实验计划，不是已有结果。各路线必须使用同一数据划分；使用特征图的模型统一输入尺寸及训练数据归一化。

| ID | 方案 | 回答的问题 | 状态/结果 |
|---|---|---|---|
| B0 | 11 个时域统计量 + 训练集 StandardScaler + 固定 RBF-SVM（C=1，gamma=scale） | 小样本传统特征基线是否已足以完成任务？ | 验证集 accuracy 98.0%，macro-F1 97.98%；1 次确定性运行，不读取 test |
| B1 | 原始振动片段 + 轻量 1D CNN | 不做时频变换/ICEEMDAN 时，端到端时序模型表现如何？ | 3 个初始化种子，验证集 accuracy / balanced accuracy / macro-F1 均为 100% ± 0%；不读取 test |
| B2 | raw-STFT + ResNet-18 | 常见 2D CNN 是否比当前复杂 KAT 更稳、更省资源？ | 3 个种子，验证集 accuracy / balanced accuracy / macro-F1 均为 100% ± 0%；不读取 test |
| B3 | 相同 STFT 输入 + KAT-Tiny（256×128） | 当前 KAT 在固定时间块划分下的表现如何？ | 单次运行：test 60/60 正确，Top-1 / balanced accuracy / macro-F1 均 100%；每类仅 6 个窗口，不代表独立采集泛化 |
| B4 | 同一 Transformer 主干，将 KAN/KAT 模块替换为标准 MLP/GELU | 性能来自 Transformer 结构还是 KAN/KAT 激活？ | 三个种子：B3/B4 validation accuracy、balanced accuracy、macro-F1 均 100% ± 0%；B4 参数 1,856,074；与 B3 几乎无差别，不支持单凭这组小验证集声称 KAT activation 有增益 |
| A1 | 同一分类器分别输入 raw-STFT、固定 filterbank-STFT、FMD-CWT、ICEEMDAN-STFT | 特征变换是否有稳定收益？ | filterbank 和 FMD-CWT 多 RPM 对照均未优于 raw-STFT；ICEEMDAN 正式对照按用户决定暂缓 |
| A2 | 对 B3 改变 IMF 数、实虚部/幅值表示及统一的通道规则 | IMF 个数和表示方式是否是效果瓶颈？ | 依赖 A1 的正式分解缓存，按用户决定暂缓 |

结果记录模板：

| ID | Split/seed | Accuracy | Balanced Acc. | Macro-F1 | 每类结果/混淆矩阵 | 参数量 | 推理延迟 | 备注 |
|---|---|---:|---:|---:|---|---:|---:|---|
| B0 | 固定时间块 / 确定性 | 98.0% | 98.0% | 97.98% | 50 个验证窗中错 1 个：Ball_021 预测为 OuterRace6_014 | —（219 个支持向量） | 未做正式基准 | 11 个统计量；test 未读取 |
| B1 | 固定时间块 / seeds 42, 43, 44 | 100% ± 0% | 100% ± 0% | 100% ± 0% | 三个种子的 50 窗验证混淆矩阵均为对角矩阵 | 23,130 | 未测 | 1D CNN；每次按验证 accuracy 选 epoch（7、11、11）；test 未读取 |
| B2 | 固定时间块 / seeds 42, 43, 44 | 100% ± 0% | 100% ± 0% | 100% ± 0% | 三个种子的 50 窗验证混淆矩阵均为对角矩阵 | 11,175,370 | 未测 | ResNet-18；最佳 epoch 均为 4；比 KAT-Tiny 参数多；test 未读取 |
| B3 | 固定时间块 / seed 42 | 100% | 100% | 100% | 60 个样本全对；每类 6 个 | 1.86M | 未测 | 单次 test 评估；不作跨记录泛化结论 |
| B4 | 固定时间块 / seeds 42, 43, 44 | 100% ± 0% | 100% ± 0% | 100% ± 0% | 每个 seed 的 50 窗验证集均全对 | 1,856,074 | 0.285 ms/sample（RTX 3050，batch 32） | GELU MLP；显存峰值 56.50 MiB；test 未读取 |
| A1 | 多 RPM 留出 / 3 seeds | 见 5.2、5.3 | 见 5.2、5.3 | 见 5.2、5.3 | 固定 filterbank 和 FMD-CWT 均未优于 raw-STFT；ICEEMDAN 未运行正式对照 | — | — | 1750/1730 已查看，仅作探索性复用 |
| A2 | 暂缓 | — | — | — | — | — | — | ICEEMDAN IMF 数/表示消融尚未完成 |

### 4.1 跨转速泛化：1797 → 1772 RPM

在 1797 RPM 训练数据上冻结模型后，用 CWRU 12 kHz DE 的 1772 RPM 全记录做一次外部工况评估。评估覆盖 Normal、Ball、InnerRace 和 OuterRace6 在 0.007/0.014/0.021 英寸下的 10 类；每类按 4,096 点窗口、2,048 点步长生成 57 个窗口，总计 570 个窗口。窗口特征使用与训练相同的 raw-STFT 参数，并直接套用 1797 RPM 训练集拟合的均值和标准差；没有在 1772 RPM 上重新拟合归一化或选择 checkpoint。

| 冻结模型 | Accuracy / Balanced accuracy | Macro-F1 | 主要错误模式 |
|---|---:|---:|---|
| KAT-Tiny，epoch 3 checkpoint | 83.68% | 84.11% | Ball 各故障尺寸之间混淆明显，尤其 0.007/0.014 与 0.021 英寸 |
| ResNet-18 seed 42 | 66.49% | 63.62% | Ball_007 和 InnerRace_014 全部误判为 Ball_014 |
| ResNet-18 seed 43 | 70.00% | 64.00% | Ball_007、InnerRace_014、Ball_021 全部误判为 Ball_014 |
| ResNet-18 seed 44 | 63.68% | 60.39% | InnerRace_014 全部误判为 Ball_014，另有多类混淆 |
| ResNet-18 seeds 42/43/44 均值 ± 样本标准差 | 66.73% ± 3.16% | 62.67% ± 1.98% | 初始化变化下表现不稳定 |

结果表明，同转速时间块验证集上的满分没有转化为同等的跨转速表现。该结果仅覆盖 1772 RPM 的每类一条采集记录；57 个窗口有 50% 重叠，不能当成 57 次独立采集。此次评估结果已经查看，不应再用 1772 RPM 反复调参或选择模型；下一次模型迭代应另找未使用的转速/负载/采集记录，或使用严格按记录分组的验证方案。当前仅对 KAT 和 B2 的冻结 checkpoint 做了外部评估，B0/B1 没有保存可复用 checkpoint，未纳入本次对比。

报告保存在 `output/cwru_generalization_1772/`，运行入口为 [`experiments/cwru/evaluate_rpm_generalization.py`](../experiments/cwru/evaluate_rpm_generalization.py)。脚本只使用 1797 RPM 训练缓存中的归一化统计和类别定义，并拒绝将训练缓存里已有的 RPM 当作 holdout。

### 4.2 后续泛化改进路线

1797→1772 评估同时改变了转速和原始采集文件，因此只能说明“跨转速/跨记录联合分布”有落差，不能单独断定原因是转速。多工况模型在本轮 1750/1730 留出集上分数较高，但 RPM 与训练设置都不同于此前的 1797→1772 试验，不能把差异单独归因于增加训练转速；需要在相同数据协议下做受控消融。1750/1730 结果已经查看，不能继续充当未触碰的最终 holdout。

1. **已完成：补充多转速记录。** 1797/1772 用作开发 RPM，1750/1730 用作一次性留出 RPM。因为结果已查看，未来的最终结论需要另一批未查看的记录或新数据集。
2. **已完成：多 RPM 预处理与训练缓存。** [`data/cwru/preprocess.py`](../data/cwru/preprocess.py) 支持 `--rpms`，按各记录先拆分再切窗；1797 和 1772 分别各有 380/50/60 个 train/validation/test 窗口。两种 RPM 的 train 窗合并拟合归一化；缓存输出到 `Datasets/ProcessedCWRU_py/development/raw-stft-rpm-1797-1772/`，训练只读 train/validation，不使用缓存 test。
3. **谨慎解读留出结果。** 每个留出转速每类一条原始记录；每条记录生成 57 个有 50% 重叠的窗口。因此每个转速 570 个窗口不是 570 次独立采集，也不能估计记录间方差。1750 RPM 的 `Normal.mat` 含有 `X098_DE_time` 与 `X099_DE_time`；前者与 1772 RPM 正常信号完全相同，数据加载器现在按 RPM 选 `X099_DE_time`，避免把重复的 1772 记录误当 1750 正常样本。
4. **下一轮再做增强。** 在 1797/1772 开发协议上逐项测试幅值缩放、加性噪声、时间平移，以及保持物理意义的转速/频率扰动；每次只改一类因素。可进一步评估按转轴角度重采样（order tracking），但需有可信转速信息。不要直接对频谱图做任意几何变换，也不要用已经查看过的 1750/1730 分数选择增强参数。
5. **ResNet RPM 组成与 B3/B4 结构对照已完成，结论仍有限。** KAT 与 ResNet 多 RPM 留出评估各使用三个初始化种子；ResNet 在 1750/1730 RPM 均值更高，但样本很少且 seed 波动明显，不能据此声称普遍优于 KAT。ResNet 的单/双 RPM 训练组成比较见 4.4，KAT-Tiny 与 GELU-MLP 比较见 4.5；两者都受固定时间块验证集小且饱和的限制，不能支撑方法优越性结论。若应用不要求故障尺寸识别，可另行定义更粗的类别任务，但不可与当前 10 类结果混为一谈。

**当前工作范围：** 按用户决定暂缓新的泛化评估和完整 ICEEMDAN 消融。B4 结构控制与 split manifest 已完成；1750/1730 和已查看的 test 结果均不得用于模型选择。

### 4.3 多工况训练后留出 RPM 评估：1797+1772 → 1750/1730

在 1797+1772 的多工况缓存上，KAT-Tiny 和 ResNet-18 各训练 seeds 42/43/44，固定 50 epochs；六个模型在混合的 1797/1772 时间块 validation（100 窗）上都达到 100% accuracy。随后冻结六个 checkpoint，在 1750 和 1730 RPM 各评估一次；每个转速每类 57 窗，总计 570 窗，应用多工况 train split 拟合的统一归一化统计。所有模型的每类支持数相同，因此 accuracy 与 balanced accuracy 相同。

| 留出 RPM | 模型 | Accuracy / Balanced accuracy | Macro-F1 |
|---|---|---:|---:|
| 1750 | KAT-Tiny，seeds 42/43/44 | 75.96% ± 1.98% | 71.18% ± 4.92% |
| 1750 | ResNet-18，seeds 42/43/44 | 96.20% ± 4.50% | 95.49% ± 5.66% |
| 1730 | KAT-Tiny，seeds 42/43/44 | 73.39% ± 18.74% | 69.86% ± 21.87% |
| 1730 | ResNet-18，seeds 42/43/44 | 94.09% ± 4.99% | 92.60% ± 6.56% |

均值 ± 样本标准差只表示三种子模型在同一组记录上的变化，不是独立记录置信区间。KAT 在 1730 RPM 的种子差异很大；ResNet 平均较高，但仍有单类严重漏检且不同种子错误不同。该结果只能形成“训练中加入 RPM 多样性可能有帮助”的假设；后续受控验证见 4.4。每类只有一条留出记录，不足以证明对新轴承或实际现场的泛化。

报告保存在 `output/cwru_multirpm_generalization/`；六个开发集 checkpoint 和验证报告位于 `output/cwru_multirpm/`。留出评估入口为 [`experiments/cwru/evaluate_rpm_generalization.py`](../experiments/cwru/evaluate_rpm_generalization.py)。

### 4.4 RPM 训练数据组成消融：ResNet-18

为控制“增加 RPM 覆盖”与“训练样本数增加”的混淆，从 1797/1772 raw-STFT 开发缓存构造四种训练条件；所有条件共用相同的 100 个验证窗口（每个 RPM 50 个），每种条件只用自己的训练窗口拟合归一化。验证集也按 RPM 单独报告；checkpoint 按两 RPM 合并验证集的 Top-1 选择。训练未读取任何 test split。

| 条件 | 训练窗口 | 每 RPM/类别窗口 | epochs | 更新步数/seed |
|---|---:|---:|---:|---:|
| 仅 1797 | 380 | 38（仅 1797） | 50 | 600 |
| 仅 1772 | 380 | 38（仅 1772） | 50 | 600 |
| 均衡混合 | 380 | 19（两个 RPM 各 19） | 50 | 600 |
| 全量混合 | 760 | 38（每个 RPM） | 25 | 600 |

ResNet-18 使用相同的 AdamW、学习率、batch size 32、cosine scheduler、无增强设置和 seeds 42/43/44；均衡混合每个 RPM/类别用 seed 42 固定抽取 19 个训练窗。全量混合用 25 epochs，以匹配其它条件的 600 次 optimizer updates；warmup 分别为 2 epochs（全量混合）和 5 epochs（其它条件），所以 warmup 更新数略有不同。

| 训练条件 | 1797 Accuracy / Macro-F1 | 1772 Accuracy / Macro-F1 |
|---|---:|---:|
| 仅 1797 | 100.00% ± 0.00% / 100.00% ± 0.00% | 98.67% ± 2.31% / 98.61% ± 2.41% |
| 仅 1772 | 98.67% ± 2.31% / 98.61% ± 2.41% | 100.00% ± 0.00% / 100.00% ± 0.00% |
| 均衡混合 | 100.00% ± 0.00% / 100.00% ± 0.00% | 100.00% ± 0.00% / 100.00% ± 0.00% |
| 全量混合 | 100.00% ± 0.00% / 100.00% ± 0.00% | 100.00% ± 0.00% / 100.00% ± 0.00% |

表中是三个初始化种子的均值 ± 样本标准差。两种混合条件在这组验证块上均满分；单 RPM 模型各有一个 seed 在另一 RPM 验证集上错 2/50 窗口。这给出“混合 RPM 可能有小幅帮助”的初步迹象，但每个 RPM 验证集只有 50 个高度重叠窗口（每类 5 个），而 checkpoint 也用同一组合验证集挑选，指标存在选择偏差和天花板效应。不能据此断言混合训练提升了真实跨轴承泛化，也不能在这四种条件中据此选择最终模型。

训练条件缓存位于 `Datasets/ProcessedCWRU_py/ablation/`；逐种子、逐 RPM 报告及汇总位于 `output/cwru_rpm_ablation/reports/`。这只是开发集消融，1750/1730 留出结果没有参与训练或 checkpoint 选择。

### 4.5 B3 KAT-Tiny 与 B4 GELU-MLP 控制

B4 保持 KAT-Tiny 的 Transformer 主干（patch size 16、embed dim 192、depth 4、4 heads）不变，只将每个 block 的 KAT rational 激活 MLP 替换为标准 GELU MLP。两种模型使用相同 raw-STFT 1797 RPM train/validation cache、50 epochs、batch size 32、AdamW、相同学习率/weight decay、无数据增强和 seeds 42/43/44；只评估 validation，不读 test。KAT 的 seed 42 checkpoint 复用此前相同配置训练产物，seed 43/44 与 MLP 三种子用同一启动配置训练。

| 模型 | Accuracy / Balanced accuracy | Macro-F1 | 参数量 | RTX 3050 推理延迟（batch 32） | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| B3 KAT-Tiny，3 seeds | 100.00% ± 0.00% | 100.00% ± 0.00% | 1,856,378 | 9.35 ms | 56.50 MiB |
| B4 Transformer-GELU-MLP，3 seeds | 100.00% ± 0.00% | 100.00% ± 0.00% | 1,856,074 | 9.11 ms | 56.50 MiB |

推理延迟为固定 batch、20 个 warmup batch 后计时 100 次的单次测量；0.24 ms/batch 的差异很小，不应解读为稳定性能优势。两个模型在仅 50 个验证窗（每类 5 个）上都满分，无法证明 KAT activation 有收益；参数量也仅差 304 个。验证 checkpoint 由同一验证集选出，结果存在选择偏差，结论仅限当前固定时间块。

逐种子结果保存在 `output/cwru_b4_comparison/reports/summary.json`；B4 启动脚本为 [`scripts/cwru/train_b4_mlp_raw_stft.sh`](../scripts/cwru/train_b4_mlp_raw_stft.sh)，模型定义位于 [`models/kavisiontransformer.py`](../models/kavisiontransformer.py)。

---

**B0 运行方式：** `uv run --frozen python -m experiments.cwru.baseline_b0 --data-root Datasets/CWRU --output output/cwru_baselines/b0_validation.json`。脚本从原始 MAT 信号按同一时间块协议重建 train/validation 窗口，只在训练特征拟合 `StandardScaler`，并输出验证集混淆矩阵；不会使用 test。该单次固定划分结果只说明当前记录时间块上的可分性，不说明跨记录泛化。

**B1 运行方式：** `uv run --frozen python -m experiments.cwru.baseline_b1 --data-root Datasets/CWRU --seeds 42 43 44 --output output/cwru_baselines/b1_validation.json`。原始振动以 train 窗口拟合的全局均值/标准差归一化，固定训练 50 epoch，并按验证 accuracy 选 checkpoint；汇总指标只来自 validation。

**B2 运行方式：** 用 [`scripts/cwru/train_b2_resnet18.sh`](../scripts/cwru/train_b2_resnet18.sh) 分别训练 seeds 42、43、44，再用 [`experiments/cwru/evaluate_validation.py`](../experiments/cwru/evaluate_validation.py) 评估各自 `model_best.pth.tar`，并通过 `--output <run-dir>/validation_evaluation.json` 保存报告。此评估脚本只加载 validation cache，提供 macro-F1、balanced accuracy 和混淆矩阵；不要将训练日志中 timm 的 `Test:` 字样误认为使用了保留 test split。

**结果解释：** B0–B2 在固定的同记录时间块验证集上都接近或达到 100%，但每类仅有 5 个验证窗口；B1/B2 的三个 seed 只改变模型初始化，不是三个独立数据划分，而且每次都按同一 validation 选最佳 epoch，分数会有模型选择偏差。这个结果说明当前验证块容易区分，不能支撑跨记录泛化或方法优越性结论。B2 ResNet-18 参数量约为 KAT-Tiny 的 6 倍，也不能称为更省参数。当前 test 已使用过一次，仅保留原 B3 记录，不用于后续选择/调参。B4 已完成；A1/A2 仍待特征消融，独立采集 holdout 按用户要求暂缓。

## 5. ICEEMDAN：替代路线与建议

旧算法实现和 MATLAB 预处理入口仍保留在 [`ICEEMDAN/`](../ICEEMDAN/)；新 Python 实现位于 [`data/cwru/iceemdan.py`](../data/cwru/iceemdan.py) 和 [`data/cwru/preprocess.py`](../data/cwru/preprocess.py)。当前训练端读取预处理生成的 `.npz` 缓存，不依赖 MATLAB；因此可先开展 raw-STFT 与传统模型/CNN/ResNet/KAT 对比，再决定是否值得跑正式 ICEEMDAN。

### 5.1 固定滤波器组-STFT 初步对照

增加了不依赖新包的四通道 Butterworth 滤波器组：0–750、750–1500、1500–3000、3000–5900 Hz；每个分区使用四阶零相位滤波，随后沿用相同的 log-STFT 参数。通道数量和频带含义固定，不存在 IMF 数量随机变化后的截断/补零问题。滤波器组只作用于各自的 train/validation/test 时间块，归一化只在 train 特征上拟合。入口为 `uv run --frozen python -m data.cwru.preprocess --method filterbank-stft --rpms 1797`。

在 1797 RPM 的同一 train/validation 时间块上用 ResNet-18 对比 raw-STFT 1 通道与 filterbank-STFT 4 通道，各 3 个种子、相同训练预算。两者的 validation Accuracy、balanced accuracy、macro-F1 都是 100.00% ± 0.00%；因此当时只有“滤波器组可正常生成固定通道输入”的工程结论，没有证据说明它比 raw-STFT 更有效。随后又在多转速训练和留出 RPM 上进行了特征对照，结果见 5.2。保留 raw-STFT 作为简单默认方案。

特征缓存位于 `Datasets/ProcessedCWRU_py/filterbank-stft/`；逐种子结果和 raw 对照在 [`output/cwru_filterbank_resnet18/reports/raw_vs_filterbank.json`](../output/cwru_filterbank_resnet18/reports/raw_vs_filterbank.json)。下一步如要验证“自适应、固定模态数”路线，可独立试固定 K 的 VMD；它不是 ICEEMDAN 等价算法，需在相同 train/validation 预算下单独比较。由于当前验证集饱和，VMD 结果也只能作为流程烟测，不能据此选择真实泛化模型。

### 5.2 多转速训练下 raw-STFT 与固定滤波器组特征对照

为回应“特征只在一个 RPM 验证”的疑问，使用 1797+1772 RPM 的开发缓存训练，并将已定好的 1750/1730 RPM 全记录作为留出评估。raw-STFT 与 filterbank-STFT 各自只用对应训练特征拟合归一化；两种特征使用相同 RPM 训练数据、同一 ResNet-18/KAT-Tiny 架构与训练超参数、seeds 42/43/44。滤波器组模型为四通道，raw-STFT 模型为单通道；checkpoint 都只根据 1797/1772 validation 选择，随后评估两个留出 RPM。六个滤波器组模型在开发 validation 上也都是 100% accuracy、macro-F1。

下表“差值”是按相同模型种子配对后计算的 filterbank-STFT − raw-STFT，单位为百分点；均值 ± 样本标准差是跨 3 个初始化种子的统计。

| 模型 | 留出 RPM | raw-STFT Accuracy / Macro-F1 | 固定滤波器组 Accuracy / Macro-F1 | 配对差值 Accuracy / Macro-F1 |
|---|---:|---:|---:|---:|
| ResNet-18 | 1750 | 96.20% ± 4.50% / 95.49% ± 5.66% | 95.38% ± 8.00% / 94.45% ± 9.61% | −0.82 ± 10.03 / −1.03 ± 12.45 |
| ResNet-18 | 1730 | 94.09% ± 4.99% / 92.60% ± 6.56% | 84.33% ± 23.24% / 81.32% ± 28.30% | −9.77 ± 22.19 / −11.28 ± 27.74 |
| KAT-Tiny | 1750 | 75.96% ± 1.98% / 71.18% ± 4.92% | 70.99% ± 8.11% / 66.87% ± 8.29% | −4.97 ± 9.12 / −4.31 ± 12.74 |
| KAT-Tiny | 1730 | 73.39% ± 18.74% / 69.86% ± 21.87% | 48.71% ± 11.82% / 38.22% ± 11.16% | −24.68 ± 29.77 / −31.64 ± 31.86 |

**本轮观察：**在 1750 RPM，ResNet 的两种特征整体接近，滤波器组平均低约 0.8 个百分点；KAT 低约 5 个百分点。在 1730 RPM，滤波器组的平均指标更低，ResNet accuracy 低约 9.8 个百分点、KAT 低约 24.7 个百分点，macro-F1 降幅更大。跨种子波动也明显增大，尤其 ResNet 1730。就当前实验而言，固定等宽 Butterworth 频带没有优于 raw-STFT，较低转速下甚至更差，因此不应取代 raw-STFT 默认方案。

注意：1750/1730 的 raw-STFT 结果此前已经查看过；本次复用这些留出记录作预先限定的特征对照，但它们不是新的未触碰 holdout，不能用本表继续调整频带或选模型。每个 RPM/类别仍只有一条源记录，窗口 50% 重叠；seed 标准差也不等于记录间不确定性。训练时滤波在各时间 split 内独立进行，留出记录则作为整条记录进行滤波；这避免训练/验证间滤波边界相互污染，但边界条件有所不同，应视作目前实验协议的局限。新特征和 raw 特征都使用相同窗口、STFT 及各自 train-only 归一化，test split 未参与训练或评估。

多 RPM 滤波器组缓存位于 `Datasets/ProcessedCWRU_py/development/filterbank-stft-rpm-1797-1772/`；六个 checkpoint 位于 `output/cwru_filterbank_multirpm/`；原始逐种子评估及配对差值保存在 [`output/cwru_filterbank_multirpm/reports/raw_vs_filterbank_multirpm.json`](../output/cwru_filterbank_multirpm/reports/raw_vs_filterbank_multirpm.json)。

### 5.3 FMD+CWT 实现与多转速比较

FMD 原论文将其定义为面向机械故障特征提取的自适应 FIR 滤波器组：以 Hanning 窗初始化滤波器，通过周期估计/更新和相关峭度增强冲击性、周期性故障信息，并剔除冗余或混叠模态；它不同于 ICEEMDAN、VMD，也不能据名称推断输出模态可相加重构原信号。来源：[Miao et al., IEEE TIE (2023), DOI 10.1109/TIE.2022.3156156](https://doi.org/10.1109/TIE.2022.3156156)。

特征入口为 [`data/cwru/preprocess.py`](../data/cwru/preprocess.py) 的 `fmd_cwt_features`，新增预处理选项 `--method fmd-cwt`。FMD 通过 [PySDKit 0.5.0（MIT）](https://github.com/wwhenxuan/PySDKit/blob/e071095c2fbc3116ea8f7d594239f698d703d04e/pysdkit/_tid/fmd.py) 调用；CWT 使用 [ssqueezepy 0.6.6](https://github.com/OverLordGoldDragon/ssqueezepy)，两个版本均已写入 `pyproject.toml`/`uv.lock`。PySDKit 标为 Alpha，虽然上游有周期冲击等测试并声明参照 MATLAB FMD 实现，但未验证与 MATLAB 数值一致，因此结果只代表当前 PySDKit 实现，不声称复现 MATLAB。

固定配置为 FMD `mode_num=2`、`filter_size=30`、`cut_num=7`、`max_iter_num=20`；逐 4096 点窗口独立分解，按每个窗口的模态频谱质心稳定排序，使通道规则为低质心到高质心。20 个开发训练窗口的初步烟测中，未排序的输出有 2 个不符合低到高顺序，因此显式排序。每个模式做默认 GMW CWT，显式使用 256 个 `geomspace(1,128)` 尺度（约 41–5184 Hz），取 `log1p(abs(coefficients))`，把时间轴重采样到 128 帧并将频率轴翻转为升序。CWT 按 4 个窗口批处理；实测 4 窗口 CWT 约 0.16 s，单窗口顺序调用 FMD/CWT 分别约 0.33/1.45 s。数据仍先按每条原始记录划分时间块再切窗；归一化只拟合训练特征。

在 1797+1772 RPM 开发缓存上生成了 760/100/120 个 train/validation/test 窗口，张量为 `(N,2,256,128)`、`float32` 且有限。训练使用 ResNet-18、KAT-Tiny，各三个种子 42/43/44、50 epochs；checkpoint 仅按开发 validation Top-1 选择，缓存 test 未用于训练或评估。validation 每类只有 10 个重叠窗口，仍是小型时间块验证集。

下表均为 Accuracy / Macro-F1，格式为三种子均值 ± 样本标准差；差值为按种子配对的 FMD-CWT − raw-STFT（百分点）。raw-STFT 使用既有相同开发数据和训练预算的模型结果。

| 模型 | 数据 | raw-STFT Accuracy / Macro-F1 | FMD-CWT Accuracy / Macro-F1 | 配对 Accuracy / Macro-F1 差值 |
|---|---|---:|---:|---:|
| ResNet-18 | 1797+1772 validation | 100.00% ± 0.00% / 100.00% ± 0.00% | 88.33% ± 1.15% / 88.51% ± 1.27% | −11.67 / −11.49 |
| KAT-Tiny | 1797+1772 validation | 100.00% ± 0.00% / 100.00% ± 0.00% | 71.67% ± 2.52% / 71.31% ± 2.29% | −28.33 / −28.69 |
| ResNet-18 | 1750 RPM（已查看） | 96.20% ± 4.50% / 95.49% ± 5.66% | 85.56% ± 0.37% / 85.55% ± 0.40% | −10.64 / −9.94 |
| ResNet-18 | 1730 RPM（已查看） | 94.09% ± 4.99% / 92.60% ± 6.56% | 80.41% ± 1.11% / 80.81% ± 0.96% | −13.68 / −11.78 |
| KAT-Tiny | 1750 RPM（已查看） | 75.96% ± 1.98% / 71.18% ± 4.92% | 63.33% ± 1.27% / 63.36% ± 1.01% | −12.63 / −7.82 |
| KAT-Tiny | 1730 RPM（已查看） | 73.39% ± 18.74% / 69.86% ± 21.87% | 64.50% ± 2.88% / 64.73% ± 2.56% | −8.89 / −5.13 |

**结论**：当前配置的 FMD+CWT 在开发 validation 和两个转速评估上均低于 raw-STFT，两个模型上的趋势一致；因此不应取代 raw-STFT 默认方案，也不建议继续为这组结果调参。1750/1730 每个类别仍只有一条源记录、窗口 50% 重叠，而且此前已被查看；这些多转速数字仅为探索性对照，不能声称新 holdout 泛化改善。为定位性能下降来源，已进一步完成 raw-CWT 与 FMD-STFT 两项单独消融，见下节。

完整缓存位于 `Datasets/ProcessedCWRU_py/development/fmd-cwt-rpm-1797-1772/`；各 seed checkpoint 和逐 seed 验证结果位于 `output/cwru_fmdcwt_multirpm/`；配对指标及探索性 RPM 评估保存在 [`output/cwru_fmdcwt_multirpm/reports/raw_vs_fmdcwt_multirpm.json`](../output/cwru_fmdcwt_multirpm/reports/raw_vs_fmdcwt_multirpm.json)。

### 5.4 raw-CWT 与 FMD-STFT 单独消融

为拆分 FMD+CWT 的两个组成部分，新增 `--method raw-cwt` 和 `--method fmd-stft`。raw-CWT 直接对每个原始 4096 点窗口做 GMW CWT，输出一个特征通道；FMD-STFT 对相同窗口逐窗做 FMD，按模态谱质心稳定排序为两个通道，再对每个模态做既有的 log-magnitude STFT。FMD 参数、CWT 尺度/时间重采样及 STFT 参数均沿用 5.3 节配置。两项均先按源记录划分时间块、再生成特征，且只用训练特征拟合归一化。

在 1797+1772 RPM 开发协议下，两种缓存各包含 760/100/120 个 train/validation/test 窗口；特征形状分别为 `(N,1,256,128)`、`(N,2,256,128)`。ResNet-18 与 KAT-Tiny 各用 42/43/44 三个种子及相同 50-epoch 训练配置，checkpoint 按 validation Top-1 选择；缓存 test 未用于训练、选择或评估。validation 每类只有 10 个重叠窗口，不能区分 raw-STFT 与 raw-CWT 的饱和分数。

以下均为 Accuracy / Macro-F1，格式为三个种子的均值 ± 样本标准差（百分比）。1750/1730 RPM 的每类记录此前已查看，因此仅作探索性对照；差值为按种子配对的候选方法 − raw-STFT，单位为百分点。

| 模型 | 特征 | 1797+1772 validation | 1750 RPM（已查看） | 1730 RPM（已查看） |
|---|---|---:|---:|---:|
| ResNet-18 | raw-STFT | 100.00 ± 0.00 / 100.00 ± 0.00 | 96.20 ± 4.50 / 95.49 ± 5.66 | 94.09 ± 4.99 / 92.60 ± 6.56 |
| ResNet-18 | raw-CWT | 100.00 ± 0.00 / 100.00 ± 0.00 | 95.79 ± 7.29 / 94.87 ± 8.88 | 86.37 ± 14.23 / 84.27 ± 17.61 |
| ResNet-18 | FMD-STFT | 90.33 ± 1.15 / 90.38 ± 1.09 | 77.37 ± 2.47 / 76.38 ± 2.35 | 68.30 ± 0.56 / 66.30 ± 0.89 |
| ResNet-18 | FMD-CWT | 88.33 ± 1.15 / 88.51 ± 1.27 | 85.56 ± 0.37 / 85.55 ± 0.40 | 80.41 ± 1.11 / 80.81 ± 0.96 |
| KAT-Tiny | raw-STFT | 100.00 ± 0.00 / 100.00 ± 0.00 | 75.96 ± 1.98 / 71.18 ± 4.92 | 73.39 ± 18.74 / 69.86 ± 21.87 |
| KAT-Tiny | raw-CWT | 100.00 ± 0.00 / 100.00 ± 0.00 | 96.96 ± 1.19 / 96.94 ± 1.17 | 87.25 ± 2.39 / 86.63 ± 1.55 |
| KAT-Tiny | FMD-STFT | 83.67 ± 1.53 / 83.51 ± 1.33 | 65.61 ± 0.30 / 65.61 ± 0.62 | 61.64 ± 1.67 / 60.50 ± 0.94 |
| KAT-Tiny | FMD-CWT | 71.67 ± 2.52 / 71.31 ± 2.29 | 63.33 ± 1.27 / 63.36 ± 1.01 | 64.50 ± 2.88 / 64.73 ± 2.56 |

**观察与边界：**

- raw-CWT 在开发验证仍为满分；两个已查看转速上，KAT-Tiny 的均值高于 raw-STFT（1750: +20.99 个百分点 accuracy；1730: +13.86），但 ResNet-18 在 1750 接近 raw-STFT、在 1730 更低。该差异值得后续在全新数据上复核，不构成泛化改善结论。
- FMD-STFT 在两个模型、两个已查看转速上都低于 raw-STFT；开发验证也明显低于 raw-STFT。结合 raw-CWT 的结果，当前证据更指向 FMD 模态表示是性能退化的重要嫌疑，而非 CWT 本身；但这不是严格的单因素因果结论，因为 raw 与 FMD 方法的输入通道数不同。
- FMD-STFT 和 FMD-CWT 使用相同的 FMD 双通道，比较可以帮助观察其后续时频变换的影响；FMD-STFT 的验证分数高于 FMD-CWT，但已查看转速上两者均未稳定优于 raw-STFT。当前没有理由保留 FMD 作为默认特征步骤。
- raw-CWT 对 KAT-Tiny 的探索性结果突出，但这两组 RPM 已用于先前分析，且每类仅一条记录、窗口 50% 重叠。不要用这些数据调参或选择模型；需等待全新记录/数据集再确认。

缓存分别位于 `Datasets/ProcessedCWRU_py/development/raw-cwt-rpm-1797-1772/` 和 `Datasets/ProcessedCWRU_py/development/fmd-stft-rpm-1797-1772/`；逐种子 checkpoint 与评估结果位于 `output/cwru_rawcwt_multirpm/`、`output/cwru_fmdstft_multirpm/` 及 `output/cwru_ablation_multirpm/reports/`。四种表示的逐种子指标与配对差值见 [`output/cwru_ablation_multirpm/reports/raw_vs_component_ablations_multirpm.json`](../output/cwru_ablation_multirpm/reports/raw_vs_component_ablations_multirpm.json)。

### 5.5 FMD-CWT 模态数与 KAT 多通道融合

为检查 FMD 输出模态数和融合位置是否影响 KAT-Tiny，按相同的 1797+1772 RPM 开发协议比较 `mode_num=1/2/3/4`。每种模态数使用独立特征缓存，输入形状分别为 `(N,K,256,128)`；每个缓存的归一化统计仅由自身训练 split 拟合。标准 KAT 将 K 个模态作为输入通道在 patch embedding 中早期融合。K=2 的标准模型复用 5.3 节相同配置、相同三个种子的训练结果。

另外实现 K=2 共享编码器后期融合：每个模态分别输入同一个单通道 KAT-Tiny 编码器，提取 192 维特征后拼接，再由线性分类头分类。该模型与标准 K=2 使用相同的数据、种子和训练预算，用于比较两种融合结构；它不是参数量完全匹配的结构消融。

#### 共享编码器后期融合的数据流

输入张量为 `x ∈ R^(B×K×256×128)`，B 是 batch 大小，K 是 FMD 模态数。每个通道对应一张同尺寸、同类型的 FMD-CWT 特征图。模型按通道逐个切片，分别运行同一个单通道 KAT-Tiny 编码器：

```text
for k in 0..K-1:
    tokens_k = encoder.forward_features(x[:, k:k+1, :, :])  # [B, tokens, 192]
    h_k = encoder.forward_head(tokens_k, pre_logits=True)    # [B, 192]
fused = concat(h_0, ..., h_(K-1), dim=-1)                    # [B, 192*K]
logits = fusion_head(fused)                                  # [B, 10]
```

`encoder` 是一个共享的模块实例，不是 K 个各自独立的编码器；每次前向传递都用相同的 patch embedding、Transformer/KAT blocks 和 pooling 参数处理一个模态。各模态的 192 维特征在编码后拼接，随后由一个 `Linear(192*K, 10)` 分类头输出 10 类 logits。融合头之前没有跨模态注意力或特征交互层，因此“后期融合”具体指共享编码后的向量拼接与线性分类。训练时损失从分类头反向传播，各模态路径对共享编码器的梯度共同累积并更新同一套权重。以 K=7 为例，拼接特征为 1,344 维，模型参数量为 1,867,898。

K=5/6/7 实验使用 seeds 42/43/44、50 epochs、batch size 32、AdamW（learning rate 1e-3、weight decay 0.05）、cosine scheduler、label smoothing 0.1、dropout 0.2、drop-path 0.1 和 AMP，不使用数据增强。checkpoint 按 1797+1772 RPM validation 选择。每个 K 的 validation 有 100 个窗口（每类 10 个），来自开发 RPM 的原始采集记录，窗口有重叠。下表是三个初始化种子的均值 ± 样本标准差，不是独立记录间的不确定性：

| 输入/融合 | Accuracy / Balanced accuracy | Macro-F1 | 参数量 |
|---|---:|---:|---:|
| 标准早期融合，K=1 | 68.67% ± 4.16% | 67.43% ± 3.96% | 1,856,378 |
| 标准早期融合，K=2 | 71.67% ± 2.52% | 71.31% ± 2.29% | 1,905,530 |
| 标准早期融合，K=3 | 78.67% ± 2.08% | 78.24% ± 2.10% | 1,954,682 |
| 标准早期融合，K=4 | 82.67% ± 2.08% | 82.28% ± 2.11% | 2,003,834 |
| 共享编码器后期融合，K=2 | 75.00% ± 2.65% | 74.72% ± 2.69% | 1,858,298 |
| 共享编码器后期融合，K=3 | 85.00% ± 2.65% | 84.39% ± 2.60% | 1,860,218 |
| 共享编码器后期融合，K=4 | **90.00% ± 2.00%** | **89.80% ± 1.94%** | 1,862,138 |
| 共享编码器后期融合，K=5 | 94.67% ± 2.08% | 94.58% ± 2.11% | 1,864,058 |
| 共享编码器后期融合，K=6 | 92.67% ± 1.15% | 92.24% ± 1.27% | 1,865,978 |
| 共享编码器后期融合，K=7 | **96.33% ± 1.53%** | **96.22% ± 1.59%** | 1,867,898 |

在这组开发 validation 上，标准早期融合的指标随模态数增加而上升；K=4 比标准 K=2 高 11.00 个百分点 accuracy 和 10.97 个百分点 macro-F1。同 K 配对比较时，共享后期融合 K=3 比早期融合高 6.33 ± 1.53 个百分点 accuracy、6.15 ± 1.86 个百分点 macro-F1；K=4 分别高 7.33 ± 2.52 和 7.52 ± 2.45 个百分点。共享后期融合的参数量相对同 K 早期融合少约 94k（K=3）和 142k（K=4）；K=2 的参数量也少约 47k。

K=5/6/7 共享融合的三个种子均按相同配置完成 50 epochs 训练。相对 K=4 的逐种子配对差值分别为：K=5 accuracy +4.67 ± 3.21、macro-F1 +4.78 ± 3.31 个百分点；K=6 分别 +2.67 ± 3.06、+2.44 ± 3.00；K=7 分别 +6.33 ± 0.58、+6.42 ± 0.37。K=7 在 validation 排名最高，参数量仅比 K=4 多 5,760（约 0.31%）；但 K=6 没有延续 K=5 的提升，结果不呈随 K 单调上升。K=5/6/7 的逐种子指标、逐类结果、混淆矩阵和相对 K=4 的配对差值保存在 `output/cwru_fmdcwt_modes_multirpm/reports/shared_fusion_k5_k7_validation.json`；K=3/4 的结果仍见 `output/cwru_fmdcwt_modes_multirpm/reports/shared_fusion_k3_k4_validation.json`。1750/1730 RPM 已在先前实验中查看，本轮没有重新评估这些转速。

#### K=5–7 的 test 评估

完成训练并按 validation 固定最佳 checkpoint 后，对每个 K 的三个 checkpoint 各评估一次缓存 test split。每个 test split 共 120 个窗口、每类 12 个；数据仍来自 1797+1772 RPM 开发记录中的留出时间块，不是独立采集记录或新转速。test 特征沿用仅在 train split 拟合的归一化统计。以下数值为三个初始化种子的均值 ± 样本标准差（百分比）；balanced accuracy 与 accuracy 相同，因为各类别 support 相同：

| 共享编码器后期融合 | Test Accuracy / Balanced accuracy | Test Macro-F1 |
|---|---:|---:|
| K=5 | 88.61% ± 2.10% | 88.33% ± 2.22% |
| K=6 | 91.11% ± 4.74% | 90.80% ± 5.07% |
| K=7 | **96.67% ± 0.83%** | **96.61% ± 0.88%** |

test 结果与 validation 的排序一致，K=7 在本次所测 K 中最高；K=6 的种子间波动较大。该 test 只在 checkpoint 和超参数确定后用于这次评估，没有参与训练或 checkpoint 选择；逐种子指标、逐类结果和混淆矩阵保存在 `output/cwru_fmdcwt_modes_multirpm/reports/shared_fusion_k5_k7_test.json`。test 只有 120 个重叠窗口且与开发 validation 来自同一批原始记录，因此不能视为跨记录泛化证据；本轮结果也不应再用于调参，后续模型选择需要新的独立记录或数据集。

当前 PySDKit FMD 配置固定 `cut_num=7`，且算法要求 `mode_num <= cut_num`；因此 K=7 是本配置下的上限，K=8 已验证会被拒绝。测试 K>7 需要提高 `cut_num`，这会改变算法配置，不属于本轮受控比较。validation/test 窗口数量有限且来自同一组原始记录，以上结果不能据此声称跨记录泛化提升或确定普遍最优的模态数。

另将冻结 checkpoint 在已查看过的 1750/1730 RPM 上各作一次探索性评估。每个 RPM/类别只有一条源记录，每条记录 57 个重叠窗口；三个 seed 仍是同一批记录上的初始化重复。表格单元依次为 Accuracy 和 Macro-F1 的均值 ± 样本标准差（%）：

| 已查看 RPM | 早期 K=1 | 早期 K=2 | 早期 K=3 | 早期 K=4 | 共享后期融合 K=2 |
|---|---:|---:|---:|---:|---:|
| 1750 | 68.42 ± 1.98 / 68.48 ± 1.79 | 63.33 ± 1.27 / 63.36 ± 1.01 | 65.03 ± 2.25 / 65.02 ± 1.97 | 67.78 ± 4.19 / 67.85 ± 3.95 | 68.83 ± 4.66 / 68.88 ± 4.80 |
| 1730 | 65.20 ± 2.43 / 65.21 ± 1.72 | 64.50 ± 2.88 / 64.73 ± 2.56 | 63.27 ± 1.66 / 63.27 ± 1.74 | 59.94 ± 3.40 / 60.05 ± 3.49 | 67.96 ± 3.68 / 67.72 ± 3.92 |

开发 validation 上 K 随模态数上升的趋势没有在已查看 RPM 上复现：K=4 在 1730 RPM 最低，K=1 在两个 RPM 都优于标准 K=2；共享后期融合的均值较高但种子波动也较大。这些评估只能作为诊断线索，不能用于挑选 K 或融合结构、不能视作新的泛化证据。逐种子结果保存在 `output/cwru_fmdcwt_modes_multirpm/reports/mode_count_fusion_exploratory_rpm.json`。

#### K=5–7 共享融合的跨转速评估

为回答共享融合在训练转速之外的表现，使用在 1797+1772 RPM 上训练、由该开发集 validation 选择的 K=5/6/7 冻结 checkpoint，在 1750 和 1730 RPM 上各评估一次。每类使用一条对应 RPM 的原始记录，按训练缓存相同的 4096 点窗口和 2048 点步长生成 57 个重叠窗口，因此每个 RPM 共 570 个窗口。FMD-CWT 模态数及参数从对应 K 的训练缓存读取；特征归一化只应用 1797+1772 train split 拟合的均值和标准差，没有用目标 RPM 重新拟合。下表为三个初始化种子的均值 ± 样本标准差（%）；K=2 是此前共享融合探索结果，K=5/6/7 是本轮冻结 checkpoint 的评估：

| 留出 RPM | 共享融合 K=2（此前探索） | K=5 | K=6 | K=7 |
|---|---:|---:|---:|---:|
| 1750 Accuracy / Macro-F1 | 68.83 ± 4.66 / 68.88 ± 4.80 | 85.26 ± 0.35 / 84.73 ± 0.45 | 89.88 ± 2.05 / 89.68 ± 2.08 | **93.86 ± 1.10 / 93.80 ± 1.16** |
| 1730 Accuracy / Macro-F1 | 67.96 ± 3.68 / 67.72 ± 3.92 | 81.23 ± 1.61 / 80.74 ± 1.49 | 83.51 ± 4.05 / 83.32 ± 3.91 | **86.90 ± 2.03 / 86.72 ± 1.87** |

在本轮测试的共享融合模型中，K=7 在两个转速都取得最高均值；相较于 K=5，K=7 分别高约 8.60 和 5.67 个百分点 Accuracy。相较 K=7 的开发 validation，1750 RPM 的 Accuracy/Macro-F1 低约 2.47/2.42 个百分点，1730 RPM 低约 9.43/9.50 个百分点；1730 上的落差更明显。该结果表明模型在 1750 上仍保持较高分数，但在 1730 上存在可见的性能下降，跨转速表现并非完全不变。

这些是冻结模型对已查看过的 RPM/记录的延伸探索，不是新的未触碰最终 holdout；每个转速仍只有每类一条记录，57 个窗口彼此重叠，种子标准差也不是记录间不确定性。转速变化与采集记录变化同时存在，不能将差异单独归因于 RPM。不要用这些分数继续调参或选择 K；逐种子、逐类指标及混淆矩阵保存在 `output/cwru_fmdcwt_modes_multirpm/reports/shared_fusion_k5_k7_cross_rpm.json`。

**解释边界：** K 值变化同时改变输入通道数和 FMD 产生的模态/特征内容，因此 K=1–7 的趋势不能证明“通道数本身”导致性能变化。相同 K=2 下的早期/后期融合对照更直接地比较融合位置，但仍有主干输入组织和分类头结构差异。当前验证集小且与 checkpoint 选择共用，以上排序仅用于提出后续假设，不能据此宣称泛化改善或选定最终 K。1750/1730 RPM 曾用于先前实验；任何新增评估都只能标注为探索性，不能用于调参或模型选择。

**当前路线范围：** 现阶段优先研究同类型特征输入。本文的 raw-CWT 是将一段原始振动信号转换成一张 CWT 特征图，模型只接收单路 CWT，不是把原始波形与 CWT 同时输入；单路输入没有跨分支共享可比较。共享编码器主要用于多个同形状、同类型特征通道，例如 FMD 各模态生成的 CWT 图；K=2/3/4/5/6/7 共享融合已完成。K=7 已到当前 `cut_num=7` 的上限；更大 K 需先调整并验证 FMD 配置，不能直接沿用本轮结论。原始波形分支与 CWT 图分支属于不同数据模态，可作为独立的后续方向，不与当前同类型通道实验混为一谈。

逐种子指标、逐类结果、混淆矩阵及配对差值保存在 `output/cwru_fmdcwt_modes_multirpm/reports/mode_count_fusion_validation.json`；K=1/3/4 缓存位于 `Datasets/ProcessedCWRU_py/development/fmd-cwt-modes-{1,3,4}-rpm-1797-1772/`，K=5/6/7 缓存位于 `Datasets/ProcessedCWRU_py/fmd-cwt-modes-{5,6,7}-rpm-1797-1772/`。共享融合实现和训练入口分别见 [`models/kavisiontransformer.py`](../models/kavisiontransformer.py) 与 [`scripts/cwru/train_kat_shared_mode_fusion.sh`](../scripts/cwru/train_kat_shared_mode_fusion.sh)。

复跑标准 K=1/3/4 单个种子时，可将对应缓存路径和通道数传给 [`scripts/cwru/train_kat_raw_stft.sh`](../scripts/cwru/train_kat_raw_stft.sh)，例如：

```bash
DATA_PATH=Datasets/ProcessedCWRU_py/development/fmd-cwt-modes-3-rpm-1797-1772 \
IN_CHANS=3 bash scripts/cwru/train_kat_raw_stft.sh 42 output/cwru_fmdcwt_modes_multirpm/k3/seed_42
```

K=2 标准早期融合继续使用 5.3 节训练产物；K=2 后期融合通过共享融合训练脚本运行，并可用 `DATA_PATH`、`IN_CHANS` 和脚本参数覆盖默认缓存、通道数、种子和输出目录。

| 路线 | 与当前方法关系 | 优点 | 代价/风险 | 建议 |
|---|---|---|---|---|
| 直接对原始信号做 STFT，或直接训练 1D CNN | 移除分解步骤，不是 ICEEMDAN 等价实现 | 最简单、无 MATLAB、回答分解是否必要 | 可能失去 IMF 分量带来的自适应时频分离 | raw-STFT 与 1D CNN 基线已完成；raw-STFT 保留为当前基线 |
| 固定 Butterworth 滤波器组后做 STFT | 固定频带特征，不是自适应分解 | 固定通道语义、计算轻、无需新增依赖 | 频带边界人为设定；本数据的验证分数已饱和，无法判断收益 | 已完成四通道实现与三种子对照；指标与 raw-STFT 相同，不宣称改进 |
| FMD + CWT | 固定数量的自适应 FIR 特征模态，再做连续小波时频表示 | 目标对准周期冲击；可显式固定模式通道与尺度 | 当前 PySDKit 为 Alpha，且没有 MATLAB 数值一致性验证；当前多转速结果低于 raw-STFT | 已完成实现和 raw-CWT/FMD-STFT 消融；不替代 raw-STFT |
| Python 小波分析/去噪后做 STFT | 替换分解/去噪策略 | 生态成熟、容易固定尺度与重现 | 小波基、分解层数、阈值均会影响结果，不能称作 ICEEMDAN | 如后续需要再与当前固定滤波器组、VMD 区分开做消融 |
| Python CEEMDAN 实现 | 与 ICEEMDAN 同属集合 EMD 家族，但算法不等价 | 可绕开 MATLAB，复用成熟 EMD 实现可能更省移植工作 | 实现、默认停止准则、噪声注入和 IMF 结果可能不同；需检查运行时间和许可证 | 只有分解确有稳定收益时再试；结果标注 CEEMDAN，不能冒称复现 ICEEMDAN |
| 仓库 ICEEMDAN/EMD 的 Python 实现 | 目标是绕开 MATLAB 并尽量延续原流程 | 可从原始 MAT 文件生成 ICEEMDAN-STFT | 与 MATLAB `emd.m` 的数值一致性未验证，正式参数耗时未测；200 realizations × 长信号可能很慢 | Python 实现和低预算烟测已完成；只有 raw-STFT 基线证明分解有必要时，再跑正式预算并比较 |
| VMD 等非 EMD 分解 | 换用另一类自适应分解 | 可显式固定模态数，天然匹配固定通道接口 | 模态数、惩罚参数等新超参数；结果不能与 ICEEMDAN 直接等同 | 可作为下一条探索路线；只有在更有区分力的验证协议上评估才可据此选择 |

**当前状态与后续决策：** B4 及其三种子对照已完成。Python ICEEMDAN 代码与低预算 smoke test 已完成，但正式特征缓存/分类器消融未完成：优化后默认 200 realizations、500 iterations 在一个 13,875 点 validation 块耗时 62.9 秒；81,817 点训练块运行超过 17 分钟后按用户选择暂停，未产出完整缓存。完整 CWRU 预处理预计需要数小时，当前没有可据此报告的 ICEEMDAN 模型效果。A1/A2 随正式 ICEEMDAN 消融一并暂缓；新的跨记录/跨数据集泛化评估也按用户要求暂缓。当前机器无 MATLAB，因此未来若继续仍须标注为仓库 Python 实现，不能声称逐值复现 MATLAB。

替代算法比较时必须固定以下事项：每条输入信号长度、预归一化方式、模态/通道数规则、STFT 参数、数据划分和分类器训练预算；记录分解耗时、输出 IMF 数、重构残差、各通道频谱，以及每个类别/记录的失败数。不要按标签挑选 IMF；能量、相关性等筛选规则只能在训练数据中拟合，或作为单独消融明确报告。

## 6. 落地步骤与完成标准

- [x] 检查原始文件与字段：当前选中的 10 个原始 DE 信号可读取，且没有预生成 ICEEMDAN/STFT 文件。
- [x] 增加原始域时间拆分、窗口和训练窗口归一化统计基础实现，并通过 4 个聚焦单元测试。
- [x] 将新拆分和训练集特征统计接入实际训练入口；新增 256×128 KAT 配置和 raw-STFT 启动脚本。
- [x] 为单 RPM 与 1797/1772 开发缓存保存逐记录时间块 split manifest；核验清单窗口起点与缓存一致。记录内时间块仍不等价于独立采集记录。
- [x] 实现 Python 原始 STFT 与 ICEEMDAN 预处理，缓存 IMF 数量和训练拟合统计；真实数据低预算路径已烟测。
- [x] 生成 raw-STFT 持久缓存；实测默认 ICEEMDAN 单验证块 62.9 秒、单训练块超过 17 分钟；完整预处理按用户决定暂缓且未生成缓存。
- [x] 实现 B0 时域统计量 + RBF-SVM；固定 train/validation split 输出宏平均指标、逐类结果和混淆矩阵，不读取 test。
- [x] 实现 B1 轻量 1D CNN 和 B2 ResNet-18；固定数据切分、三个模型初始化种子，验证流程输出宏平均指标、逐类结果和混淆矩阵，不读取 test。
- [x] 新增 CWRU test 专用评估入口；对冻结 KAT checkpoint 评估一次并输出 Top-1、balanced accuracy、macro-F1、逐类指标和混淆矩阵。
- [x] 新增跨 RPM 冻结模型评估入口；记录 1797→1772 的 KAT 与 ResNet 指标，未使用 1797 test split。
- [x] 下载 1750/1730 RPM；修正 1750 Normal 多 DE_time 变量选择；实现 1797/1772 多 RPM 缓存并训练、验证 KAT/ResNet 多种子模型。
- [x] 对冻结的多 RPM 模型在 1750/1730 各评估一次；未使用开发缓存中的时间块 test split。
- [x] 对 ResNet-18 完成 1797-only、1772-only、样本数匹配的双 RPM、全量双 RPM 四组消融；三个种子，统一 600 optimizer updates，共用验证块并分别报告 RPM 指标。
- [x] 完成四通道固定 Butterworth 滤波器组-STFT 实现；先在单 RPM 与 raw-STFT 对照，再完成 1797/1772 RPM 训练、1750/1730 留出下 KAT-Tiny/ResNet-18 各三种子的特征比较；该滤波器组总体没有优于 raw-STFT，1730 RPM 上下降更明显。
- [x] 完成 PySDKit FMD + ssqueezepy CWT 固定形状预处理、train-only 归一化及 1797/1772 开发缓存；ResNet-18/KAT-Tiny 各三种子验证，并对已查看的 1750/1730 作一次探索性比较，均未优于 raw-STFT。
- [x] 完成 raw-CWT 和 FMD-STFT 固定形状预处理、train-only 归一化及 1797/1772 多 RPM 缓存；ResNet-18/KAT-Tiny 各三种子训练、validation 评估，并对已查看的 1750/1730 各作一次探索性评估。
- [x] 比较 FMD-CWT K=1/2/3/4 的 KAT-Tiny 早期融合，以及 K=2/3/4/5/6/7 共享编码器后期融合；完成三个种子的 1797/1772 validation 评估，并在 validation 选定 checkpoint 后对 K=5/6/7 各评估一次 test。结果来自同一组记录的时间块，不能据此推断通道数的因果作用或跨记录泛化。
- [x] 将 K=5/6/7 共享融合冻结 checkpoint 在 1750/1730 RPM 上各评估一次；特征使用对应训练缓存的 FMD-CWT 参数和 train-only 归一化。转速和采集记录同时变化，结果仅作已查看数据上的探索性对照。
- [x] 完整 CWRU unittest 42 项通过（含新增 FMD-CWT 模态数、共享融合、raw-CWT、FMD-STFT 预处理与 RPM 评估测试）。
- [ ] 获取未查看的采集记录/转速作为新的最终 holdout；对后续增强与模型调整只用 1797/1772 开发数据验证。
- [x] 在 1797+1772 多 RPM 开发协议下用三个随机种子复跑 KAT-Tiny，并与三个种子的 ResNet-18 一起评估 1750/1730。
- [x] 完成 B3 KAT-Tiny 与 B4 标准 GELU-MLP 三种子验证对照；test 未用于模型训练/评估。
- [ ] （按用户决定暂缓）完成 raw-STFT/ICEEMDAN-STFT 及 IMF 通道数消融；训练/选择只用 1797 RPM train/validation。
- [ ] 可选：实现固定 K 的 VMD 特征缓存并与 raw-STFT/滤波器组比较；当前验证天花板限制结论，不能用已查看的留出分数调参。
- [ ] 新的跨记录/跨数据集最终 holdout（按用户要求暂缓）。
- [ ] 不再用当前 1797 test、1772、1750 或 1730 留出结果调参或选择模型。

### 相关文件

- 训练入口：[`experiments/cwru/train.py`](../experiments/cwru/train.py)（兼容入口：[`train.py`](../train.py)）
- CWRU test split 评估：[`data/cwru/evaluate.py`](../data/cwru/evaluate.py)（兼容入口：[`evaluate_cwru.py`](../evaluate_cwru.py)）
- CWRU 数据、切片和预处理：[`data/cwru/`](../data/cwru/)
- B0/B1/B2 基线实现：[`experiments/cwru/`](../experiments/cwru/)
- KAT Vision Transformer：[`models/kavisiontransformer.py`](../models/kavisiontransformer.py)
- MATLAB 预处理：[`ICEEMDAN/main.m`](../ICEEMDAN/main.m)、[`ICEEMDAN/DataLoad.m`](../ICEEMDAN/DataLoad.m)、[`ICEEMDAN/DataSave.m`](../ICEEMDAN/DataSave.m)
- 当前启动配置：[`scripts/cwru/train_kat_raw_stft.sh`](../scripts/cwru/train_kat_raw_stft.sh)
- Python 依赖声明：[`pyproject.toml`](../pyproject.toml)
