# NVIDIA NeMoTRON Model Reasoning Challenge 深度研究报告

## 执行摘要

本竞赛是由 entity\["company","NVIDIA","gpu company, santa clara ca"] 与 entity\["organization","Kaggle","ml platform, google subsidiary"] 联合呈现的推理能力改进挑战：参赛者以统一的 **Nemotron 3 Nano** 基线模型为起点，通过提示词、数据清洗/合成、轻量微调与强化学习等方法提升模型在“全新推理基准”上的正确率，并以\*\*准确率（答对比例）\*\*计分。citeturn14search3turn13search3turn7search0 竞赛强调“开放方法共享”：若要获得任何奖项，队伍必须发布公开 Kaggle Notebook；同时禁止队外私下共享竞赛代码/数据，分享应通过公开论坛/Notebook 完成。citeturn23search2turn14search1turn23search4

从机制上看，提交物并非传统 `submission.csv`，而是 **LoRA 适配器（rank≤32）** 打包成 `submission.zip`，评测端会把该 LoRA 加载到 **NVIDIA Nemotron-3-Nano-30B**（常见标识为 `nemotron-3-nano-30b-a3b`）上进行统一推理，并用官方脚本抽取最终答案；若输出未按要求（例如未用 `\boxed{}` 包裹答案）可能导致“答对但计 0 分”的灾难性失分。citeturn12search25turn18search1turn24search2 排名榜采用公开/私有双榜：公开榜约使用 50% 测试数据，最终排名以私有集为准。citeturn13search0 在资源层面，竞赛运行与评测算力由 entity\["company","Google Cloud","cloud platform, google"] 的 G4 机器（搭载 NVIDIA RTX PRO 6000 Blackwell 系列）支撑；同时竞赛环境讨论显示加速器侧互联网可能被禁用，要求参赛者熟悉离线依赖与可复现实验工程。citeturn11search9turn15search2 截至 2026-03-28（太平洋时间），竞赛仍在进行（报名截止 2026-06-08），因此暂无官方获奖方案汇总；本报告改以“官方规则 + 讨论区/高分 Notebook 的可观察策略模式”给出可落地路线。citeturn26search1turn20search0

## 竞赛全貌

竞赛目标是“提升 Nemotron 模型在推理任务上的准确率”，并鼓励参赛者在同一基线与同一评测框架下比较方法优劣（提示工程、数据过滤、合成数据、强化学习、轻量微调等）。citeturn14search3turn11search9turn15search17 评测数据被描述为“逻辑推理谜题（puzzles）集合”，题面（`prompt`）包含题目描述与若干输入-输出示例，并要求模型识别潜在变换/规则后给出最终答案。citeturn24search0turn0search7

竞赛使用统一基线：提交 LoRA 适配器会被加载到 **NVIDIA Nemotron-3-Nano-30B** 上评测；官方与社区常见的模型路径/标识包括 `nemotron-3-nano-30b-a3b` 以及 bf16 变体（如 `...-bf16`）。citeturn12search25turn17search1turn18search3

奖项结构除前三名现金与硬件外，还包含“中期里程碑奖（Open Progress Prize）”与“开放贡献奖（Open Contribution Awards）”，并设置硬件领取上限（每位符合条件的参赛者最多 1 台 DGX Spark）。citeturn19search2turn20search0turn20search1

## 规则、数据与评测机制

下表按用户需求系统化汇总已公开信息；**页面或已索引内容未明确处以“未说明”标注**。

| 模块           | 官方/页面可得信息                                                                                                                                                                                                | 关键约束与细节                                                                                                                            | 主要来源                                                                                                                                                |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| 竞赛目标         | 提升 Nemotron 推理准确率；允许提示、数据、合成、RL、轻量微调等思路                                                                                                                                                                  | 具体“推理”任务子类与覆盖范围：未说明                                                                                                                | Kaggle 竞赛概览/介绍片段；Google Cloud 博文提及竞赛目的与可用方法 citeturn14search3turn11search9                                                                      |
| 数据集结构        | `prompt` 为谜题描述（含输入-输出示例与查询）；训练集含谜题与答案；提供 sample test 便于编写提交                                                                                                                                              | 训练集行数/字段在部分 Notebook 中呈现为 `id, prompt, answer`（约 9,500 行）；测试样表很小仅用于格式检查（真实测试为隐藏集）                                                  | Kaggle Data 页索引片段；社区 Notebook 对字段/行数的直接读取描述 citeturn24search0turn12search0turn12search1turn12search6                                          |
| 时间线          | Start：2026-03-16；Midpoint Cut-off：2026-04-09；Entry Deadline：2026-06-08；Final Deadline：未在当前索引片段明确（但多处外部公告为 2026-06-15）                                                                                    | Open Progress Prize 以 2026-04-09 截止时的榜单最高分判定；Final Deadline 若需精确，以 Kaggle 页面为准（此处对“2026-06-15”按外部公告引用）                             | Kaggle 竞赛页/概览索引片段（含报名截止）；Open Progress Prize 描述；外部公告（非主办方）补充 Final Deadline citeturn26search2turn26search1turn20search0turn26search0          |
| 提交格式         | 必须提交 **LoRA adapter（rank≤32）**，打包为 `submission.zip`                                                                                                                                                      | `submission.zip` 内常见包含 `adapter_model.safetensors` 与 `adapter_config.json`（Notebook 示例普遍如此）；是否允许额外文件：未说明（但部分 Notebook 增加 README 等） | 官方讨论帖明确 rank≤32 与 submission.zip；提交示例 Notebook 显示 zip 内容 citeturn12search25turn18search5turn18search12                                         |
| 评估指标         | **准确率**：答对题目占比（proportion of correctly answered questions）                                                                                                                                               | 评测端会抽取“最终答案”；优先识别 `\boxed{}`；若未按格式输出可能记为 NOT\_FOUND/错误答案                                                                           | Kaggle 竞赛页索引片段；官方 Metric Notebook（extract\_final\_answer 示例）citeturn7search0turn18search1                                                       |
| 推理/采样参数（评测端） | 评测端示例包含：`max_lora_rank=32`、`max_tokens=7680`、`temperature=0.0`、`top_p=1.0` 等                                                                                                                             | 温度为 0 意味着近似确定性输出；参赛者应针对“单次、确定性生成”优化格式与稳定性                                                                                          | Kaggle 竞赛页索引片段（评测参数）citeturn18search3                                                                                                            |
| Prompt 约束    | 输入 prompt 长度严格上限 **<512 tokens**（讨论区明确）                                                                                                                                                                  | 这限制了“长上下文/多例 few-shot”策略，必须压缩模板与示例；题面本身也可能接近上限                                                                                     | 讨论区“评测流程与提交格式”相关帖索引片段 citeturn24search5                                                                                                          |
| 允许/禁止工具与资源   | 允许外部训练并上传 `submission.zip`（Kaggle 讨论问答中出现肯定回复）；允许蒸馏更大模型（讨论问答中出现肯定方向的回复）                                                                                                                                  | 评测环境侧可能无互联网（导致无法在线 pip），需离线依赖；外部数据是否允许：页面未在当前索引片段明确（保守做法：遵守 Kaggle 竞赛通用“数据与代码共享”规则并记录数据来源/许可）                                      | “可否外部训练”讨论与回复；“允许蒸馏更大模型？”讨论与回复；环境无网相关讨论 citeturn14search4turn16search2turn15search2                                                            |
| 代码/数据分享规则    | 禁止在队伍之外私下共享竞赛代码或数据；分享应公开在 Kaggle 论坛/Notebook；同时鼓励在 Kaggle Models 发布模型                                                                                                                                    | 具体惩罚条款细节：未说明（通常以 Kaggle 竞赛规则为准）                                                                                                    | 官方公告/提醒贴索引片段 citeturn14search1turn23search4                                                                                                     |
| 排名榜规则        | 公开榜使用约 50% 测试数据；最终结果以私有集为准                                                                                                                                                                               | 私有集具体规模、是否有多阶段/最终重算：未说明                                                                                                            | Kaggle Leaderboard 索引片段 citeturn13search0                                                                                                        |
| 奖励与资格限制      | 前三名：1st $25,000 + 5 DGX Sparks；2nd $15,000 + 2 DGX Sparks；3rd $5,000 + 1 DGX Spark；Open Progress Prize 以 4/9 截止最高分；Open Contribution Awards 要求最终榜单前 10% 才纳入评选；每位符合条件参赛者最多 1 台 DGX Spark；获奖需发布公开 Notebook | Open Contribution Awards 的具体评审标准/打分 rubric：未说明（但强调“有意义推进推理表现”）                                                                     | Kaggle 竞赛页/概览索引片段；Open Progress Prize 描述；前 10% 要求描述；公开 Notebook 获奖资格要求 citeturn19search2turn20search0turn22search0turn20search1turn23search2 |

## 关键文件与官方链接导航

以下清单优先选择“竞赛页/官方附件/主办方发布”的资源；由于 Kaggle 页面本身包含多入口（Overview / Data / Leaderboard / Discussion / Metric / Code），这里用“可点击引用”作为链接入口。

竞赛页面与机制入口（官方）

- 竞赛主页面（目标、奖项、时间线摘要、提交要求等汇总入口）。citeturn26search1turn19search0
- Overview（奖项条目与 “Open Contribution Awards” 相关说明可在此处被索引到）。citeturn19search2turn21search1
- Data（字段释义：`prompt` 含输入-输出示例与查询；提供 sample test 用于编写提交）。citeturn24search0turn24search14
- Leaderboard（公开榜约 50% 测试集、私有榜用于最终排名）。citeturn13search0

评测脚本与提交示例（官方/竞赛资产）

- **NVIDIA Nemotron Metric**：官方 Metric Notebook/脚本入口，包含 `extract_final_answer` 的行为示例（如优先 `\boxed{}`）。citeturn18search1turn17search0
- **NVIDIA Nemotron Submission Demo**：官方提交演示 Notebook（展示如何打包 `submission.zip`）。citeturn12search8turn18search5
- Baseline/Starter Notebook（社区广泛引用的起步模板、离线依赖处理、将答案放入 `\boxed{}` 的提示语）。citeturn15search13turn24search22

规则澄清与公告贴（讨论区中更接近“官方口径”的部分）

- “NVIDIA Nemotron 3 Reasoning Challenge”公告类讨论帖：包含提交必须为 rank≤32 LoRA + `submission.zip`、以及代码共享需公开等提醒。citeturn12search25turn14search1turn23search4
- “Evaluation Pipeline & Submission Format”相关讨论：出现 **prompt 长度 <512 tokens**、答案格式 `\boxed{}` 等关键约束线索。citeturn24search5turn24search8
- “Can We Train Externally and Upload submission.zip?”：关于是否允许外部训练后上传 LoRA 的问答线索（出现肯定回复）。citeturn14search0turn14search4

主办方/官方生态补充资源（Nemotron/NeMo 官方）

- Nemotron 官方开发资源仓库（训练配方、cookbook、数据与端到端示例的集合入口）。citeturn17search2
- Nemotron 数据集与官方数据说明入口（Nemotron datasets、10T tokens/18M SFT samples 等描述）。citeturn16search6
- Nemotron 3 白皮书（架构、推理预算控制、RL 环境等能力背景）。citeturn15search21
- NVIDIA 文档：如何启用/控制 Nemotron 3 的“thinking / reasoning budget”（对理解“推理 token 与输出格式分离”很关键）。citeturn14search2

## 讨论区与社区经验要点

截至 2026-03-28，竞赛仍处于进行期（报名截止 2026-06-08；中期截止 2026-04-09），因此 **无官方获奖方案**；同时也尚未出现“官方认定的冠军解法复盘”。citeturn26search1turn20search0 本节总结讨论区与高分 Notebook（可被搜索索引到的部分）反复出现的“共识性工程要点与策略趋势”。

答案抽取与格式是第一优先级（比提升推理更“先验”）\
官方 metric 的 `extract_final_answer` 示例表明：评测会从整段生成文本中抽取最终答案，并**优先匹配** **`\boxed{}`**（例如 `The answer is \boxed{42}` 会被抽取为 `42`）。citeturn18search1turn18search4 社区 Notebook 明确警告：**模型即使推理正确，但若未用** **`\boxed{}`** **输出，可能直接 0 分**，并给出不同 prompt 格式强度的经验排序。citeturn24search2 这意味着任何训练/推理改进前，必须先把“最终答案稳定落入 `\boxed{}` 且不夹杂多余字符”当作硬约束来优化。citeturn24search2turn24search22

输入长度与“短 prompt 适配”限制很真实\
讨论区出现关键信息：**输入 prompt 严格上限 <512 tokens**。citeturn24search5 考虑到题面 `prompt` 本身就包含多组输入-输出示例与查询，参赛者能额外添加的系统提示/格式指令空间非常有限；这会削弱“长 few-shot 模板”带来的收益，反而推高“短指令、强约束输出格式、稳定行为”的重要性。citeturn24search0turn24search5

数据解析、题型分桶与“结构化训练样式”是主流方向之一\
若把 `prompt` 视为半结构化文本，社区常见做法是：解析出“示例对（examples）+ 查询（query）”，再将样本按可观察特征分桶（如是否包含长二进制串、特定关键字形态、表格样式等），从而：\
一是做更合理的训练/验证切分；二是为不同桶设计更短、更定制的指令模板；三是支持更有针对性的合成数据。citeturn24search4turn24search13turn24search19 还有 Notebook 尝试总结“6 类 puzzle type 并配套 rule solver 思路”，反映出参赛者在把任务“类型化/可程序化”以减少模型自由度。citeturn24search2turn24search13

训练侧：LoRA rank 上限与“只改关键层/专家”成为可见的调参主题\
官方明确 **LoRA rank≤32**。citeturn12search25turn18search3 许多 Notebook 会围绕这一上限调 `alpha/rank` 比例、选择注入层（例如只在“敏感层/部分层”注入 LoRA，或结合 MoE/专家层的选择性微调），并出现从 SFT 走向 GRPO 的流水线式尝试。citeturn14search7turn18search13turn25search3

工程侧：离线依赖与环境约束频繁被讨论\
讨论区有人反馈在 Blackwell 加速器环境“互联网禁用、无法在线 pip”，需要离线安装包或预先准备 wheel cache。citeturn15search2turn15search6 这对“可复现实验”与“Notebook 一键跑通”提出更高要求，也与竞赛强调公开 Notebook 的资格条件形成一致的工程导向。citeturn23search2turn15search2

关于外部训练与蒸馏\
讨论与回复线索显示：**可以在外部训练后上传** **`submission.zip`**；同时也出现“允许蒸馏更大模型”的肯定方向回复。citeturn14search4turn16search2 但外部数据的许可边界在当前可索引内容中不够清晰；保守建议是在 Notebook 中记录数据来源、许可证与过滤流程，并优先使用 Nemotron 官方开放数据与可商用许可数据集。citeturn16search6turn23search2

## 可行建模与实验路线对比

本节给出 3 条“可落地、互相差异足够大”的路线。由于评测是“提交 LoRA + 评测端固定推理参数（如 temperature=0）+ 自动抽取最终答案”，路线设计重点放在 **稳定性、格式控制、可验证奖励** 这三类杠杆上。citeturn18search3turn18search1turn24search2

### 策略路线概述

路线 A：格式与短 prompt 强约束 + 小步 SFT（低成本起量）\
所需资源：1×GPU（本地或云）即可；若显存紧张，可用 QLoRA 进行 4-bit 训练。citeturn25search1\
关键思路：先把输出格式（`\boxed{}`）做到“几乎零失误”，再用少量 SFT 把模型的“题面解析→规则归纳→最终答案输出”路径固化成稳定行为。citeturn18search1turn24search2\
实施步骤（关键点）：

1. 数据解析：把 `prompt` 切成“示例区 + query 区”，并构造最短系统指令（例如只保留“最终答案必须 `\boxed{}`”）。citeturn24search4turn24search22
2. 训练样式：训练输出中把最终答案明确写成 `\boxed{...}`（可在训练 target 中强制），并对“NOT\_FOUND/无 boxed”样本做惩罚式重采样。citeturn18search1turn24search2
3. LoRA 配置：rank=32 上限内优先调 layer 选择与 `alpha`，避免盲目加大训练步数导致过拟合公开榜。citeturn12search25turn18search13\
   粗略时间/算力：约 3–12 GPU·小时（含数据清洗 + 1–3 次训练迭代）。\
   预期优缺点：最快建立可提交强基线；但上限受限于训练数据规模与任务多样性。

路线 B：高质量合成数据 + 蒸馏式 SFT（中成本、上限更高）\
所需资源：除 1×GPU 外，还需一个“教师模型/强推理模型”生成合成样本（可用开源模型或更大 Nemotron/其他 open model）；并需要严格过滤与一致性检查。citeturn16search2turn16search6\
关键思路：把 `train.csv` 看作“任务定义与格式规范”，用教师模型为同分布或近分布问题生成更丰富的推理轨迹与答案，再对学生（Nemotron 3 Nano + LoRA）做 SFT。蒸馏被讨论为允许方向。citeturn16search2turn24search18\
实施步骤（关键点）：

1. 题型分桶：按 prompt 特征分桶（regex/关键词），分别生成合成题与参考解，避免单一模式污染。citeturn24search13turn24search19
2. 过滤：至少做三类过滤——(i) boxed 格式合规；(ii) 参考答案可被统一抽取；(iii) 与原训练集风格一致（长度、符号、数字格式）。citeturn18search1turn24search2
3. 课程学习（curriculum）：先训练“格式与解析”，再训练“难题推理”，最后混合回放以稳住泛化。\
   粗略时间/算力：约 20–80 GPU·小时（取决于合成规模与过滤）。\
   预期优缺点：比路线 A 更可能突破；但合成质量与分布偏移是主要风险。

路线 C：SFT 起步 + 可验证奖励的 GRPO/RL（高成本、潜在最高）\
所需资源：更长训练时间；建议使用 TRL 的 GRPOTrainer 或 NVIDIA 系列 RL 工具链；并需高效 rollout/采样与稳定的 reward 设计。citeturn25search3turn17search8turn25search38\
关键思路：该任务最终以“正确答案”判定，天然适合 **可验证奖励**：只要能在训练端对模型输出做 `extract_final_answer`，并与 gold answer 比对，就能构造 0/1 奖励或分段奖励；同时增加“boxed 合规奖励”“长度/啰嗦惩罚”作为辅助 reward，逼近评测端行为。citeturn18search1turn25search3turn25search27\
实施步骤（关键点）：

1. 先做路线 A 的 SFT，让模型达到“格式稳定 + 基础准确率可用”。citeturn18search1turn24search2
2. GRPO 阶段：以 group rollout 生成多个候选，按 reward 排序更新；reward 至少包含“答案正确”“boxed 合规”。citeturn25search3turn25search27
3. 稳定化：使用 reference policy（KL 约束）或采用社区/文档建议的 β 设置策略，避免崩坏与过长输出。citeturn25search3turn25search19\
   粗略时间/算力：约 80–300 GPU·小时（高度依赖 rollout 数、序列长度与实现效率）。\
   预期优缺点：理论上最有机会显著提升推理正确率；但工程复杂度与算力成本最高。

### 三路线关键维度对比表

| 维度       | 路线 A：短 prompt + 小步 SFT | 路线 B：合成数据蒸馏 SFT | 路线 C：SFT + GRPO/RL           |
| -------- | ---------------------- | --------------- | ---------------------------- |
| 准确性潜力    | 中（先保格式与稳定）             | 中-高（取决于合成质量）    | 高（若 reward 设计与 rollout 高效）   |
| 实现难度     | 低-中                    | 中               | 高                            |
| 计算成本（粗略） | 3–12 GPU·小时            | 20–80 GPU·小时    | 80–300 GPU·小时                |
| 可解释性     | 中（可做错误分析/分桶）           | 中（需追溯合成来源）      | 低-中（RL 过程更黑箱）                |
| 主要风险     | 过拟合公开榜；格式细节翻车          | 分布偏移；合成噪声放大     | 训练不稳定；输出长度偏置；工程踩坑            |
| 最关键成功因素  | `\boxed{}` 零失误 + 稳定模板  | 高质量过滤与课程学习      | Reward 设计 + rollout 效率 + 稳定化 |

## 工程化实现与调优建议

本节给出更“可直接照做”的建议，尽量围绕竞赛最硬的约束：**prompt<512 tokens、temperature=0 的确定性生成、答案抽取依赖 boxed**。citeturn24search5turn18search3turn18search1

数据处理与增强\
训练数据虽不算极大（社区读取为约 9,500 条），但 `prompt` 是高密度信息（示例+查询），建议优先做“结构化解析”而不是盲目拼接。citeturn12search1turn24search0turn24search4

- 解析器：提取示例对与 query；同时保留原 prompt 以兼容评测端输入。citeturn24search4turn24search0
- 轻量增强（低风险）：规范化空格、统一数学符号/括号、统一数字格式，并确保不改变语义；这些变化可提升模型对“格式噪声”的鲁棒性。
- 目标增强（高收益但需谨慎）：仅围绕“最终答案输出格式”做增强：把同一答案用不同自然语言包裹，但最终都落在 `\boxed{}`；用于训练模型学会忽略前文冗余并稳定给出 boxed。citeturn18search1turn24search2

训练损失与优化策略

- LoRA 的出发点是冻结预训练权重，仅训练注入的低秩矩阵，从而显著降低训练参数与内存占用；适合本赛这种“只能提交适配器”的后训练设定。citeturn25search0turn25search2
- 若显存/成本受限，QLoRA 通过“冻结 4-bit 量化基座 + 训练 LoRA”实现大模型单卡微调，是做快速迭代与 ablation 的实用路线。citeturn25search1turn25search9
- 强化“最后答案 token”的学习：实现上可用两种可落地技巧：
  1. **输出模板固定**：训练 target 末尾强制写 `\boxed{ans}`，减少自由度；citeturn18search1turn24search22
  2. **样本重加权**：对“未 boxed”“抽取失败”的样本提高采样概率或加大 loss 权重，优先修复致命失分点。citeturn24search2turn18search1

学习率与训练日程

- 小数据 + 高容量模型常见风险是快速过拟合；建议从短周期试验开始（例如 0.3–1 epoch），用严格的验证集与格式合规率（boxed 合规率）双指标判停。
- 采用 warmup + cosine/linear decay 是稳健的默认选择；若观察到“输出更长但不更准”，优先降低学习率并加入长度惩罚（见下）。citeturn25search3turn25search27

验证策略与防过拟合\
公开榜只覆盖约 50% 测试集，明显存在“对公开榜过拟合、私有榜翻车”的风险。citeturn13search0

- 分桶验证：把训练集按 prompt 特征分桶后做分层抽样验证，避免验证集只覆盖“容易题型”。citeturn24search13turn24search19
- 指标拆解：至少同时跟踪
  1. boxed 合规率（抽取成功率），
  2. 准确率（抽取后与 gold 比对），
  3. 平均输出长度（防止无意义变长）。citeturn18search1turn18search3

推理与后处理（在“只能交 LoRA”的前提下）\
由于评测端是固定推理参数（`temperature=0` 等），你无法依赖随机采样的 self-consistency；能做的是把“推理过程与最终答案分离”固化成行为模式：例如指导模型先内部推导再输出 boxed，且 boxed 行独占、无多余文本。citeturn18search3turn18search1turn14search2

模型压缩/加速建议（用于研发迭代，而非最终评测）\
最终评测通常由主办方统一加载 bf16 基座并应用 LoRA；你无法通过提交改变基座量化形态。citeturn12search25turn17search1 但在本地迭代阶段：

- 用 QLoRA/低精度训练降低门槛、加快 ablation。citeturn25search1turn25search9
- 若使用 GRPO/RL，优先采用文档/示例中强调的高效 rollout 与多 reward 组合，避免把算力浪费在“长而无用的输出”上。citeturn25search27turn25search35

## 推荐工具与参考资料

下面按“与本赛直接相关程度”排序，并优先给出官方/原始论文或官方文档。

LoRA/QLoRA 与 PEFT 基础（强相关）

- LoRA 原论文：提出低秩适配以减少可训练参数，适配“冻结底座、训练适配器”的范式。citeturn25search0turn25search12
- QLoRA 原论文：冻结 4-bit 量化底座并训练 LoRA，在单卡上微调大模型的代表方法。citeturn25search1turn25search5
- Hugging Face PEFT 文档（LoRA 与适配器管理）。citeturn25search10turn25search2turn25search14
- Transformers 与 PEFT 集成说明（工程集成层）。citeturn25search22

GRPO/RL 后训练（路线 C 强相关）

- Hugging Face TRL 文档总览（SFT/GRPO/DPO 等）。citeturn25search7turn25search38
- TRL 的 GRPO Trainer 文档与实现说明（含对 KL/长度偏置等细节注释）。citeturn25search3turn25search19
- Hugging Face Cookbook：多 reward 的 GRPO 推理训练示例（可直接迁移“boxed 合规奖励 + 正确性奖励”）。citeturn25search27

Nemotron/NeMo 官方生态（强相关）

- Nemotron 开发资源仓库（训练配方、cookbook、数据与端到端示例）。citeturn17search2
- Nemotron 数据集集合与开放数据说明（优先作为外部数据来源）。citeturn16search6
- Nemotron 3 白皮书（架构、推理预算、RL 环境）。citeturn15search21
- NVIDIA 文档：Nemotron 3 reasoning / thinking budget 控制方式。citeturn14search2

竞赛强相关“官方脚本/示例”（必读）

- 官方 Metric（答案抽取、boxed 优先级）。citeturn18search1turn17search0
- 官方 Submission Demo（submission.zip 的构建方式）。citeturn12search8turn18search5

### 从数据到提交的工作流（Mermaid）

```mermaid
flowchart LR
  A[读取 train.csv / sample test.csv] --> B[解析 prompt: 示例区 + query 区]
  B --> C[构造训练样式: 最终答案必须 \\boxed{ans}]
  C --> D[选择路线: SFT 或 合成蒸馏 或 SFT+GRPO]
  D --> E[训练 LoRA (rank<=32) 输出 adapter_model.safetensors + adapter_config.json]
  E --> F[本地/离线验证: extract_final_answer + boxed 合规率 + 准确率]
  F --> G[打包 submission.zip]
  G --> H[提交到 Kaggle]
  H --> I[公开榜反馈(约50%测试集) -> 迭代]
```

