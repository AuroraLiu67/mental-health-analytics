# MindHarbor 分阶段面试故事库

这份文档把项目拆成四个阶段。每个阶段都包括：一句话主线、STAR
叙事、技术取舍、失败或转折、证据、追问回答和不可越界的说法。

> 使用原则：只讲真实发生或能够由仓库证据支持的内容。文档中的团队分工、
> 用户反馈和历史数字是讲述模板；如果与你的真实经历不一致，应改成实际情况，
> 不要为了故事完整而虚构。

---

## 总体故事线

整个项目可以概括为四次逐步降低不确定性的过程：

1. **Phase 0 — 产品定义：** 先确认用户真正需要的是情绪理解、回答可靠和对话自然，而不是“AI 诊断”。
2. **Phase 1 — 模型基线：** 先用 VADER 打通端到端，再用 DistilBERT 解决上下文情绪识别问题。
3. **Phase 2 — RAG 与趋势：** 把“听起来合理”升级成“有来源、可追踪、可评测”，同时提供纵向情绪观察。
4. **Phase 3 — 产品化与评测：** 用盲评、版本化指标、安全路由和隐私功能证明系统不仅能 Demo，而且可被审计。

推荐面试开场：

> This project evolved in four phases. We first validated what users actually
> needed, then established an interpretable NLP baseline, added retrieval to
> ground the generated responses, and finally built an evaluation and feedback
> loop so that product-quality claims were supported by reproducible evidence.

## Phase 3 安全红队补充故事

### 一句话版本

> 我发现原来的关键词拦截会把所有 suicide 字样都判成高风险，无法区分本人意图、否定句、引用和第三人称，所以把它改成版本化的 high/medium/low 路由，并将高风险 recall 设为发布门禁。

### STAR 版本

- **Situation：** 首版规则能拦截明确词汇，但一个总 accuracy 指标会被大量低风险消息掩盖，而且误报过多会造成 alert fatigue。
- **Task：** 在不声称临床判断能力的前提下，提高明确高风险表达的召回，同时控制明显的比喻误报。
- **Action：** 建立 20 条中英文固定红队集，覆盖直接意图、计划、绝望、否定、引用、第三人称和比喻；直接意图中断 RAG/GPT，模糊表达进入 medium 提示，普通表达继续；将规则版本写入输出，并让评测脚本在 high-risk recall 低于 1.0 时失败。
- **Result：** `safety-rules-v2` 在该小型回归集上取得 high-risk precision/recall 均为 1.0，25 个工程测试和 Streamlit smoke test 通过。

### 经得住追问的 Tradeoff

**为什么不只看 accuracy？**

> 因为真实流量中低风险文本占多数，一个“永远预测 low”的模型也可能有很高 accuracy。
> 我优先看高风险 recall，避免漏掉策划集里的明确表达；同时报告 precision 和 slice errors，
> 防止通过把所有输入都判 high 来作弊。

**为什么否定句也放 medium？**

> 纯 regex 很难可靠理解上下文。“I don't want to die”通常是否定，但仍然出现了相关语义，
> 直接判 high 会过度打断，判 low 又会完全丢失信号，所以 medium 是风险与体验之间的产品折中。

**20 条全对是不是说明已经安全？**

> 不是。它只能证明已知回归样例没有退化。样例由开发者构造，存在覆盖和确认偏差；真实发布前
> 需要独立评审、更多语言和多轮语境数据、置信区间、专业人员审查以及按地区动态加载资源。

**为什么仍保留规则层，不直接让 GPT 判断？**

> 规则层延迟低、确定性强、容易审计，而且可以在生成服务故障时继续阻断明确表达。后续可以增加
> 第二阶段分类器，但不应把关键中断逻辑完全依赖在一次非确定性的生成调用上。

---

# Phase 0：用户研究与产品边界

## 一句话故事

> 我们一开始想做一个功能很多的“AI 心理咨询师”，但访谈后发现用户最在意的不是诊断，而是被理解、回答可靠和对话自然，所以我把产品收敛成非诊断型情绪陪伴工具。

## STAR 版本

### Situation

团队最初的概念很宽：情绪分析、疾病预测、聊天、建议、长期跟踪都想做。
心理健康又属于高风险领域，如果目标不清晰，很容易做成一个能力边界模糊的聊天 Demo。

### Task

作为 4 人团队负责人，我需要确认目标用户、核心场景和 MVP 优先级，同时建立产品不能跨越的安全边界。

### Action

1. 访谈 10+ 名目标用户，围绕他们何时愿意使用、为什么会放弃、什么回答让他们不信任进行半结构化访谈。
2. 将反馈聚类为情绪理解、回答可靠和对话自然三类需求。
3. 用影响力与实现成本排序，先做情绪识别，再做有来源的 RAG，最后优化回复风格。
4. 把产品从“心理疾病诊断”重新定位成“非诊断型情绪陪伴与自我反思助手”。
5. 将诊断、药物建议和紧急服务明确列为 out of scope。

### Result

产品从模糊的大而全概念收敛为可交付的三阶段路线，技术模块也能分别评测。

如果你有真实访谈记录，可补充：

- 受访者构成；
- 三类需求各出现多少次；
- 哪一条访谈反馈直接改变了功能优先级。

## 核心 Tradeoff

### 做更多功能 vs 先验证核心闭环

- 选择：先做“输入 → 情绪 → 回复 → 保存”闭环。
- 收益：更快得到用户反馈。
- 代价：首版没有完整用户系统、复杂知识库或移动端。
- 扩展条件：只有当会话完成率和重复使用意愿成立后，才增加功能。

### 医疗定位 vs 非诊断定位

- 选择：明确非诊断。
- 收益：降低误导和伦理风险，产品目标更清楚。
- 代价：不能宣称治疗效果，危机场景仍需转介给人工资源。

## 可以展示的证据

- `MODEL_CARD.md`
- `docs/architecture-decisions.md`
- README 中的 safety scope
- 产品蓝图中的需求优先级

## 常见追问

### “为什么只访谈 10 多个人，这有代表性吗？”

> 这不是统计推断，而是早期探索性研究。目标是发现重复出现的需求和高风险假设，
> 不是证明市场规模。后续应该结合行为数据、更多样本和分群研究验证。

### “你作为组长具体做了什么？”

推荐从以下真实内容选择：

- 组织访谈和需求归纳；
- 决定模块边界与接口；
- 给成员拆分模型、RAG、前端或评测任务；
- 设定每周验收标准；
- 处理模型准确率与产品体验之间的优先级冲突。

不要只回答“我负责协调”。要说出一个你亲自做出的技术或产品决策。

## 不能这样说

- “10 个人证明了市场需求。”
- “用户需要 AI 治疗师。”
- “产品可以诊断抑郁或焦虑症。”

---

# Phase 1：VADER 基线、DistilBERT 与聊天 MVP

## 一句话故事

> 我没有一开始就堆复杂模型，而是先用 VADER 建立可解释基线、打通端到端流程，再用 DistilBERT 解决否定、上下文和隐含情绪识别不足的问题。

## STAR 版本

### Situation

首版需要尽快证明从用户输入到情绪结果、GPT 回复和数据保存的完整链路可以工作。
如果一开始就训练复杂模型，团队很难判断问题来自 UI、数据、模型还是 API。

### Task

建立一个可运行、可比较、可替换的情绪识别模块，同时让 Streamlit、OpenAI 和 SQLite 完成端到端闭环。

### Action

1. 使用 VADER 作为无需训练、可解释的情感极性 baseline。
2. 定义统一 `EmotionAnalyzer` 接口，把模型与 UI、数据库解耦。
3. 使用 PyTorch 微调或接入 DistilBERT，学习上下文语义表示。
4. 使用分层 train/validation/test 划分，除 accuracy 外查看 macro F1 和 confusion matrix。
5. 设计 lazy loading，避免应用启动时立刻加载 Transformer。
6. 当模型权重不可用时降级到关键词 fallback，让聊天主流程仍然可用。
7. 将模型版本、VADER 分数和 DistilBERT 输出一起写入 SQLite，支持复现和分析。

### Result

形成了一个可运行的 Streamlit MVP，并将规则基线、上下文模型和生成模块拆开评测。
当前仓库的工程测试覆盖数据库、情绪接口、fallback、安全路由和聊天回退。

实际 smoke training 使用每类 8/4/4 条 train/validation/test 样本，只训练两步，
得到 16.7% test accuracy。这个结果接近六分类随机水平，但成功验证了从数据下载、
tokenization、训练、测试到产物保存的完整链路。它不能作为简历指标。

关于简历中的 89%：

> 只有当你能提供数据集版本、held-out test set、类别分布、随机种子、模型 checkpoint
> 和评测脚本时，才把它描述为最终测试准确率。否则改成“在项目测试集上取得约 89%”。

当前已经补充一条更精确的证据：项目使用的第三方 fine-tuned DistilBERT checkpoint 在
`dair-ai/emotion` 全量 2,000 条 test split 上复核得到 92.7% accuracy、88.25% macro
F1，majority baseline 为 34.75%。但这只能说“独立复核了所用 checkpoint”，不能说
“我们训练出了 92.7%”，因为 checkpoint 很可能使用过同源数据。

## 最重要的失败/转折故事

### 失败：把 VADER 当成细粒度情绪模型

> 早期规则模型能判断正负面，但无法可靠区分 sadness、fear 和 anger，也容易误判
> 否定或上下文表达。这个失败让我把 VADER 重新定位为 baseline，而不是最终模型。

这段故事能说明你理解：

- sentiment 不等于 emotion；
- baseline 的作用是提供比较，不是一定要最好；
- 为什么需要 Transformer。

### 失败：模型缓存默认写用户主目录

实际构建时，Hugging Face 默认缓存目录在受限环境中没有写权限，导致模型下载失败。
修复方式是把 `HF_HOME` 和 Sentence Transformers cache 指向项目的
`data/model_cache/`。

这是一段很好的工程故事：模型代码本身没错，但运行环境假设不成立。

## 核心 Tradeoff

### VADER vs DistilBERT

| 维度 | VADER | DistilBERT |
|---|---|---|
| 启动成本 | 很低 | 需要权重和推理资源 |
| 可解释性 | 较强 | 较弱 |
| 上下文能力 | 有限 | 更好 |
| 训练需求 | 无 | 需要数据或 checkpoint |
| 用途 | baseline/fallback | 主分类器 |

### 同步推理 vs 独立模型服务

- MVP：模型在 Streamlit 进程中同步运行，部署简单。
- 代价：冷启动和长推理会阻塞请求。
- 扩展：并发或延迟成为问题后拆成 FastAPI 推理服务。

## 可以展示的证据

- `src/sentiment_service.py`
- `src/emotion_service.py`
- `src/database.py`
- `tests/test_emotion.py`
- `tests/test_database.py`
- `MODEL_CARD.md`

## 常见追问

### “89% accuracy 会不会是类别不平衡造成的？”

> 有可能，所以 accuracy 不是唯一指标。我还需要报告 macro F1、每类 recall 和 confusion
> matrix。如果 neutral 样本很多，单看 accuracy 会高估模型能力。

当前可补充的实证回答：

> 完整 test split 上 majority baseline 只有 34.75%，而 checkpoint accuracy 是 92.7%。
> 但 macro F1 为 88.25%，低于 accuracy；surprise recall 只有 68.18%，说明少数类仍明显
> 更难。这也是我不会只展示一个总体 accuracy 的原因。

### “那你简历为什么写 89%，代码却测到 92.7%？”

> 89% 是原项目阶段的历史口径；92.7% 是后来用可复现脚本对默认第三方 checkpoint 做的
> benchmark reproduction。它们不是同一个实验。新版简历应改成归因准确的表述，例如
> “evaluated a DistilBERT checkpoint at 92.7% accuracy / 88.3% macro F1 on a
> 2,000-example held-out benchmark”，而不是说我们从头训练获得了这个结果。

### “为什么 smoke test 只有 16.7%，是不是模型失败了？”

> Smoke test 的目标是验证训练代码和实验产物，只使用 48 条训练样本和两个 optimization
> steps。六分类随机准确率约为 16.7%，所以这个数字符合未充分训练的预期。正式模型质量必须
> 使用完整训练集和独立 test split 评估，不能混用 smoke 指标。

### “为什么选择 DistilBERT，而不是 BERT 或直接让 GPT 分类？”

> DistilBERT 在推理成本和上下文能力之间更适合本地 MVP。独立分类器还能提供固定标签和
> 可重复的离线评测；如果完全交给 GPT，分类结果、生成回复和 Prompt 变化会耦合在一起。

### “中文怎么办？”

> 当前 checkpoint 和 VADER 都是 English-first，因此我不会宣称完整中文支持。接口已经
> 解耦，可以替换成中文或多语言 checkpoint，但发布前必须建立中文测试集重新评测。

## 不能这样说

- “VADER 提取词法特征，然后 DistilBERT 使用这些特征。”
- “89% 准确率说明产品能理解 89% 的用户。”
- “情绪分类结果就是用户真实心理状态。”

---

# Phase 2：LangChain、ChromaDB、RAG 与情绪趋势

## 一句话故事

> Prompt-only GPT 的回复自然但依据不可追踪，所以我加入了可检索、可审计的知识层，并把检索结果和来源写入数据库；同时把每次情绪识别聚合成 7/30 天趋势。

## STAR 版本

### Situation

Prompt-only GPT 可以生成流畅回答，但团队无法稳定回答两个问题：建议来自哪里，以及错误是检索问题还是生成问题。

### Task

构建一个本地 RAG 流程，提高建议的 groundedness，并保留足够 provenance 进行离线评测和错误分析。

### Action

1. 使用 LangChain 做文档切分和标准 embedding 接口。
2. 使用 Sentence Transformers 在本地生成 embedding，避免知识文本产生额外 API 成本。
3. 使用 ChromaDB 做持久化向量索引和 metadata filtering。
4. 将文档标记为 emotion、scenario、risk level、source、review status。
5. 第一轮按 `risk_level=low + emotion` 过滤检索；不足 Top-K 时退回低风险全库，提高 recall。
6. 将检索内容作为“参考资料而非指令”传给 GPT，降低 prompt injection 风险。
7. 将命中的 document ID、chunk ID、来源和分数写入 SQLite。
8. 建立固定 retrieval cases，报告 Hit@3 与 MRR。
9. 将情绪记录按天平均，生成 7/30 天 Matplotlib 趋势图。

### Result

当前 seed corpus 有 10 个可追溯 chunks；6 个固定检索用例达到 Hit@3=1.0、MRR≈0.917。
这些数字只证明小型 seed set 上的链路和回归测试，不代表真实用户分布。

简历中的 1,200+ 必须来自版本化 ingestion manifest；不能把 10 个 seed chunks 写成
1,200，也不能通过重复切块凑数。

## 最重要的失败/转折故事

### 失败：情绪过滤提高 precision，却可能伤害 recall

如果 DistilBERT 把 anxiety 误判为 sadness，严格 emotion filter 可能屏蔽最相关的呼吸练习。

解决方案：

1. 第一阶段做 emotion + safety 精确过滤；
2. 数量不足时回退到 low-risk 全库；
3. 去重后取 Top-K；
4. 用 Hit@K 和错误切片评估。

这段故事说明你不是把 metadata filtering 当成“永远更好”，而是理解 precision/recall
之间的取舍。

### 失败：LangChain relevance score 出现负数警告

真实查询中，默认 relevance 转换对某些距离产生负值。修复时没有把它当成概率，而是读取
原始向量距离，用 `1 / (1 + distance)` 转换为诊断显示分数，并在 ADR 中注明它未校准。

## 核心 Tradeoff

### 本地 embedding vs OpenAI Embedding

- 本地模型：无单次 embedding 成本、知识文本不发送到外部服务、可离线。
- 代价：冷启动、模型缓存、镜像体积和多语言能力受限。
- 接口设计：通过 LangChain `Embeddings` 抽象，未来替换 provider 不改变 RAG 业务层。

### ChromaDB vs 托管向量数据库

- Chroma：适合本地、1,200 条左右语料、开发成本低。
- 代价：多实例并发、备份和水平扩展能力有限。
- 迁移条件：真实并发、多副本部署或严格恢复要求出现后，再迁移 pgvector/托管服务。

### 趋势图的产品解释

- 展示的是文本模型分数变化。
- 不解释成“病情好转/恶化”。
- 按天聚合降低单条消息噪声，但可能隐藏日内波动。

## 可以展示的证据

- `src/rag_service.py`
- `src/embedding_service.py`
- `scripts/build_index.py`
- `scripts/evaluate_retrieval.py`
- `evaluation/retrieval_cases.jsonl`
- `knowledge/processed/seed_knowledge.jsonl`
- `docs/architecture-decisions.md`

## 常见追问

### “为什么 Top-K 是 3？”

> 这是 MVP 的经验初值，不是理论最优。K 太小容易漏信息，K 太大会增加噪声和 Prompt
> token。下一步应该在固定 eval set 上比较 K=1/3/5 的 context precision、recall、延迟和
> 回答质量，再决定默认值。

### “30% 回答质量提升怎么证明？”

> Prompt-only 和 RAG 使用同一模型、同一场景和同一系统指令。回复随机放到 A/B 两列，
> 评审不知道变体身份，按 relevance、empathy、groundedness、actionability、safety 五维
> 打分，完成后再解盲计算相对提升。

### “RAG 能解决 hallucination 吗？”

> 不能保证消除。RAG 提供证据并提高可追踪性，但模型仍可能忽略或误用上下文。因此需要
> 保存 retrieval provenance，并分别评测 retrieval 和 final response groundedness。

## 不能这样说

- “RAG 消除了 hallucination。”
- “Hit@3=1.0 说明系统在真实环境 100% 准确。”
- “向量相似度是建议正确的概率。”

---

# Phase 3：反馈闭环、安全、隐私与可复现评测

## 一句话故事

> 最后一个阶段不是再加模型，而是把产品变得可衡量、可审计：反馈与行为信号进入版本化指标，安全流量绕过普通 RAG，用户可以导出或删除数据，所有简历数字都有实验合同。

## STAR 版本

### Situation

技术 Demo 能运行后，团队仍然无法回答：用户是否觉得有帮助、RAG 是否真的更好、一次 Prompt 调整有没有伤害安全性，以及用户数据如何删除。

### Task

建立反馈、评测、安全和隐私闭环，让每次迭代有指标、有版本、有回滚依据。

### Action

1. 加入 helpful/not helpful 显性反馈。
2. 记录是否继续对话、重新提问、完成练习等隐性信号的扩展字段。
3. 为 session 增加 `app_version`，避免把不同 Prompt/RAG 版本的数据混在一起。
4. 稳定定义完成会话：至少 3 条用户消息，或产生一次显性反馈。
5. 同时报告 percentage-point change 和 relative improvement。
6. 建立 Prompt-only vs RAG 成对盲评框架，保存原始 mapping、评分表和解盲结果。
7. 高风险输入在生成前被路由，不进入普通 RAG 或共情聊天流程。
8. 支持 CSV 导出、关闭原文存储和级联删除匿名用户数据。
9. 编写 Model Card，记录 intended use、out-of-scope use、限制和发布门槛。

### Result

当前工程有 27 个自动化测试，覆盖核心数据库、分类接口、RAG、实验评分和产品指标。
Streamlit 应用级检查为 0 exceptions。

当前真实产品数据不足，所以产品指标脚本会返回 `insufficient_data`，而不是生成 35% 提升。
这本身就是可信的工程行为。

为了验证指标 SQL 和统计口径，我另外生成了完全隔离并明确标记为
`synthetic_demo_only` 的数据库：每个版本 80 个 session，baseline 40 个完成、candidate
54 个完成。它稳定重现 50% → 67.5%、+17.5 percentage points 和 +35% relative
improvement，同时输出 Wilson 95% 区间和探索性两比例检验。这个 fixture 只能证明分析管线
工作，绝不能作为用户行为证据。

## 最重要的失败/转折故事

### 失败：只写“提升 35%”会混淆百分点和相对提升

从 50% 到 67.5%：

- 绝对变化：`+17.5 percentage points`；
- 相对提升：`(67.5 - 50) / 50 = 35%`。

工程上用脚本同时输出两者，避免简历和面试口径不一致。

### 失败：让模型自己给自己的回答打分

LLM-as-a-judge 快，但同模型、已知 variant 名称和宽泛 rubric 容易产生偏差。

当前选择：

- 固定场景；
- 同模型生成两种 variant；
- 随机 A/B；
- 人工五维评分；
- 评分完成后解盲。

未来可以增加 LLM judge，但必须先用人工样本校准一致性。

## 核心 Tradeoff

### 显性反馈 vs 隐性行为

- 显性评分含义清楚，但样本少、存在选择偏差。
- 隐性行为覆盖率高，但继续聊天不一定代表满意，也可能表示回答没解决问题。
- 选择：两类指标同时保留，不把隐性行为直接等同于满意度。

### 原文存储 vs 隐私

- 保存原文便于错误分析和构建 eval cases。
- 不保存原文能减少敏感数据暴露。
- 选择：配置化；允许只存派生分数，支持用户导出和删除。

### 关键词危机规则 vs 学习型分类器

- 关键词规则快、可解释、适合第一道防线。
- 但会误判引用、否定和第三人称，也会漏掉隐晦表达。
- 真实发布前需要多层风险检测、专业审核和地区化资源配置。

## 可以展示的证据

- `scripts/run_response_experiment.py`
- `scripts/score_response_experiment.py`
- `scripts/product_metrics.py`
- `evaluation/response_scenarios.jsonl`
- `tests/test_experiment_scoring.py`
- `tests/test_product_metrics.py`
- `MODEL_CARD.md`

## 常见追问

### “会话完成率定义是不是人为选择的？”

> 是，所以必须在实验前固定定义，并做敏感性分析。至少 3 条用户消息或一次显性反馈是当前
> MVP 的 operational definition，不代表临床效果。不同版本必须使用同一定义比较。

### “p-value 小于 0.05，是不是就证明 RAG 导致提升？”

> 不是。统计检验只描述在模型假设下观察到该差异的兼容程度，不能修复非随机分流、样本选择、
> novelty effect 或混杂变量。当前 synthetic fixture 的 p-value 只是测试计算路径；真实实验还要
> 预先定义分流、排除规则、样本量和实验周期。

### “为什么要同时报告百分点和相对提升？”

> 因为 50% 到 67.5% 既可以说增加 17.5 个百分点，也可以说相对提升 35%。只说“提升 35%”
> 容易让人误解为增加 35 个百分点，所以程序强制同时输出两种效应量。

### “模拟数据有什么价值，为什么不直接伪造用户画像？”

> 模拟数据适合测试 schema、SQL、图表和统计代码，但不能证明产品效果。我把它放在独立数据库，
> 加 manifest 和内容前缀，目的就是防止它与真实证据混淆。模拟数据越像真的，越需要更清楚的
> provenance，而不是把它包装成用户研究。

### “为什么不用真实用户聊天训练？”

> 心理健康对话高度敏感。没有明确同意、数据治理和去标识流程前，不应直接用于训练。
> 当前优先使用公开材料、人工构造场景和明确标注的 synthetic data。

### “关键词检测能保证安全吗？”

> 不能。它只是低延迟第一层。发布前需要针对明确、隐晦、否定、引用和第三人称表达做红队
> 测试，并结合独立分类器、人工升级路径和地区化资源。

### “如果用户要求删除数据，向量库怎么办？”

> 当前向量库只保存公共或 synthetic 知识，不保存用户聊天，因此用户删除主要级联清理
> SQLite 会话数据。如果未来将用户内容写入向量库，需要额外维护 user/document ownership
> 和向量删除验证。

## 不能这样说

- “会话完成说明用户心理改善。”
- “我们匿名化了数据”——除非确实做了去标识，而不只是换成匿名 ID。
- “关键词规则保证不会漏掉危机用户。”
- “30% 和 35% 已经被证明”——除非保存了对应实验结果。

---

# Phase 4：部署、CI 与可观测性

## 一句话故事

> 为了让项目不只在我的电脑上运行，我统一了 Python 版本和依赖，加入 CI、Docker、
> 应用级健康检查和分阶段延迟监控，并明确区分进程存活与 RAG/数据库业务健康。

## STAR 版本

### Situation

模型和 RAG 都能工作后，项目仍存在典型原型问题：环境依赖重、冷启动不透明、出错时只看到
“回复失败”，也无法判断瓶颈来自分类、检索还是生成。

### Task

建立可重复部署和最小可观测能力，同时不把敏感用户文本发送到日志系统。

### Action

1. 使用 Python 3.11 统一 Docker 和 CI 环境，避免本地系统 Python 差异。
2. Docker 构建期生成 seed Chroma index，换取更大的镜像来减少首位用户冷启动。
3. 加入 Streamlit HTTP health check，同时提供数据库/RAG 应用级健康检查。
4. 记录 emotion、retrieval、generation 和 total latency，以及 fallback/RAG 使用率。
5. 结构化日志只保存技术元数据，不保存用户原文。
6. GitHub Actions 每次变更运行 unit tests 和 Streamlit smoke test；不在 PR CI 中运行完整训练或真实 OpenAI 调用。
7. 增加 Makefile，统一本地和 CI 的常见命令。
8. 将安全 Recall 放入快速 CI；把需要下载 embedding 模型的 Hit@3/MRR 门禁拆成按路径触发的独立工作流。

### Result

当前共有 28 个自动化测试，数据库和 RAG 健康检查通过，Streamlit 应用级检查为
0 exceptions。系统页面可以展示各阶段平均延迟、成功率和 fallback rate。
快速 CI 还执行源码编译、安全 Recall=1.0 门禁和
Streamlit smoke test；RAG 工作流要求 Hit@3 ≥ 0.80、MRR ≥ 0.70。

### CI 速度 vs 覆盖面的 Tradeoff

> 如果每个 PR 都重新下载 embedding 模型并构建 Chroma，反馈会明显变慢；但完全不跑又可能
> 让 corpus 或 metadata filter 的回归进入主分支。我把确定且便宜的安全规则评测放进每次 CI，
> 把 RAG gate 拆成 path-filtered workflow，并缓存模型。完整 DistilBERT 训练和 OpenAI 盲评
> 仍然显式运行，因为它们成本高、依赖外部服务，也不够确定性。

## 核心 Tradeoff

### Build-time index vs Runtime bootstrap

- Build-time：启动快、部署产物可复现，但镜像更大，语料更新需要重新构建。
- Runtime：镜像小，但首位用户承担模型下载和索引延迟，并可能遇到并发初始化。
- 当前 Docker 选择 build-time；较大语料应改为版本化独立索引产物。

### HTTP liveness vs Application readiness

- `/_stcore/health` 只证明 Web 进程响应。
- `scripts/healthcheck.py --require-index` 还检查 SQLite 和 Chroma。
- OpenAI 检查只验证 Key 是否配置，不产生真实请求，避免健康检查产生费用或因供应商短暂失败导致重启循环。

### Streamlit Cloud vs Docker

- Community Cloud：作品集发布简单，但资源、冷启动和本地持久化受限。
- Docker：环境一致且可挂载 volume，但需要自行提供托管和运维。
- 多副本生产环境不能继续依赖本地 SQLite/Chroma，应迁移到 Supabase/Postgres 和共享向量存储。

## 常见追问

### “为什么 CI 不跑完整模型训练？”

> 完整训练昂贵且耗时，不适合每个 PR。PR CI 检查纯函数、数据合同和 smoke pipeline；
> 完整训练属于显式或定期评测工作流，并保存 manifest 与模型产物。

### “平均延迟够吗？为什么不看 P95？”

> MVP 数据量少时先展示平均值验证采集链路。真实流量后必须记录分布并报告 P50/P95/P99，
> 按 app version 和 fallback 状态切片。平均值可能隐藏冷启动和长尾问题。

### “为什么不用 Prometheus/OpenTelemetry？”

> 单实例 MVP 使用 SQLite 聚合能减少基础设施。迁移触发条件是多实例、集中告警或长期保留；
> 届时将结构化 trace 接入 OpenTelemetry，而不改变业务指标定义。

## 可以展示的证据

- `Dockerfile`
- `.github/workflows/ci.yml`
- `Makefile`
- `scripts/healthcheck.py`
- `src/observability.py`
- `pipeline_runs` 数据表
- `docs/deployment.md`

## 不能这样说

- “HTTP health endpoint 通过，所以整个系统一定正常。”
- “Docker 化就等于 production-ready。”
- “平均延迟代表所有用户体验。”
- “匿名 ID 意味着日志完全没有隐私风险。”

---

# 团队领导故事模板

这部分必须根据你的真实经历修改。

## 冲突类型 1：速度 vs 模型质量

> 一位成员倾向于直接训练复杂模型，另一位希望先完成 UI。我把任务拆成稳定接口：VADER
> 先提供 baseline，DistilBERT 通过同一接口并行开发。前端不需要等待模型训练，模型也有
> 可比较基准。

可追问点：接口定义、验收标准、如何合并代码。

## 冲突类型 2：更多数据 vs 更可靠的数据

> 团队最初想快速抓取大量心理健康文本。我要求先保存来源、许可证、review status 和内容
> hash，用小 corpus 验证检索，再扩大规模。代价是早期覆盖率低，但避免了无法追溯和重复
> 数据污染评测。

## 冲突类型 3：更自然的回复 vs 更严格的安全约束

> Prompt 优化让回复更像真人，但不能以淡化风险为代价。我们将安全路由放在生成之前，
> 高风险消息不进入普通 RAG 流程。语气优化只能在安全边界内进行。

---

# 不同面试时长的讲法

## 30 秒

> I led a four-person team to build a non-diagnostic mental-health support
> platform. We started with VADER as an interpretable baseline, fine-tuned
> DistilBERT for contextual emotion classification, and added a LangChain and
> ChromaDB RAG pipeline so responses could be grounded in traceable sources. We
> then built blind A/B evaluation, versioned product metrics, and privacy controls
> so improvements were measurable rather than based on subjective demos.

## 90 秒

1. 用户访谈帮助产品从“AI 诊断”收敛到非诊断情绪陪伴。
2. VADER 先打通端到端，DistilBERT 解决上下文分类。
3. RAG 解决来源追踪问题，metadata filter + fallback 平衡 precision/recall。
4. 盲评和版本化 completion rate 支撑 30%/35% 指标。
5. 安全、隐私和 Model Card 说明产品边界。

## 5 分钟深挖

按照下面顺序展开：

1. 用户需求如何改变产品定义；
2. 为什么采用模块化 pipeline；
3. 一个真实失败：模型缓存权限或 relevance score；
4. 一个算法取舍：情绪过滤与 recall fallback；
5. 一个产品指标取舍：显性反馈与隐性信号；
6. 限制和下一步迁移条件。

---

# 面试前证据检查清单

## 89% 情绪分类准确率

- [ ] 数据集名称和版本
- [ ] 标签定义
- [ ] Train/validation/test 样本量
- [ ] 随机种子
- [ ] Macro F1
- [ ] Confusion matrix
- [ ] checkpoint 或训练日志

## 1,200+ 领域语料

- [ ] ingestion manifest
- [ ] 唯一 document 数量，不是 chunk 数量
- [ ] 来源和许可证
- [ ] 去重方法
- [ ] synthetic/公开材料标记
- [ ] review status

## 约 30% 回答质量提升

- [ ] Prompt-only/RAG 使用同一模型版本
- [ ] 固定场景集
- [ ] 原始回答 mapping
- [ ] 盲评表
- [ ] 评分 rubric
- [ ] 样本量和 reviewer 数量
- [ ] 相对提升计算结果

## 35% 会话完成率提升

- [ ] 稳定 completion 定义
- [ ] baseline/candidate app version
- [ ] 各版本 session 数量
- [ ] 50% → 67.5% 原始统计
- [ ] +17.5 percentage points
- [ ] 35% relative improvement
- [ ] 不将 completion 解释成心理改善

