# AgeMem 实验日志

> 来者不拒的流水账。记录跑 benchmark 过程中遇到的问题、分析过程、解决方案和结论。以时间为轴，最后再统一整理。

---

## 2026-04-07｜HippoRAG 三 benchmark 接入 pre-flight 验证

### 背景

在 mem0 + SimpleMem 双系统对比基础上，扩展到 7 个系统全量对比。
首选 HippoRAG（不依赖本地 Neo4j/Letta/Mirix 服务），接入三个外部 benchmark。

---

### 依赖安装问题

HippoRAG `__init__.py` 在 import 时无条件 load 所有 backend，包括 torch-dependent 的 TransformersLLM、ContrieverModel 等。当前环境无 torch，导致 import 失败。

**解决**：修改 HippoRAG 内部四个文件，将非核心 backend 改为 lazy/try-except import：
- `llm/__init__.py`：TransformersLLM / BedrockLLM → lazy
- `embedding_model/__init__.py`：所有非 OpenAI 模型 → lazy
- `embedding_model/base.py`：`import torch` → try-except
- `embedding_model/OpenAI.py`：`import torch` → try-except

同时将 `utils/embed_utils.py`（原用 torch 做 KNN）重写为 numpy 实现。

`HippoRAG.py` 加了 `from __future__ import annotations`（Python 3.9 不支持 `X|Y` 联合类型语法）。

---

### Pre-flight Checklist 逐项验证结果

| Item | 状态 | 关键数据 |
|------|------|---------|
| 1. 默认参数 | ✅ | `openie_mode=online`（ON）, `embedding_batch_size=8`（DashScope limit 10）|
| 2. reset 隔离 | ✅ | `shutil.rmtree(save_dir)` + 新实例，仅 `buffer.clear()` 不够 |
| 3. audit 字段 | ✅ | patch `h.llm_model.openai_client.chat.completions.create`，6 calls/3 chunks |
| 4. per-category smoke | ✅ | 见下表 |
| 5. bottom-up 估算 | ✅ | 见下表 |
| 6. chunk_size | ✅ | 1000 char，与 MAB hipporag_cs1000 对齐 |

#### Smoke test 结果（各 1 case）

| Category | HippoRAG | mem0（历史数据）| 备注 |
|----------|----------|---------------|------|
| state_machine_location | 1/1 ✅ | 42.9% | - |
| **tree_based** | **1/1 (100%)** ✅ | **0%** ❌ | 关键风险点，HippoRAG triple extraction 完美处理 |
| recommendations | 1/2 | 4.6% | - |
| AMemGym | 1/3 | 36.5% | 5选1题，baseline=20% |
| memory-probe cat=1~4 | **4/4** ✅ | cat=2: 2.4% | cat=2 时间题：HippoRAG 保留原文日期，mem0 丢失 |

**关键发现**：memory-probe cat=2（时间题，如"When did Caroline go to the LGBTQ support group?"）：
- mem0：丢失时态信息 → "I don't know."
- HippoRAG：保留原文完整 chunk → 正确答出"7 May 2023"

#### Bottom-up 全量耗时估算

| Benchmark | Ingest | Infer | 合计 |
|-----------|--------|-------|------|
| AMemGym (20 users) | ~13 min | ~10 min | ~23 min |
| memory-probe (10 conv, 1461 QA) | ~14 min | ~97 min | ~111 min |
| StructMemEval (172 cases) | ~37 min | ~94 min | ~131 min |
| **总计** | | | **~4.4h** (串行，内部并行后实际 ~2h) |

注：HippoRAG 内部 NER/triple extraction 使用 ThreadPoolExecutor 并行，实际 ingest 比估算快。

---

### 实现文件

- `hipporag_bench_src.py` — HippoRAGMemory wrapper（patch token tracking / reset / audit）
- `bench_amemgym_hipporag.py` / `bench_memory_probe_hipporag.py` / `bench_structmemeval_hipporag.py`
- `smoke_test_hipporag.py` — pre-flight 验证脚本

---

*最后更新：2026-04-07*

---

## 2026-04-02 ~ 2026-04-05｜mem0 三 benchmark 评测

### 背景

将 mem0（`infer=True`，LLM 原子事实提取）接入三个 benchmark：
- **memory-probe**（LoCoMo-10，10 段对话，1461 QA）
- **AMemGym**（20 用户 × 11 periods × ~46 sessions）
- **StructMemEval**（172 cases：state_machine×42 + tree_based×100 + recommendations×30，595 QA）

对比基线：SimpleMem（朴素 RAG，chunk 存原文 + 向量检索）

实现文件：
- `mem0_bench_src.py` — Mem0RAGMemory wrapper（Qdrant in-memory, `infer=True`）
- `bench_amemgym_mem0.py` / `bench_memory_probe_mem0.py` / `bench_structmemeval_mem0.py`

---

### 运行配置

```
MAX_WORKERS = 1   # 串行，避免 DashScope API 并发限速
LLM: DashScope qwen 系列
Embedding: DashScope text-embedding-v3 (dim=1024)
```

串行原因：3 workers 时 API throttle 导致 ~9s/chunk → ~39s/chunk，退化严重。

---

### 实际耗时（过夜串行）

| Benchmark | 实际耗时 | 启动时间 | 完成时间 |
|-----------|---------|---------|---------|
| AMemGym | ~3.5h | 2026-04-02 21:58 | 2026-04-03 01:27 |
| memory-probe | ~5.5h | 01:27 | 06:56 |
| StructMemEval state_machine + tree_based | ~1h50m | 06:56 | 08:44 |
| StructMemEval recommendations | ~8h | 08:44 | 16:52 |
| **总计** | **~19h** | | |

> ⚠️ 事前估算严重偏低（说的是"几小时"），实际跑了 19 小时。根本原因是没有对每个 category 单独做 per-case latency 的 bottom-up 估算，直接拍脑袋。recommendations category 每 case 约 15 min（包含 ingest LLM + answer LLM + judge LLM × 多个 QA），远超预估。

---

### 最终结果

#### 总览对比

| Benchmark | SimpleMem | mem0 | Δ |
|-----------|-----------|------|---|
| AMemGym | 25.0% (50/200) | **36.5%** (73/200) | **+11.5% ✅** |
| memory-probe | **32.2%** (496/1542) | 9.0% (131/1461) | -23.2% ❌ |
| StructMemEval | **28.9%** (172/595) | 7.4% (44/595) | -21.5% ❌ |

#### memory-probe 按 category

| cat | 含义 | SimpleMem | mem0 |
|-----|------|-----------|------|
| 1 | 单跳事实回忆 | 15.2% | 7.7% |
| 2 | 时间类问题 | 18.4% | **2.4%** ⚠️ |
| 3 | 推理/关联 | 18.8% | 8.3% |
| 4 | 多跳事实 | 44.5% | **11.8%** |

#### StructMemEval 按 category

| category | SimpleMem | mem0 |
|----------|-----------|------|
| state_machine_location | 42.9% | **64.3%** ✅ |
| tree_based | **65.7%** | **0.0%** ⚠️ |
| recommendations | **9.4%** | 4.6% |

---

### 异常点分析

#### 异常1：tree_based 0/181 (0.0%)

**现象**：全部 100 个 cases 的 `ingest_chunks=1, atoms=0`，回答全部输出 "No."

**排查过程**：

1. 查 tree_based 数据结构：session 里 100 条消息全是 `role=user`，无 assistant 轮
2. 查 `bench_structmemeval_mem0.py` 的 `ingest_case()`：
   ```python
   if msg["role"] == "assistant" and len(buf) >= 2:
       mem.add_memory(...)  # ← 只在 assistant 轮时 flush
   ```
   全 user-role → 永不 flush → 100 条堆成 1 个 3000-token 巨型 chunk
3. mem0 收到该 chunk 后，`get_all()` 返回 `atoms=0`
4. 查 `mem0/configs/prompts.py` 的 `USER_MEMORY_EXTRACTION_PROMPT`：专为个人信息设计（偏好/健康/计划），不认识组织关系图数据 "X works with Y"，LLM 返回 `facts: []`

**关键对比**：SimpleMem 用同样的 ingest 逻辑（也是全量堆 1 chunk），但直接存原文做相似检索 → 65.7%。mem0 的 LLM 提取步骤是瓶颈。

**修复尝试**：

将 `ingest_case()` 改为固定 `CHUNK_SIZE=5` 分块（100 msgs → 20 chunks × 5 msgs），重跑中等规模验证（18 cases，34 queries）：

```
结果：0/34 (0.0%) —— 与修复前完全相同
atoms 分布：多数 case atoms=0，部分 case atoms=5~20（随机性极高）
```

**结论**：

- ingest 分块是 bench 代码问题（已修复 `CHUNK_SIZE=5`），但不影响最终准确率
- 根本原因是 **mem0 的 extraction prompt 与图关系数据的设计不兼容**
- mem0 对 tree_based 类数据的准确率：0%，这是真实能力边界，不是工程 bug
- **tree_based 0/181 是 mem0 能力的有效实验结论，不需要修正**

---

#### 异常2：mem_size 全部 = 100（统计截断 bug）

**现象**：memory-probe 所有对话的 `ingest_mem_size` 恰好都是 100

**根因**：

`mem0_bench_src.py` 的 `mem_size` 属性：
```python
results = self.memory.get_all(user_id=self.user_id)  # 未传 limit
```

`mem0/memory/main.py`：
```python
def get_all(self, ..., limit: int = 100):  # 硬编码默认值
```

实际存储的 atoms 可能 >100，但 `get_all()` 只返回前 100 条，导致统计数据失真。

**修复**：`mem0_bench_src.py` 改为 `limit=10000`（已修复）

**影响**：只影响 audit 统计字段，**不影响任何准确率结论**。

---

#### 异常3：memory-probe cat=2 时间类问题 2.4%（远低于 SimpleMem 18.4%）

**现象**：

```
Q: When did Caroline go to the LGBTQ support group?
gold: 7 may 2023
pred: I don't know.
```

**排查**：

- bench 代码确实传入了日期：`text = f"[{date_str}]\n" + ...`，metadata 也有 `{"date": date_str}`
- 问题出在 mem0 内部：`_add_to_vector_store()` 做 fact extraction 时 **metadata 完全被忽略**，只处理文本
- LLM 提取事实时，将 "Caroline attended LGBTQ support group on May 7, 2023" 简化为 "Caroline attended LGBTQ support group"——**日期被丢弃**
- SimpleMem 直接存含 `[2023-05-07]` 前缀的原文 chunk，检索命中后模型能读到日期

**结论**：

mem0 的 atomic fact extraction 会系统性地丢失时态信息（具体日期、相对时间表述）。这是 mem0 架构的设计约束，不是 bench 代码问题。

---

### 综合结论：mem0 的能力图谱

| 场景 | mem0 表现 | 原因 |
|------|----------|------|
| 用户状态追踪（AMemGym）| **优于** SimpleMem (+11.5%) | E3 evolution（原子事实更新）正是设计目标 |
| 状态机/决策追踪（state_machine）| **优于** SimpleMem (+21.4%) | 结构化状态变化 → 原子事实提取质量高 |
| 多跳事实/对话回忆（memory-probe）| **差于** SimpleMem (-23.2%) | 提取损失信息，特别是时态 |
| 图关系数据（tree_based）| **完全失效** (0%) | extraction prompt 不认识组织关系图 |
| 复杂推荐/偏好（recommendations）| **差于** SimpleMem (-4.8%) | 多轮偏好推断，提取后语义丢失 |

**核心 insight**：mem0 的 `infer=True` 是一把双刃剑。对"用户当前状态"类任务，原子事实提取+去重+合并能大幅提升信噪比；对"verbatim recall"、"temporal precision"、"graph traversal"类任务，信息损失是致命的。

---

### 工程教训

#### 1. Smoke test 必须覆盖每个 category

本次未对 StructMemEval 每个 category 做逐个 smoke test，导致 tree_based 跑了 100 cases 才发现 atoms=0。标准检查项：
- `ingest_chunks` 是否合理（不应该是 1 对应大量消息）
- `atoms` 是否 > 0 且不是固定值（截断 bug）
- 至少 1 个 QA 的 pred 人眼确认有意义（不是 "I don't know" 或 "No"）

#### 2. 不要假设外部系统 API 的 default 参数合理

`get_all(limit=100)` 这种截断 default 在 benchmark 统计场景下是 bug，使用任何外部 API 前都要检查 default 值是否符合预期。

#### 3. 时间估算要 bottom-up

每个 case 的 LLM 调用数要数清楚：
- ingest：N_chunks × 1 LLM（mem0 内部提取）
- infer：N_queries × 1 LLM（answer）+ N_queries × 1 LLM（judge）

recommendations 每 case 平均 ~12 个 QA × 2 = 24 次 LLM 调用 + ingest，实测约 15 min/case。

---

### 待跟进

- [ ] mem0 在 tree_based 上的根本失效机制，值得写成 case study（extraction prompt 设计的局限性）
- [ ] memory-probe 时间信息丢失：是否可以通过在 ingest 时显式重复日期（每条 turn 都加 `[date]` 前缀）来缓解？
- [ ] SimpleMem vs mem0 的 F×E×Q 因子分解：mem0 主要贡献是 E3（evolution），F2（LLM 提取）在多数 benchmark 上反而是负贡献
- [ ] 下一个系统：A-MEM 或 RAPTOR，接入前先读原文确认核心特性，做完整 smoke test checklist

---

*最后更新：2026-04-05*
