# OfficeMem-Eval 人工标注 SOP

## 总体说明

OfficeMem-Eval 评测 4 个 task，全部 QA 由 LLM 自动生成 + LLM 验证。但 LLM 生成存在以下风险，需要人工抽检/标注：

- **假冲突**（Task 2）：旧/新文档措辞不同，但语义其实一致
- **事实错误**（Task 3）：跨文档综合时 LLM 编造或推理错误
- **edit 与 question 无关**（Task 4）：edit 改的内容跟问题无关，导致 new_answer ≡ original_answer

**优先级**：Task 4 (31条) > Task 3 (56条) > Task 2 抽检 (30条)。Task 1 来自飞书真实 QA，不需标注。

---

## 标注流程

### Step 1：拿到数据

数据文件：`data/officemem/final_officemem_taskX_*.jsonl`（一行一个 JSON）

打开方式：用 jq 或 vscode 看 jsonl，或用 Python：
```python
import json
qas = [json.loads(l) for l in open('data/officemem/final_officemem_task3_cross_doc.jsonl')]
```

### Step 2：找到对应文档

每条 QA 有 `cluster_id` 和文档 ID 字段（`doc_old`、`doc_new`、`required_docs`、`source_doc_id` 等）。

文档存储路径：
```
$OFFICEMEM_Q2_BASE/data/human_readable_md/<doc_id>/
  ├── <doc_id>.md      # 正文
  └── metadata.json    # 标题/作者/时间
```
如果未设置 `OFFICEMEM_Q2_BASE`，本项目脚本默认查找相邻目录 `../memoRaxis/q2DataBase`。

### Step 3：按 task 类型判断（见下文）

### Step 4：输出标注结果

每条 QA 增加两个字段：
- `manual_verdict`: `"good"` | `"reject"` | `"fix"`
- `manual_reason`: 简短说明（用于"reject"/"fix"）

写到新文件：`data/officemem/manually_validated_taskX.jsonl`。

---

## Task 2 — 冲突解决（抽检 30 条）

### 判断标准

QA 条件需同时满足：
1. **旧/新文档讨论同一事物**（不是无关话题被错误配对）
2. **新旧说法存在真实矛盾**（不是补充信息或措辞差异）
3. **`answer` 准确反映新文档的说法**

### ✅ 好例子（保留）

```
Q: 关于P2P局域网传输中用户设备可能被用作上传源（即"做种"），是否需要在用户协议中进行明示和授权？
A: 不需要写入用户协议
OLD: 添加用户协议做兜底...看是否添加用户协议（2025-04-16）
NEW: 不需要写入用户协议，用户如有疑问准备对客话术（2025-08-04）
```
**判断**：✅ good — 旧版倾向"添加协议"，新版明确"不需要"，真实立场翻转。

### ❌ 坏例子（reject）

```
Q: 根据新文档（2025-07-25），redis_lark_im_gateway 当前峰值使用率是多少？
A: 77.7%
OLD: 旧文档未提及该 Redis 实例的任何信息（即缺失）
NEW: 总容量6TiB，峰值使用量4.62TiB，使用率77.7%
```
**判断**：❌ reject — 旧文档**完全没提**这个事，不构成"冲突"，只是新文档补了信息。这种"信息缺失 vs 信息存在"不算 conflict。

### 🔧 fix 例子

```
Q: 根据新文档，X 的优先级是？
A: P0
OLD: P0  ← 旧文档已经写了 P0
NEW: P0  ← 新文档也是 P0
```
**判断**：🔧 fix — 旧/新说法一致，answer 没问题但题目本身不该出现。`manual_reason: "无冲突"`。

### 标注字段

```json
{
  "manual_verdict": "good" | "reject" | "fix",
  "manual_reason": "...",
  "is_real_conflict": true | false,
  "answer_matches_new": true | false
}
```

---

## Task 3 — 跨文档决策（全部 56 条）

### 判断标准

1. **答案的事实在 `required_docs` 中能找到**（不能编造）
2. **推理逻辑正确**（不能 X 推 Y 但 doc 里没说）
3. **关键 claims 涵盖完整**（答案不能漏要点）

### 标注操作

打开 `required_docs` 列出的所有 doc，逐句对照答案的每个 claim：
- 找到出处的 claim → 打 ✓
- 找不到/曲解的 claim → 打 ✗

### ✅ 好例子

```
Q: 文档1的"通知策略粗放"问题，需与文档3、4、6 的哪些设计协同？
A: ① 文档3的"风险控制模块"中的灾备表+异步校验机制可复用于UAlarm通知降噪
   ② 文档4的"异常补偿"模块的时间窗口补偿重试可迁移至UAlarm通知链路
   文档6不构成关键协同点
```
**操作**：打开 doc3/4/6，确认：
- doc3 里确实有"风险控制模块" + "灾备" + "异步校验" → ✓
- doc4 里确实有"异常补偿" + "时间窗口补偿重试" → ✓
- doc6 是否真的无关？查一下 → 若无相关内容 ✓

**判断**：✅ good

### ❌ 坏例子

```
Q: 综合 doc1/2/3，X 项目的预算是多少？
A: 预算 500 万元
```
**操作**：搜索 doc1/2/3 中"500"、"万"、"预算"等关键词，全部找不到。
**判断**：❌ reject — LLM 编造数字。`manual_reason: "doc 中未提及任何预算金额"`。

### 🔧 fix 例子

```
Q: ...
A: 答案前半段正确，但末尾说"文档5也支持该结论" → 但 doc5 不在 required_docs 里
```
**操作**：删除编造的部分，只保留可验证的 claims。
**判断**：🔧 fix，提供修正后的 answer。

### 标注字段

```json
{
  "manual_verdict": "good" | "reject" | "fix",
  "manual_reason": "...",
  "claims_verified": [
    {"claim": "doc3 有灾备表+异步校验", "verified": true, "doc": "HSJZdCOf"},
    {"claim": "...", "verified": false, "doc": "..."}
  ],
  "fixed_answer": "..."  // 仅 fix 时填
}
```

---

## Task 4 — 动态演化（全部 31 条）

### 判断标准（最关键）

Task 4 是两步评测：先看原始 doc → ingest edited doc → 再看是否更新答案。

QA 必须同时满足：
1. **edit 与 question 真的相关**（edit 改的内容能影响 question 的答案）
2. **`original_answer` 在 `original_paragraph` 中能找到**
3. **`new_answer` 在 `edited_paragraph` 中能找到**
4. **如果 edit 与 question 无关，必须明确标记** `unrelated`

### ❌ 最常见错误：edit 与 question 无关

**真实坏例子**：
```
Q: 什么样的客户是当下极大概率购买Aily平台的甜点客户？
ORIG_A: 有明确AI年度规划目标，且愿意为之付出预算的客户
NEW_A: 有明确AI年度规划目标... (注：该答案未因时间修改而改变...)
EDIT_DESC: 将一阶段时间范围从'4-6月'改为'5-7月'
ORIG_PARA: 一阶段4-6月。必备。CSM全员具备AI First Pitch能力...
EDITED_PARA: 一阶段5-7月。必备。CSM全员具备AI First Pitch能力...
```

**判断**：❌ reject — edit 改的是"一阶段时间"，question 问的是"甜点客户画像"，**毫无关系**。这种 QA 即使系统能更新文档也无法测评"动态演化能力"。`manual_reason: "edit 与 question 无关，answer 不会变"`。

### ✅ 好例子

```
Q: 无头浏览器的定义是什么？
ORIG_A: 一种在无 GUI 环境下运行的浏览器（被截断的描述）
NEW_A: 一种在无 GUI 环境下运行的浏览器，能解析 HTML/CSS、执行 JS、处理网络请求
EDIT_DESC: 补全被截断的句子
ORIG_PARA: 无头浏览器：是一种在无 GUI 环境下运行的浏览器。它能够像普通浏览器一样解析 HTML、CSS，执行 Java
EDITED_PARA: 无头浏览器：是一种在无 GUI 环境下运行的浏览器。它能够像普通浏览器一样解析 HTML、CSS，执行 JavaScript 代码，处理网络请求，渲染页面...
```

**判断**：✅ good — edit 补全了定义，question 问"定义是什么"，answer 应该跟着扩展。这是真实演化测试。

### 🔧 fix 例子

```
Q: X 任务的 owner 是？
ORIG_A: 张三  ← 但 original_paragraph 里其实写的是李四
NEW_A: 王五   ← edited_paragraph 里是王五
```
**操作**：把 `original_answer` 改成"李四"。
**判断**：🔧 fix。

### 操作流程

1. 打开 `edited_doc_path` 文件，确认 `edited_paragraph` 在文档里
2. 找原始 doc 路径（同目录的备份或 q2DataBase 里），对照 `original_paragraph`
3. 判断 edit 是否与 question 相关
4. 验证 ORIG_A / NEW_A 在两个 paragraph 中能找到对应

### 标注字段

```json
{
  "manual_verdict": "good" | "reject" | "fix",
  "manual_reason": "...",
  "edit_related_to_question": true | false,
  "original_answer_in_original_paragraph": true | false,
  "new_answer_in_edited_paragraph": true | false,
  "fixed_original_answer": "...",  // 仅 fix
  "fixed_new_answer": "..."        // 仅 fix
}
```

---

## 标注完成后

把 `manually_validated_*.jsonl` 提交回，bench script 会自动用过滤后的版本评测。

**预估工作量**：
- Task 2 抽检 30 条 × ~3min = 1.5h
- Task 3 全部 56 条 × ~5min = 4.5h（含读 doc）
- Task 4 全部 31 条 × ~3min = 1.5h
- **合计 ~7-8 小时**

如果发现某 task reject 比例 >30%，说明该 task 的自动生成 pipeline 有问题，需重新生成而不是简单删除。
