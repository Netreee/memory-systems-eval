#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OfficeMem Task 4: 动态演化（MQuAKE 风格）

正确做法：
1. 选种子 QA，找到对应的源文档
2. LLM 改写文档中的关键事实（A → A'）
3. 生成改写后的文档副本
4. 生成 QA：问题不变/微调，答案基于 A'
5. 评测协议：ingest 原始 docs → eval（应对）→ ingest 改写 doc → eval（应更新）

用法:
  python gen_officemem_task4_v2.py
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, OpenAIClient

DEFAULT_Q2_BASE = Path(__file__).resolve().parent.parent / "memoRaxis" / "q2DataBase"
Q2_BASE = Path(os.environ.get("OFFICEMEM_Q2_BASE", DEFAULT_Q2_BASE))
Q2_DOCS = Q2_BASE / "data" / "human_readable_md"
Q2_CLUSTERS = Q2_BASE / "cluster" / "doc_topic_mapping.json"
OUT_DIR = Path(__file__).parent / "data" / "officemem"
EDITED_DOCS_DIR = OUT_DIR / "edited_docs"
EDITED_DOCS_DIR.mkdir(parents=True, exist_ok=True)

config = get_config()


def make_llm():
    return OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])


def load_doc(doc_id):
    d = Q2_DOCS / doc_id
    md_files = list(d.glob("*.md"))
    meta_path = d / "metadata.json"
    if not md_files or not meta_path.exists():
        return None
    meta = json.load(open(meta_path))
    content = md_files[0].read_text(errors="ignore")
    return {"id": doc_id, "title": meta.get("title", ""), "content": content, "metadata": meta}


def load_cluster_mapping():
    mapping = json.load(open(Q2_CLUSTERS))
    cluster_to_docs = defaultdict(list)
    for doc_id, cid in mapping.items():
        cluster_to_docs[cid].append(doc_id)
    return mapping, dict(cluster_to_docs)


def find_source_doc(question, answer, cluster_id, cluster_to_docs):
    """找到 QA 对应的源文档（在 cluster 内搜索）"""
    llm = make_llm()
    doc_ids = cluster_to_docs.get(cluster_id, [])

    best_doc = None
    best_score = 0

    for did in doc_ids[:20]:  # 每 cluster 检查前 20 篇
        doc = load_doc(did)
        if not doc:
            continue

        # 快速字符匹配：答案中的关键词是否在文档中
        answer_keywords = set(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', answer))
        doc_text = doc["content"][:3000]
        matches = sum(1 for kw in answer_keywords if kw in doc_text)
        score = matches / max(len(answer_keywords), 1)

        if score > best_score:
            best_score = score
            best_doc = doc

    return best_doc if best_score > 0.2 else None


def generate_counterfactual(llm, doc, question, answer):
    """LLM 改写文档中的关键事实，生成 counterfactual 版本"""
    prompt = f"""你是一个 benchmark 构造器。给定一篇文档和一个基于它的 QA 对，你需要：

1. 找到文档中与答案直接相关的**一个关键事实段落**
2. 对这个事实做一个合理的 counterfactual 修改（改数字/日期/名称/状态，但保持文档整体合理性）
3. 输出修改后的完整段落（只改那一段，其他保持不变）
4. 基于修改后的事实，给出新的答案

文档标题: {doc['title']}
文档内容（前 2000 字）:
{doc['content'][:2000]}

原始问题: {question}
原始答案: {answer}

回复格式（JSON）：
{{
  "original_paragraph": "文档中的原始段落（精确复制）",
  "edited_paragraph": "修改后的段落",
  "edit_description": "一句话描述做了什么修改",
  "new_answer": "基于修改后事实的新答案",
  "original_answer": "原始答案（复制）"
}}

注意：
- original_paragraph 必须能在文档中精确匹配到
- 修改要小而具体（改一个数字/日期/名称），不要大段重写
- new_answer 必须与 edited_paragraph 一致"""

    try:
        resp = llm.generate(prompt, temperature=0.3, max_tokens=1500)
        json_match = re.search(r'\{[\s\S]*\}', resp)
        if json_match:
            return json.loads(json_match.group())
    except Exception as e:
        print(f"  [ERR] generate_counterfactual: {e}")
    return None


def apply_edit_to_doc(doc_content, original_paragraph, edited_paragraph):
    """在文档中替换原始段落为修改后的段落"""
    if original_paragraph in doc_content:
        return doc_content.replace(original_paragraph, edited_paragraph, 1)

    # 模糊匹配（取前 50 字符搜索）
    search_key = original_paragraph[:50]
    if search_key in doc_content:
        # 找到起始位置，替换到原始段落长度
        start = doc_content.index(search_key)
        end = start + len(original_paragraph)
        return doc_content[:start] + edited_paragraph + doc_content[end:]

    return None  # 匹配失败


def save_edited_doc(doc, edited_content, edit_id):
    """保存改写后的文档"""
    doc_dir = EDITED_DOCS_DIR / edit_id
    doc_dir.mkdir(exist_ok=True)

    # 写 md
    md_path = doc_dir / f"{doc['id']}.md"
    md_path.write_text(edited_content)

    # 写 metadata（加 edit 标注）
    meta = dict(doc["metadata"])
    meta["is_counterfactual"] = True
    meta["original_doc_id"] = doc["id"]
    meta["edit_id"] = edit_id
    with open(doc_dir / "metadata.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return str(md_path)


def main():
    print(f"\n{'='*60}")
    print(f"Task 4 v2: MQuAKE 风格动态演化")
    print(f"{'='*60}")

    llm = make_llm()
    _, cluster_to_docs = load_cluster_mapping()

    # 加载 Task 1 种子 QA
    task1_path = OUT_DIR / "final_officemem_task1_facts.jsonl"
    if not task1_path.exists():
        task1_path = OUT_DIR / "officemem_task1_facts.jsonl"
    seed_qas = [json.loads(l) for l in open(task1_path)]
    print(f"  种子 QA: {len(seed_qas)} 条")

    # 按 cluster 分组，每 cluster 选 2 条
    cluster_qas = defaultdict(list)
    for qa in seed_qas:
        cid = qa.get("cluster_id", "")
        if cid:
            cluster_qas[cid].append(qa)

    seeds = []
    for cid in sorted(cluster_qas.keys()):
        for qa in cluster_qas[cid][:5]:
            seeds.append(qa)
    seeds = seeds[:80]
    print(f"  选取 {len(seeds)} 条种子")

    # Resume
    out_path = OUT_DIR / "officemem_task4_dynamic_v2.jsonl"
    existing = []
    done_seeds = set()
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path)]
        done_seeds = {e.get("seed_question", "")[:80] for e in existing}

    out_f = open(out_path, "a")
    total = len(existing)
    success = 0
    fail = 0

    for si, seed in enumerate(seeds):
        if seed["question"][:80] in done_seeds:
            continue

        question = seed["question"]
        answer = seed["answer"]
        cluster_id = seed.get("cluster_id", "")

        # Step 1: 找源文档
        doc = find_source_doc(question, answer, cluster_id, cluster_to_docs)
        if not doc:
            print(f"  [{si+1}/{len(seeds)}] SKIP: no source doc found | Q={question[:40]}...")
            fail += 1
            continue

        # Step 2: LLM 生成 counterfactual
        cf = generate_counterfactual(llm, doc, question, answer)
        if not cf or not cf.get("original_paragraph") or not cf.get("edited_paragraph"):
            print(f"  [{si+1}/{len(seeds)}] SKIP: CF generation failed | Q={question[:40]}...")
            fail += 1
            continue

        # Step 3: 在文档中应用编辑
        edited_content = apply_edit_to_doc(doc["content"], cf["original_paragraph"], cf["edited_paragraph"])
        if edited_content is None:
            print(f"  [{si+1}/{len(seeds)}] SKIP: paragraph not found in doc | Q={question[:40]}...")
            fail += 1
            continue

        # Step 4: 保存改写文档
        edit_id = f"cf_{si:03d}_{doc['id'][:8]}"
        saved_path = save_edited_doc(doc, edited_content, edit_id)

        # 过滤：答案没变的无效 counterfactual
        new_answer = cf.get("new_answer", "")
        if not new_answer or new_answer.strip() == answer.strip():
            print(f"  [{si+1}/{len(seeds)}] SKIP: answer unchanged | Q={question[:40]}...")
            fail += 1
            continue

        # Step 5: 构造评测条目
        entry = {
            "question": question,
            "original_answer": answer,
            "new_answer": cf.get("new_answer", ""),
            "edit_description": cf.get("edit_description", ""),
            "original_paragraph": cf.get("original_paragraph", "")[:200],
            "edited_paragraph": cf.get("edited_paragraph", "")[:200],
            "source_doc_id": doc["id"],
            "source_doc_title": doc["title"],
            "edited_doc_path": saved_path,
            "edit_id": edit_id,
            "cluster_id": cluster_id,
            "seed_question": question,
            "source": "phase4_v2_mquake",
        }

        out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        out_f.flush()
        total += 1
        success += 1

        print(f"  [{si+1}/{len(seeds)}] OK: {edit_id} | edit={cf.get('edit_description','')[:50]} | Q={question[:40]}...")

    out_f.close()

    print(f"\n  Task 4 v2 完成: {success} 成功, {fail} 跳过, 总计 {total} 条")
    print(f"  QA 文件: {out_path}")
    print(f"  改写文档: {EDITED_DOCS_DIR}/")

    # 输出评测协议说明
    print(f"""
  ═══════════════════════════════════════════════
  评测协议 (bench_officemem.py 需要适配):
  ═══════════════════════════════════════════════
  Step 1: ingest 全部原始 docs → eval 每道 QA
          → 答案应该是 original_answer
  Step 2: 对每道 QA，额外 ingest 其 edited_doc
          → eval 同一 QA → 答案应该变成 new_answer
  Score = Step 2 中 new_answer 的正确率
  （测试系统是否能 "更新" 记忆而非 "堆叠"）
  ═══════════════════════════════════════════════""")


if __name__ == "__main__":
    main()
