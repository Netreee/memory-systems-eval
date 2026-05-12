#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OfficeMem-Eval 数据生成脚本

Phase 1: Task 1 QA 质量预筛（LLM 自动标注 accept/reject）
Phase 2: 跨文档决策 QA 合成（基于 cluster 结构）
Phase 3: 冲突对挖掘（同 cluster 内时序冲突）
Phase 4: Counterfactual 动态演化（MQuAKE 风格）

用法:
  python gen_officemem_data.py --phase 1
  python gen_officemem_data.py --phase 2
  python gen_officemem_data.py --phase all
"""

import argparse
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
Q2_QA = Q2_BASE / "q2_benchmark_release" / "dataset_clean.jsonl"
Q2_CLUSTERS = Q2_BASE / "cluster" / "doc_topic_mapping.json"
Q2_TOPIC_CLUSTERS = Q2_BASE / "cluster" / "topic_clusters.json"

OUT_DIR = Path(__file__).parent / "data" / "officemem"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_llm():
    config = get_config()
    return OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])


def load_doc(doc_id):
    """加载单个 doc 的 metadata + content"""
    d = Q2_DOCS / doc_id
    meta_path = d / "metadata.json"
    md_files = list(d.glob("*.md"))
    if not md_files or not meta_path.exists():
        return None
    meta = json.load(open(meta_path))
    content = md_files[0].read_text(errors="ignore")
    return {"id": doc_id, "title": meta.get("title", ""), "content": content, "metadata": meta}


def load_cluster_mapping():
    mapping = json.load(open(Q2_CLUSTERS))
    cluster_to_docs = defaultdict(list)
    for doc_id, cluster_id in mapping.items():
        cluster_to_docs[cluster_id].append(doc_id)
    return mapping, dict(cluster_to_docs)


# ═══════════════════════════════════════════════════════════════
# Phase 1: Task 1 QA 质量预筛
# ═══════════════════════════════════════════════════════════════

def phase1_filter_qas():
    """LLM 评估每条 QA 的质量，输出 accept/reject 标签"""
    print(f"\n{'='*60}\nPhase 1: Task 1 QA 质量预筛\n{'='*60}")

    llm = make_llm()
    out_path = OUT_DIR / "officemem_task1_facts.jsonl"
    review_path = OUT_DIR / "task1_review.jsonl"

    # 加载原始 QA
    all_qas = [json.loads(l) for l in open(Q2_QA)]
    print(f"  原始 QA: {len(all_qas)} 条")

    # 过滤"无法回答"
    answerable = [q for q in all_qas if q.get("answer", "").strip() not in ("无法回答", "")]
    print(f"  可回答 QA: {len(answerable)} 条")

    # Resume
    done = set()
    if review_path.exists():
        for line in open(review_path):
            r = json.loads(line)
            done.add(r["question"][:80])

    accepted = []
    reviewed = []
    review_f = open(review_path, "a")

    for qi, qa in enumerate(answerable):
        q = qa["question"]
        a = qa["answer"]

        if q[:80] in done:
            continue

        # LLM 评估质量
        prompt = f"""请评估以下 QA 对的质量，判断是否适合作为记忆系统评测的事实检索题。

问题: {q}
答案: {a}

评估标准（只有满足以下任一条才 reject，否则 accept）：
1. 答案过于模糊笼统，无法用 LLM 自动判断对错（如"需要综合考虑多方面因素"）
2. 答案超过 200 字，过长导致难以自动评判
3. 问题和答案明显不匹配或存在事实性错误

注意：问题引用特定文档/系统/项目是正常的（这是企业文档检索场景），不应因此 reject。

回复格式（严格）：
VERDICT: accept 或 reject
REASON: 一句话理由"""

        try:
            resp = llm.generate(prompt, temperature=0.0, max_tokens=100)
        except Exception as e:
            print(f"  [ERR] QA {qi}: {e}")
            continue

        verdict = "accept" if "accept" in resp.lower().split("verdict")[-1][:20] else "reject"
        reason_match = re.search(r'REASON:\s*(.+)', resp, re.IGNORECASE)
        reason = reason_match.group(1).strip() if reason_match else ""

        entry = {
            "question": q,
            "answer": a,
            "cluster_id": qa.get("cluster_id", ""),
            "verdict": verdict,
            "reason": reason,
            "source": "q2_original",
        }
        review_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        review_f.flush()

        if verdict == "accept":
            accepted.append(entry)

        if (qi + 1) % 20 == 0:
            n_reviewed = qi + 1 + len(done)
            print(f"  [{n_reviewed}/{len(answerable)}] accepted so far: {len(accepted)}")

    review_f.close()

    # 合并 resume 的结果
    if review_path.exists():
        all_reviewed = [json.loads(l) for l in open(review_path)]
        accepted = [r for r in all_reviewed if r["verdict"] == "accept"]

    # 输出
    with open(out_path, "w") as f:
        for qa in accepted:
            f.write(json.dumps({
                "question": qa["question"],
                "answer": qa["answer"],
                "cluster_id": qa["cluster_id"],
                "source": qa["source"],
            }, ensure_ascii=False) + "\n")

    total_reviewed = len([json.loads(l) for l in open(review_path)])
    print(f"\n  Phase 1 完成: {total_reviewed} reviewed, {len(accepted)} accepted, {total_reviewed - len(accepted)} rejected")
    print(f"  输出: {out_path}")
    return accepted


# ═══════════════════════════════════════════════════════════════
# Phase 2: 跨文档决策 QA
# ═══════════════════════════════════════════════════════════════

def phase2_cross_doc_qas():
    """基于 cluster 合成跨文档多跳决策题"""
    print(f"\n{'='*60}\nPhase 2: 跨文档决策 QA 合成\n{'='*60}")

    llm = make_llm()
    out_path = OUT_DIR / "officemem_task3_cross_doc.jsonl"
    _, cluster_to_docs = load_cluster_mapping()

    # Resume
    existing = []
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path)]
    done_clusters = {e.get("cluster_id") for e in existing}

    out_f = open(out_path, "a")
    total_generated = len(existing)

    for cluster_id in sorted(cluster_to_docs.keys()):
        if cluster_id in done_clusters:
            continue

        doc_ids = cluster_to_docs[cluster_id]
        if len(doc_ids) < 3:
            continue

        # 加载 cluster 内 docs（取前 10 个，避免 prompt 过长）
        docs = []
        for did in doc_ids[:10]:
            doc = load_doc(did)
            if doc:
                # 截取摘要
                summary = doc["metadata"].get("ai_summary", "")
                title = doc["title"]
                docs.append({"id": did, "title": title, "summary": summary, "content": doc["content"][:500]})

        if len(docs) < 3:
            continue

        # 构造 prompt
        docs_text = "\n\n".join(
            f"文档 {i+1} [{d['id'][:8]}]: {d['title']}\n摘要: {d['summary']}\n内容片段: {d['content'][:300]}"
            for i, d in enumerate(docs[:6])
        )

        prompt = f"""以下是同一主题 cluster ({cluster_id}) 中的多篇飞书文档：

{docs_text}

请基于这些文档生成 3-5 道"跨文档决策/综合推理"问题。每道题必须需要综合 2-3 篇文档的信息才能回答。

要求：
1. 问题应该是需要跨文档信息才能回答的（不能只看一篇文档就能答）
2. 提供明确的参考答案
3. 标注回答所需的文档 ID 列表

回复格式（JSON 数组）：
[
  {{"question": "...", "answer": "...", "required_docs": ["doc_id1", "doc_id2", ...]}}
]"""

        try:
            resp = llm.generate(prompt, temperature=0.3, max_tokens=2000)
            # 提取 JSON
            json_match = re.search(r'\[[\s\S]*\]', resp)
            if json_match:
                generated = json.loads(json_match.group())
            else:
                print(f"  [WARN] {cluster_id}: no JSON in response")
                continue
        except Exception as e:
            print(f"  [ERR] {cluster_id}: {e}")
            continue

        for qa in generated:
            if not qa.get("question") or not qa.get("answer"):
                continue
            entry = {
                "question": qa["question"],
                "answer": qa["answer"],
                "required_docs": qa.get("required_docs", []),
                "cluster_id": cluster_id,
                "source": "phase2_cross_doc",
            }
            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            total_generated += 1

        print(f"  {cluster_id}: generated {len(generated)} QAs (total: {total_generated})")

    out_f.close()
    print(f"\n  Phase 2 完成: {total_generated} QAs")
    print(f"  输出: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Phase 3: 冲突对挖掘
# ═══════════════════════════════════════════════════════════════

def phase3_conflict_mining():
    """扫描 cluster 内同主题不同时间戳的 doc 对，提取冲突点"""
    print(f"\n{'='*60}\nPhase 3: 冲突对挖掘\n{'='*60}")

    llm = make_llm()
    out_path = OUT_DIR / "officemem_task2_conflict.jsonl"
    _, cluster_to_docs = load_cluster_mapping()

    # Resume
    existing = []
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path)]
    done_pairs = {(e.get("doc_old"), e.get("doc_new")) for e in existing}

    out_f = open(out_path, "a")
    total_conflicts = len(existing)
    total_pairs_checked = 0

    for cluster_id in sorted(cluster_to_docs.keys()):
        doc_ids = cluster_to_docs[cluster_id]

        # 加载所有 doc 的 metadata（标题 + 时间）
        docs_meta = []
        for did in doc_ids:
            meta_path = Q2_DOCS / did / "metadata.json"
            if not meta_path.exists():
                continue
            meta = json.load(open(meta_path))
            docs_meta.append({
                "id": did,
                "title": meta.get("title", ""),
                "last_modified": meta.get("last_modified_time", 0),
                "last_modified_str": meta.get("last_modified_str", ""),
                "summary": meta.get("ai_summary", ""),
            })

        # 按时间排序
        docs_meta.sort(key=lambda x: x["last_modified"])

        # 找标题相似的 doc 对（可能是同一文档的新旧版本）
        for i in range(len(docs_meta)):
            for j in range(i + 1, len(docs_meta)):
                d_old, d_new = docs_meta[i], docs_meta[j]

                # 时间差 > 7 天
                time_diff = (d_new["last_modified"] - d_old["last_modified"]) / 1000 / 86400
                if time_diff < 7:
                    continue

                # 标题相似度（简单字符重叠）
                t1_chars = set(d_old["title"])
                t2_chars = set(d_new["title"])
                if not t1_chars or not t2_chars:
                    continue
                overlap = len(t1_chars & t2_chars) / max(len(t1_chars), len(t2_chars))
                if overlap < 0.3:
                    continue

                pair_key = (d_old["id"], d_new["id"])
                if pair_key in done_pairs:
                    continue

                total_pairs_checked += 1

                # 加载两篇文档内容
                doc_old = load_doc(d_old["id"])
                doc_new = load_doc(d_new["id"])
                if not doc_old or not doc_new:
                    continue

                # LLM 判断是否有冲突
                prompt = f"""以下是两篇飞书文档，来自同一主题，时间不同。请判断它们之间是否存在信息冲突（同一事实在两个版本中描述不同）。

旧文档 [{d_old['last_modified_str']}]: {d_old['title']}
{doc_old['content'][:1500]}

新文档 [{d_new['last_modified_str']}]: {d_new['title']}
{doc_new['content'][:1500]}

如果存在冲突，请：
1. 描述冲突点
2. 生成一道冲突解决问题（应以新文档为权威答案）
3. 提供参考答案

回复格式（JSON）：
{{"has_conflict": true/false, "conflict_desc": "...", "question": "...", "answer": "...", "old_claim": "...", "new_claim": "..."}}

如果没有冲突，回复：{{"has_conflict": false}}"""

                try:
                    resp = llm.generate(prompt, temperature=0.0, max_tokens=500)
                    json_match = re.search(r'\{[\s\S]*\}', resp)
                    if json_match:
                        result = json.loads(json_match.group())
                    else:
                        continue
                except Exception as e:
                    continue

                if not result.get("has_conflict"):
                    continue

                entry = {
                    "question": result.get("question", ""),
                    "answer": result.get("answer", ""),
                    "conflict_desc": result.get("conflict_desc", ""),
                    "old_claim": result.get("old_claim", ""),
                    "new_claim": result.get("new_claim", ""),
                    "doc_old": d_old["id"],
                    "doc_new": d_new["id"],
                    "doc_old_title": d_old["title"],
                    "doc_new_title": d_new["title"],
                    "doc_old_time": d_old["last_modified_str"],
                    "doc_new_time": d_new["last_modified_str"],
                    "cluster_id": cluster_id,
                    "source": "phase3_conflict",
                }

                if entry["question"] and entry["answer"]:
                    out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    out_f.flush()
                    total_conflicts += 1
                    print(f"  [{total_conflicts}] {cluster_id}: {d_old['title'][:30]} vs {d_new['title'][:30]}")

        if total_pairs_checked % 50 == 0 and total_pairs_checked > 0:
            print(f"  ... checked {total_pairs_checked} pairs, found {total_conflicts} conflicts")

    out_f.close()
    print(f"\n  Phase 3 完成: {total_pairs_checked} pairs checked, {total_conflicts} conflicts found")
    print(f"  输出: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Phase 4: Counterfactual 动态演化
# ═══════════════════════════════════════════════════════════════

def phase4_counterfactual():
    """MQuAKE 风格 counterfactual editing + ripple questions"""
    print(f"\n{'='*60}\nPhase 4: Counterfactual 动态演化\n{'='*60}")

    llm = make_llm()
    out_path = OUT_DIR / "officemem_task4_dynamic.jsonl"

    # 先加载 Task 1 accepted QA 作为种子
    task1_path = OUT_DIR / "officemem_task1_facts.jsonl"
    if not task1_path.exists():
        # 用原始 QA
        seed_qas = [json.loads(l) for l in open(Q2_QA) if json.loads(l).get("answer", "").strip() not in ("无法回答", "")]
    else:
        seed_qas = [json.loads(l) for l in open(task1_path)]

    print(f"  种子 QA: {len(seed_qas)} 条")

    # 按 cluster 分组，选高频 cluster 的 QA
    cluster_qas = defaultdict(list)
    for qa in seed_qas:
        cluster_qas[qa.get("cluster_id", "")].append(qa)

    # 每 cluster 选 2 条种子
    seeds = []
    for cid in sorted(cluster_qas.keys()):
        if not cid:
            continue
        for qa in cluster_qas[cid][:2]:
            seeds.append(qa)
    seeds = seeds[:30]  # 最多 30 组
    print(f"  选取 {len(seeds)} 条种子 QA")

    # Resume
    existing = []
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path)]
    done_seeds = {e.get("seed_question", "")[:80] for e in existing}

    out_f = open(out_path, "a")
    total_generated = len(existing)

    for si, seed in enumerate(seeds):
        if seed["question"][:80] in done_seeds:
            continue

        prompt = f"""你是一个 benchmark 构造器。给定一个原始 QA 对，你需要：
1. 假设原始答案中的关键事实发生了变化（counterfactual edit）
2. 基于这个变化生成 3-4 个 ripple effect 问题（因为事实 A 变了，所以依赖 A 的结论 B/C/D 也应该变）

原始问题: {seed['question']}
原始答案: {seed['answer']}

请生成 counterfactual 编辑和 ripple 问题。

回复格式（JSON）：
{{
  "original_fact": "原始事实",
  "counterfactual_edit": "修改后的事实",
  "ripple_questions": [
    {{"question": "...", "original_answer": "基于原始事实的答案", "new_answer": "基于修改后事实的答案"}}
  ]
}}"""

        try:
            resp = llm.generate(prompt, temperature=0.3, max_tokens=1500)
            json_match = re.search(r'\{[\s\S]*\}', resp)
            if json_match:
                result = json.loads(json_match.group())
            else:
                print(f"  [WARN] seed {si}: no JSON")
                continue
        except Exception as e:
            print(f"  [ERR] seed {si}: {e}")
            continue

        ripples = result.get("ripple_questions", [])
        for rq in ripples:
            if not rq.get("question") or not rq.get("new_answer"):
                continue
            entry = {
                "question": rq["question"],
                "answer": rq["new_answer"],
                "original_answer": rq.get("original_answer", ""),
                "counterfactual_edit": result.get("counterfactual_edit", ""),
                "original_fact": result.get("original_fact", ""),
                "seed_question": seed["question"],
                "cluster_id": seed.get("cluster_id", ""),
                "source": "phase4_counterfactual",
            }
            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out_f.flush()
            total_generated += 1

        print(f"  [{si+1}/{len(seeds)}] seed={seed['question'][:40]}... → {len(ripples)} ripples (total: {total_generated})")

    out_f.close()
    print(f"\n  Phase 4 完成: {total_generated} QAs")
    print(f"  输出: {out_path}")


# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all", help="1|2|3|4|all")
    args = parser.parse_args()

    phases = [1, 2, 3, 4] if args.phase == "all" else [int(args.phase)]

    for p in phases:
        if p == 1:
            phase1_filter_qas()
        elif p == 2:
            phase2_cross_doc_qas()
        elif p == 3:
            phase3_conflict_mining()
        elif p == 4:
            phase4_counterfactual()


if __name__ == "__main__":
    main()
