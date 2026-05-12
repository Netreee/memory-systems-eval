#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OfficeMem-Eval QA 交叉验证

对 4 个 Task 的所有 QA 做二次校验：
1. 读实际文档验证答案有据可查
2. 独立回答验证 QA 一致性
3. Task 2 验证冲突真实性
4. Task 4 验证 ripple 逻辑
5. 去重

输出: 每条 QA 标注 auto-accept / borderline / auto-reject
"""

import json
import os
import re
import sys
import time
import numpy as np
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, OpenAIClient

DEFAULT_Q2_BASE = Path(__file__).resolve().parent.parent / "memoRaxis" / "q2DataBase"
Q2_BASE = Path(os.environ.get("OFFICEMEM_Q2_BASE", DEFAULT_Q2_BASE))
Q2_DOCS = Q2_BASE / "data" / "human_readable_md"
Q2_CLUSTERS = Q2_BASE / "cluster" / "doc_topic_mapping.json"
OUT_DIR = Path(__file__).parent / "data" / "officemem"

config = get_config()


def make_llm():
    return OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])


def load_doc_content(doc_id):
    d = Q2_DOCS / doc_id
    md_files = list(d.glob("*.md"))
    if not md_files:
        return ""
    return md_files[0].read_text(errors="ignore")[:3000]


def load_cluster_docs():
    mapping = json.load(open(Q2_CLUSTERS))
    cluster_to_docs = defaultdict(list)
    for doc_id, cid in mapping.items():
        cluster_to_docs[cid].append(doc_id)
    return mapping, cluster_to_docs


# ── 验证函数 ─────────────────────────────────────────

def validate_answer_grounded(llm, question, answer, cluster_id, cluster_to_docs):
    """验证答案是否在实际文档中有依据"""
    doc_ids = cluster_to_docs.get(cluster_id, [])[:5]
    docs_text = ""
    for did in doc_ids:
        content = load_doc_content(did)
        if content:
            docs_text += f"\n--- Doc {did[:8]} ---\n{content[:600]}\n"

    if not docs_text.strip():
        return "borderline", "no docs found for cluster"

    prompt = f"""请判断以下答案是否能在给定文档中找到依据。

问题: {question}
答案: {answer}

相关文档片段:
{docs_text[:2000]}

判断标准：
- 文档中能找到支持答案的信息 → grounded
- 文档中找不到相关信息（可能在其他文档中）→ uncertain
- 答案明显与文档矛盾 → wrong

回复 ONLY: grounded / uncertain / wrong"""

    try:
        resp = llm.generate(prompt, temperature=0.0, max_tokens=20)
        resp_lower = resp.lower().strip()
        if "grounded" in resp_lower:
            return "accept", "grounded in docs"
        elif "wrong" in resp_lower:
            return "reject", "contradicts docs"
        else:
            return "borderline", "uncertain grounding"
    except Exception as e:
        return "borderline", f"error: {str(e)[:50]}"


def validate_qa_consistency(llm, question, answer):
    """独立回答问题，检查 QA 一致性"""
    prompt = f"""请直接回答以下问题（简短回答即可）：

{question}

注意：如果你不确定，回复"无法确定"。"""

    try:
        resp = llm.generate(prompt, temperature=0.0, max_tokens=200)
    except Exception:
        return "borderline", "llm error"

    # 判断独立回答是否与 gold 一致
    check_prompt = f"""以下两个答案是否表达相同的含义？

答案A（参考）: {answer}
答案B（独立生成）: {resp}

回复 ONLY: yes / no / uncertain"""

    try:
        check = llm.generate(check_prompt, temperature=0.0, max_tokens=10)
        if "yes" in check.lower():
            return "accept", "consistent"
        elif "no" in check.lower():
            return "borderline", f"inconsistent: {resp[:60]}"
        else:
            return "borderline", "uncertain consistency"
    except Exception:
        return "borderline", "check error"


def validate_conflict(llm, entry):
    """Task 2: 验证冲突是否真实"""
    doc_old_content = load_doc_content(entry.get("doc_old", ""))
    doc_new_content = load_doc_content(entry.get("doc_new", ""))

    if not doc_old_content or not doc_new_content:
        return "borderline", "cannot load docs"

    prompt = f"""验证以下冲突是否真实存在：

声称的冲突: {entry.get('conflict_desc', '')}
旧文档说法: {entry.get('old_claim', '')}
新文档说法: {entry.get('new_claim', '')}

旧文档内容片段:
{doc_old_content[:800]}

新文档内容片段:
{doc_new_content[:800]}

判断：
- 冲突确实存在（两篇文档对同一事实的描述不同）→ real
- 冲突不存在（两篇文档说的不是同一件事，或并不矛盾）→ fake
- 无法确定 → uncertain

回复 ONLY: real / fake / uncertain"""

    try:
        resp = llm.generate(prompt, temperature=0.0, max_tokens=20)
        if "real" in resp.lower():
            return "accept", "conflict verified"
        elif "fake" in resp.lower():
            return "reject", "conflict not real"
        else:
            return "borderline", "uncertain conflict"
    except Exception:
        return "borderline", "error"


def validate_ripple(llm, entry):
    """Task 4: 验证 ripple 逻辑一致性"""
    prompt = f"""验证以下 counterfactual 推理是否逻辑一致：

原始事实: {entry.get('original_fact', '')}
修改为: {entry.get('counterfactual_edit', '')}

问题: {entry.get('question', '')}
基于修改后的答案: {entry.get('answer', '')}
基于原始的答案: {entry.get('original_answer', '')}

判断：
- 如果原始事实变了，这个问题的答案确实应该变成给定的新答案 → valid
- 新答案与修改不相关，或逻辑推导有误 → invalid
- 无法确定 → uncertain

回复 ONLY: valid / invalid / uncertain"""

    try:
        resp = llm.generate(prompt, temperature=0.0, max_tokens=20)
        if "valid" in resp.lower() and "invalid" not in resp.lower():
            return "accept", "ripple logic valid"
        elif "invalid" in resp.lower():
            return "reject", "ripple logic invalid"
        else:
            return "borderline", "uncertain ripple"
    except Exception:
        return "borderline", "error"


def dedup_qas(qas, threshold=0.85):
    """基于问题文本去重"""
    seen = []
    deduped = []
    for qa in qas:
        q = qa["question"]
        is_dup = False
        for s in seen:
            # 字符级 Jaccard
            set_q = set(q)
            set_s = set(s)
            if not set_q or not set_s:
                continue
            jaccard = len(set_q & set_s) / len(set_q | set_s)
            if jaccard > threshold:
                is_dup = True
                break
        if not is_dup:
            seen.append(q)
            deduped.append(qa)
    return deduped


# ── 主流程 ─────────────────────────────────────────

def validate_task(task_name, qa_file, validate_fn):
    """通用验证流程"""
    print(f"\n{'='*60}\n验证 {task_name}\n{'='*60}")

    qas = [json.loads(l) for l in open(qa_file)]
    print(f"  原始: {len(qas)} QA")

    # 去重
    qas = dedup_qas(qas)
    print(f"  去重后: {len(qas)} QA")

    # Resume
    result_file = OUT_DIR / f"validated_{Path(qa_file).stem}.jsonl"
    done_qs = set()
    if result_file.exists():
        for line in open(result_file):
            r = json.loads(line)
            done_qs.add(r["question"][:80])

    llm = make_llm()
    _, cluster_to_docs = load_cluster_docs()
    out_f = open(result_file, "a")

    counts = {"accept": 0, "borderline": 0, "reject": 0}
    # Count existing
    if result_file.exists():
        for line in open(result_file):
            r = json.loads(line)
            counts[r.get("verdict", "borderline")] += 1

    for qi, qa in enumerate(qas):
        if qa["question"][:80] in done_qs:
            continue

        verdict, reason = validate_fn(llm, qa, cluster_to_docs)
        qa["verdict"] = verdict
        qa["validation_reason"] = reason
        out_f.write(json.dumps(qa, ensure_ascii=False) + "\n")
        out_f.flush()
        counts[verdict] += 1

        if (qi + 1) % 20 == 0:
            print(f"  [{qi+1}/{len(qas)}] accept={counts['accept']} borderline={counts['borderline']} reject={counts['reject']}")

    out_f.close()
    print(f"\n  {task_name} 完成: accept={counts['accept']} borderline={counts['borderline']} reject={counts['reject']}")
    return counts


def validate_task1(llm, qa, cluster_to_docs):
    """Task 1: grounding + consistency"""
    v1, r1 = validate_answer_grounded(llm, qa["question"], qa["answer"], qa.get("cluster_id", ""), cluster_to_docs)
    if v1 == "reject":
        return "reject", r1

    v2, r2 = validate_qa_consistency(llm, qa["question"], qa["answer"])
    if v1 == "accept" and v2 == "accept":
        return "accept", f"{r1}; {r2}"
    elif v1 == "reject" or v2 == "reject":
        return "reject", f"{r1}; {r2}"
    else:
        return "borderline", f"{r1}; {r2}"


def validate_task2(llm, qa, cluster_to_docs):
    """Task 2: conflict verification + QA consistency"""
    v1, r1 = validate_conflict(llm, qa)
    if v1 == "reject":
        return "reject", r1
    v2, r2 = validate_qa_consistency(llm, qa["question"], qa["answer"])
    if v1 == "accept" and v2 == "accept":
        return "accept", f"{r1}; {r2}"
    elif "reject" in (v1, v2):
        return "reject", f"{r1}; {r2}"
    else:
        return "borderline", f"{r1}; {r2}"


def validate_task3(llm, qa, cluster_to_docs):
    """Task 3: grounding + consistency"""
    return validate_task1(llm, qa, cluster_to_docs)


def validate_task4(llm, qa, cluster_to_docs):
    """Task 4: ripple logic + consistency"""
    v1, r1 = validate_ripple(llm, qa)
    if v1 == "reject":
        return "reject", r1
    v2, r2 = validate_qa_consistency(llm, qa["question"], qa["answer"])
    if v1 == "accept" and v2 == "accept":
        return "accept", f"{r1}; {r2}"
    elif "reject" in (v1, v2):
        return "reject", f"{r1}; {r2}"
    else:
        return "borderline", f"{r1}; {r2}"


def main():
    tasks = [
        ("Task 1 事实检索", OUT_DIR / "officemem_task1_facts.jsonl", validate_task1),
        ("Task 2 冲突解决", OUT_DIR / "officemem_task2_conflict_sampled.jsonl", validate_task2),
        ("Task 3 跨文档决策", OUT_DIR / "officemem_task3_cross_doc.jsonl", validate_task3),
        ("Task 4 动态演化", OUT_DIR / "officemem_task4_dynamic.jsonl", validate_task4),
    ]

    all_counts = {}
    for name, path, fn in tasks:
        counts = validate_task(name, path, fn)
        all_counts[name] = counts

    print(f"\n{'='*60}\n最终汇总\n{'='*60}")
    total_accept, total_border, total_reject = 0, 0, 0
    for name, counts in all_counts.items():
        print(f"  {name}: accept={counts['accept']} borderline={counts['borderline']} reject={counts['reject']}")
        total_accept += counts["accept"]
        total_border += counts["borderline"]
        total_reject += counts["reject"]
    print(f"\n  合计: accept={total_accept} borderline={total_border} reject={total_reject}")
    print(f"  标注员只需审: {total_border} 条 borderline")

    # 输出最终 accepted QA（auto-accept + borderline 待人工）
    for name, path, _ in tasks:
        stem = Path(path).stem
        validated = [json.loads(l) for l in open(OUT_DIR / f"validated_{stem}.jsonl")]
        accepted = [q for q in validated if q["verdict"] == "accept"]
        final_path = OUT_DIR / f"final_{stem}.jsonl"
        with open(final_path, "w") as f:
            for q in accepted:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"  {name}: {len(accepted)} auto-accepted → {final_path.name}")


if __name__ == "__main__":
    main()
