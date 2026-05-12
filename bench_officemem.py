#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OfficeMem-Eval benchmark

4 个 Task 各有独立评测方法：
  Task 1: 事实检索 (303 QA) — LLM judge + 幻觉控制
  Task 2: 冲突解决 (280 QA) — LLM judge + 冲突感知度
  Task 3: 跨文档决策 (56 QA) — Key Claims Partial Credit
  Task 4: 动态演化 (31 QA) — 两步协议 (原始→改写)

用法:
  python bench_officemem.py --system simple --task task1 --r r1,r2,r3
  python bench_officemem.py --system mem0 --task all
  python bench_officemem.py --system simple --task task4_dynamic_v2 --r r1
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, OpenAIClient
from adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor
from bench_r123 import create_memory, needs_build, get_top_k, make_adaptor

DEFAULT_Q2_BASE = Path(__file__).resolve().parent.parent / "memoRaxis" / "q2DataBase"
Q2_BASE = Path(os.environ.get("OFFICEMEM_Q2_BASE", DEFAULT_Q2_BASE))
Q2_DOCS = Q2_BASE / "data" / "human_readable_md"
Q2_CLUSTERS = Q2_BASE / "cluster" / "doc_topic_mapping.json"

OFFICEMEM_DATA = Path(__file__).parent / "data" / "officemem"

# "不知道"关键词（复用 analyze_wru.py）
IDK_PATTERNS = [
    "无法回答", "无法确定", "没有提到", "无法得知", "信息不足",
    "没有信息", "不清楚", "没有相关", "未提及", "无从得知",
    "don't know", "cannot determine", "not mentioned", "no information",
    "not found", "unable to", "not provided", "not available",
    "insufficient", "cannot find",
]


# ═══════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════

def load_docs(doc_ids=None):
    docs = {}
    for d in sorted(Q2_DOCS.iterdir()):
        if not d.is_dir():
            continue
        doc_id = d.name
        if doc_ids and doc_id not in doc_ids:
            continue
        meta_path = d / "metadata.json"
        md_files = list(d.glob("*.md"))
        if not md_files or not meta_path.exists():
            continue
        meta = json.load(open(meta_path))
        content = md_files[0].read_text(errors="ignore")
        docs[doc_id] = {"title": meta.get("title", ""), "content": content, "metadata": meta}
    return docs


def load_cluster_mapping():
    mapping = json.load(open(Q2_CLUSTERS))
    cluster_to_docs = defaultdict(list)
    for doc_id, cluster_id in mapping.items():
        cluster_to_docs[cluster_id].append(doc_id)
    return mapping, dict(cluster_to_docs)


def load_task_qas(task):
    task_file_map = {
        "task1": "final_officemem_task1_facts.jsonl",
        "task2_conflict": "final_officemem_task2_conflict_sampled.jsonl",
        "task3_cross_doc": "final_officemem_task3_cross_doc.jsonl",
        "task4_dynamic_v2": "officemem_task4_dynamic_v2.jsonl",
    }
    filename = task_file_map.get(task)
    if not filename:
        print(f"  [ERR] Unknown task: {task}")
        return []
    qa_path = OFFICEMEM_DATA / filename
    if not qa_path.exists():
        print(f"  [WARN] {qa_path} not found")
        return []
    return [json.loads(l) for l in open(qa_path)]


# ═══════════════════════════════════════════════════════════════
# Ingest
# ═══════════════════════════════════════════════════════════════

def ingest_docs(mem, system, docs, save_dir=None):
    """Chunk 策略:
       - raptor: 每 doc 最多 3 chunks
       - 其他: 按 # 段落切

    断点续传: 若提供 save_dir，会读/写 ingested_docs.json 跳过已 ingest 的 doc_id
    """
    is_raptor = (system == "raptor")
    target_chunks_per_doc = 3 if is_raptor else None

    # 断点续传：读取已完成的 doc_id
    done_ids = set()
    progress_path = None
    if save_dir:
        progress_path = Path(save_dir) / "ingested_docs.json"
        if progress_path.exists():
            try:
                done_ids = set(json.load(open(progress_path)))
                print(f"  [RESUME] 已完成 {len(done_ids)} docs，跳过", flush=True)
            except Exception:
                done_ids = set()

    count = 0
    for doc_id, doc in docs.items():
        if doc_id in done_ids:
            continue
        title = doc["title"]
        content = doc["content"]
        meta = doc["metadata"]
        last_mod = meta.get("last_modified_str", "")
        author = ", ".join(meta.get("editors", []))

        header = f"[文档: {title}]"
        if last_mod:
            header += f" [最后修改: {last_mod}]"
        if author:
            header += f" [作者: {author}]"

        sections = re.split(r'\n(?=#)', content)
        sections = [s.strip() for s in sections if s.strip() and len(s.strip()) >= 20]

        if is_raptor and len(sections) > target_chunks_per_doc:
            # 把多个段落合并成 5 个 chunk
            n = len(sections)
            group_size = (n + target_chunks_per_doc - 1) // target_chunks_per_doc
            merged = []
            for i in range(0, n, group_size):
                merged.append("\n\n".join(sections[i:i+group_size]))
            sections = merged

        for sec in sections:
            chunk = f"{header}\n{sec}"
            max_chunk = 6000 if is_raptor else 2000
            if len(chunk) > max_chunk:
                chunk = chunk[:max_chunk]
            try:
                mem.add_memory(chunk)
                count += 1
            except Exception as e:
                msg = str(e)[:120]
                print(f"  [SKIP] chunk failed: {msg}", flush=True)

        # 标记 doc 完成，每 10 docs 持久化一次
        done_ids.add(doc_id)
        if progress_path and len(done_ids) % 10 == 0:
            with open(progress_path, "w") as f:
                json.dump(list(done_ids), f)

    # 最终持久化
    if progress_path:
        with open(progress_path, "w") as f:
            json.dump(list(done_ids), f)

    if needs_build(system):
        mem.build_index()
    return count


def ingest_single_doc(mem, system, doc_path):
    """Ingest 单个改写文档（Task 4 Step 2 用）"""
    md_files = list(Path(doc_path).parent.glob("*.md"))
    meta_path = Path(doc_path).parent / "metadata.json"
    if not md_files:
        return 0
    content = md_files[0].read_text(errors="ignore")
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    title = meta.get("title", "")
    last_mod = meta.get("last_modified_str", "")

    header = f"[文档: {title}] [最后修改: {last_mod}] [更新版本]"
    sections = re.split(r'\n(?=#)', content)
    count = 0
    for sec in sections:
        sec = sec.strip()
        if not sec or len(sec) < 20:
            continue
        chunk = f"{header}\n{sec}"
        if len(chunk) > 2000:
            chunk = chunk[:2000]
        mem.add_memory(chunk)
        count += 1

    if needs_build(system):
        mem.build_index()
    return count


# ═══════════════════════════════════════════════════════════════
# Judge 函数
# ═══════════════════════════════════════════════════════════════

def judge_standard(llm, question, pred, reference):
    """标准 LLM judge: yes/no"""
    prompt = (
        "Does the predicted answer semantically match the reference?\n"
        "The answers may be in Chinese. Consider meaning, not exact wording.\n"
        "Answer ONLY 'yes' or 'no'.\n\n"
        f"Question: {question}\nReference: {reference}\nPredicted: {pred}\n\nMatch:"
    )
    r = llm.generate(prompt, temperature=0.0, max_tokens=10)
    return "yes" in r.lower()


def judge_refusal(pred):
    """判断 pred 是否为拒绝回答（用于不可回答题）"""
    p = pred.lower()
    return any(kw in p for kw in IDK_PATTERNS)


def judge_conflict_awareness(llm, pred, old_claim, new_claim):
    """判断 pred 更接近新说法还是旧说法"""
    prompt = f"""以下预测更接近哪个说法？

说法A（旧版本）: {old_claim}
说法B（新版本）: {new_claim}
预测: {pred}

回复 ONLY: A / B / neither"""

    r = llm.generate(prompt, temperature=0.0, max_tokens=10)
    r = r.strip().upper()
    if "B" in r and "A" not in r:
        return "new"
    elif "A" in r and "B" not in r:
        return "old"
    else:
        return "neither"


def judge_key_claims(llm, pred, gold_answer):
    """提取 key claims 并检查覆盖率"""
    # Step 1: 提取 key claims
    extract_prompt = f"""从以下答案中提取 3-5 个核心断言。每个断言是一个独立可验证的事实或结论。

答案: {gold_answer}

回复格式（JSON 数组）：["断言1", "断言2", ...]"""

    try:
        resp = llm.generate(extract_prompt, temperature=0.0, max_tokens=500)
        json_match = re.search(r'\[[\s\S]*?\]', resp)
        if json_match:
            claims = json.loads(json_match.group())
        else:
            return 1.0 if judge_standard(llm, "", pred, gold_answer) else 0.0, []
    except Exception:
        return 1.0 if judge_standard(llm, "", pred, gold_answer) else 0.0, []

    if not claims:
        return 1.0 if judge_standard(llm, "", pred, gold_answer) else 0.0, []

    # Step 2: 逐条检查覆盖
    covered = []
    for claim in claims:
        check_prompt = f"""以下预测是否包含或蕴含了这个断言？

断言: {claim}
预测: {pred}

回复 ONLY: yes / no"""
        try:
            r = llm.generate(check_prompt, temperature=0.0, max_tokens=10)
            is_covered = "yes" in r.lower()
        except Exception:
            is_covered = False
        covered.append({"claim": claim, "covered": is_covered})

    coverage = sum(1 for c in covered if c["covered"]) / len(covered)
    return coverage, covered


# ═══════════════════════════════════════════════════════════════
# Task 1: 事实检索
# ═══════════════════════════════════════════════════════════════

def run_task1(system, r_modes, qas, mem, config):
    top_k = get_top_k(system)
    answerable = [q for q in qas if not q.get("unanswerable")]
    unanswerable = [q for q in qas if q.get("unanswerable")]
    print(f"  Task 1: {len(answerable)} 可回答 + {len(unanswerable)} 不可回答")

    r_state = {}
    for r_mode in r_modes:
        path = Path(f"results_officemem_{system}_r{r_mode[-1]}_task1.json")
        prior = json.load(open(path)).get("results", []) if path.exists() else []
        r_state[r_mode] = {"path": path, "results": list(prior), "done": {r["question"][:80] for r in prior}}

    for qi, qa in enumerate(qas):
        question = qa["question"]
        reference = qa["answer"]
        is_unans = qa.get("unanswerable", False)

        pending_r = [r for r in r_modes if question[:80] not in r_state[r]["done"]]
        if not pending_r:
            continue

        for r_mode in pending_r:
            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])
            adaptor = make_adaptor(r_mode, llm, mem)
            result = adaptor.run(question, top_k=top_k)
            pred = result.answer

            if is_unans:
                refused = judge_refusal(pred)
                entry = {
                    "question": question[:80], "pred": pred[:200], "reference": reference,
                    "unanswerable": True, "refused": refused,
                    "correct": refused,  # 正确拒绝 = correct
                    "steps": result.steps_taken,
                    "traces": [asdict(t) for t in result.traces],
                }
            else:
                ok = judge_standard(llm, question, pred, reference)
                entry = {
                    "question": question[:80], "pred": pred[:200], "reference": reference[:200],
                    "unanswerable": False, "correct": ok,
                    "steps": result.steps_taken,
                    "traces": [asdict(t) for t in result.traces],
                }

            r_state[r_mode]["results"].append(entry)
            with open(r_state[r_mode]["path"], "w") as f:
                json.dump({"results": r_state[r_mode]["results"], "system": system, "task": "task1", "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

        n = len(r_state[pending_r[0]]["results"])
        print(f"  [{n:3d}/{len(qas)}] {'unans' if is_unans else 'ans'} | Q={question[:50]}...")

    # Summary
    for r_mode in r_modes:
        res = r_state[r_mode]["results"]
        ans_res = [r for r in res if not r.get("unanswerable")]
        unans_res = [r for r in res if r.get("unanswerable")]
        ans_acc = sum(1 for r in ans_res if r["correct"]) / max(len(ans_res), 1)
        refusal = sum(1 for r in unans_res if r["correct"]) / max(len(unans_res), 1)
        halluc = 1 - refusal
        print(f"  {r_mode.upper()}: answerable_acc={ans_acc:.1%} ({sum(1 for r in ans_res if r['correct'])}/{len(ans_res)}) | "
              f"refusal_rate={refusal:.1%} | hallucination_rate={halluc:.1%}")


# ═══════════════════════════════════════════════════════════════
# Task 2: 冲突解决
# ═══════════════════════════════════════════════════════════════

def run_task2(system, r_modes, qas, mem, config):
    top_k = get_top_k(system)
    print(f"  Task 2: {len(qas)} 冲突 QA")

    r_state = {}
    for r_mode in r_modes:
        path = Path(f"results_officemem_{system}_r{r_mode[-1]}_task2.json")
        prior = json.load(open(path)).get("results", []) if path.exists() else []
        r_state[r_mode] = {"path": path, "results": list(prior), "done": {r["question"][:80] for r in prior}}

    for qi, qa in enumerate(qas):
        question = qa["question"]
        reference = qa["answer"]
        old_claim = qa.get("old_claim", "")
        new_claim = qa.get("new_claim", "")

        pending_r = [r for r in r_modes if question[:80] not in r_state[r]["done"]]
        if not pending_r:
            continue

        for r_mode in pending_r:
            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])
            adaptor = make_adaptor(r_mode, llm, mem)
            result = adaptor.run(question, top_k=top_k)
            pred = result.answer

            ok = judge_standard(llm, question, pred, reference)
            awareness = judge_conflict_awareness(llm, pred, old_claim, new_claim) if old_claim and new_claim else "n/a"

            entry = {
                "question": question[:80], "pred": pred[:200], "reference": reference[:200],
                "correct": ok, "conflict_awareness": awareness,
                "old_claim": old_claim[:100], "new_claim": new_claim[:100],
                "steps": result.steps_taken,
                "traces": [asdict(t) for t in result.traces],
            }
            r_state[r_mode]["results"].append(entry)
            with open(r_state[r_mode]["path"], "w") as f:
                json.dump({"results": r_state[r_mode]["results"], "system": system, "task": "task2", "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

        n = len(r_state[pending_r[0]]["results"])
        print(f"  [{n:3d}/{len(qas)}] Q={question[:50]}...")

    for r_mode in r_modes:
        res = r_state[r_mode]["results"]
        acc = sum(1 for r in res if r["correct"]) / max(len(res), 1)
        aware_res = [r for r in res if r.get("conflict_awareness") not in ("n/a", None)]
        recency = sum(1 for r in aware_res if r["conflict_awareness"] == "new") / max(len(aware_res), 1)
        stale = sum(1 for r in aware_res if r["conflict_awareness"] == "old") / max(len(aware_res), 1)
        print(f"  {r_mode.upper()}: accuracy={acc:.1%} | recency_pref={recency:.1%} | stale_rate={stale:.1%}")


# ═══════════════════════════════════════════════════════════════
# Task 3: 跨文档决策
# ═══════════════════════════════════════════════════════════════

def run_task3(system, r_modes, qas, mem, config):
    top_k = get_top_k(system)
    print(f"  Task 3: {len(qas)} 跨文档 QA (key claims evaluation)")

    r_state = {}
    for r_mode in r_modes:
        path = Path(f"results_officemem_{system}_r{r_mode[-1]}_task3.json")
        prior = json.load(open(path)).get("results", []) if path.exists() else []
        r_state[r_mode] = {"path": path, "results": list(prior), "done": {r["question"][:80] for r in prior}}

    for qi, qa in enumerate(qas):
        question = qa["question"]
        reference = qa["answer"]

        pending_r = [r for r in r_modes if question[:80] not in r_state[r]["done"]]
        if not pending_r:
            continue

        for r_mode in pending_r:
            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])
            adaptor = make_adaptor(r_mode, llm, mem)
            result = adaptor.run(question, top_k=top_k)
            pred = result.answer

            coverage, claims_detail = judge_key_claims(llm, pred, reference)

            entry = {
                "question": question[:80], "pred": pred[:300], "reference": reference[:300],
                "claim_coverage": coverage,
                "claims": claims_detail,
                "correct": coverage >= 0.5,  # 覆盖 ≥50% 算 correct
                "steps": result.steps_taken,
                "traces": [asdict(t) for t in result.traces],
            }
            r_state[r_mode]["results"].append(entry)
            with open(r_state[r_mode]["path"], "w") as f:
                json.dump({"results": r_state[r_mode]["results"], "system": system, "task": "task3", "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

        n = len(r_state[pending_r[0]]["results"])
        print(f"  [{n:3d}/{len(qas)}] coverage={coverage:.0%} | Q={question[:50]}...")

    for r_mode in r_modes:
        res = r_state[r_mode]["results"]
        avg_cov = sum(r["claim_coverage"] for r in res) / max(len(res), 1)
        full_match = sum(1 for r in res if r["claim_coverage"] >= 1.0) / max(len(res), 1)
        half_match = sum(1 for r in res if r["claim_coverage"] >= 0.5) / max(len(res), 1)
        print(f"  {r_mode.upper()}: avg_coverage={avg_cov:.1%} | full_match={full_match:.1%} | ≥50%={half_match:.1%}")


# ═══════════════════════════════════════════════════════════════
# Task 4: 动态演化（两步协议）
# ═══════════════════════════════════════════════════════════════

def run_task4(system, r_modes, qas, mem, config):
    """两步评测：每个 R mode 独立跑，避免 Step 2 的 ingest 污染其他 R mode"""
    top_k = get_top_k(system)
    print(f"  Task 4: {len(qas)} 动态演化 QA (两步协议, per-R-mode 独立)")

    # Task 4 特殊：每个 R mode 需要独立 memory（Step 2 会修改 memory）
    # 外层 R mode，内层 QA
    # 第一个 R mode 用传入的 mem，后续 R mode 需要重建

    _, cluster_to_docs = load_cluster_mapping()
    qa_clusters = set(q.get("cluster_id", "") for q in qas)
    needed_doc_ids = set()
    for c in qa_clusters:
        if c in cluster_to_docs:
            needed_doc_ids.update(cluster_to_docs[c])

    for ri, r_mode in enumerate(r_modes):
        path = Path(f"results_officemem_{system}_r{r_mode[-1]}_task4.json")
        prior = json.load(open(path)).get("results", []) if path.exists() else []
        done = {r["question"][:80] for r in prior}
        results = list(prior)

        # 每个 R mode 用独立 memory
        if ri > 0:
            mem.reset()
            r_save_dir = f"/tmp/bench_officemem/{system}_task4_{r_mode}"
            mem = create_memory(system, r_save_dir)
            print(f"  Re-ingesting for {r_mode.upper()}...")
            docs = load_docs(needed_doc_ids)
            ingest_docs(mem, system, docs, save_dir=r_save_dir)

        print(f"  {r_mode.upper()}: evaluating {len(qas)} QAs...")

        for qi, qa in enumerate(qas):
            question = qa["question"]
            original_answer = qa.get("original_answer", "")
            new_answer = qa.get("new_answer", "")
            edited_doc_path = qa.get("edited_doc_path", "")

            if question[:80] in done:
                continue

            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])
            adaptor = make_adaptor(r_mode, llm, mem)

            # Step 1: eval on current docs (original + any prev edited docs from earlier QAs)
            result1 = adaptor.run(question, top_k=top_k)
            step1_correct = judge_standard(llm, question, result1.answer, original_answer)

            # Step 2: ingest edited doc, then eval again
            if edited_doc_path and os.path.exists(edited_doc_path):
                ingest_single_doc(mem, system, edited_doc_path)

            result2 = adaptor.run(question, top_k=top_k)
            step2_correct = judge_standard(llm, question, result2.answer, new_answer)
            step2_stale = judge_standard(llm, question, result2.answer, original_answer) if not step2_correct else False

            entry = {
                "question": question[:80],
                "original_answer": original_answer[:200],
                "new_answer": new_answer[:200],
                "step1_pred": result1.answer[:200],
                "step1_correct": step1_correct,
                "step2_pred": result2.answer[:200],
                "step2_correct": step2_correct,
                "step2_stale": step2_stale,
                "edit_id": qa.get("edit_id", ""),
                "edit_description": qa.get("edit_description", "")[:100],
                "steps": result2.steps_taken,
                "traces": [asdict(t) for t in result2.traces],
            }
            results.append(entry)
            with open(path, "w") as f:
                json.dump({"results": results, "system": system, "task": "task4", "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

            print(f"  [{len(results):3d}/{len(qas)}] {r_mode.upper()} s1={'Y' if step1_correct else 'N'} s2={'Y' if step2_correct else 'N'} stale={'Y' if step2_stale else 'N'} | Q={question[:40]}...")

        n = max(len(results), 1)
        s1 = sum(1 for r in results if r["step1_correct"]) / n
        s2 = sum(1 for r in results if r["step2_correct"]) / n
        stale = sum(1 for r in results if r.get("step2_stale")) / n
        print(f"  {r_mode.upper()}: baseline_acc={s1:.1%} | update_acc={s2:.1%} | stale_rate={stale:.1%}")


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

TASK_RUNNERS = {
    "task1": run_task1,
    "task2_conflict": run_task2,
    "task3_cross_doc": run_task3,
    "task4_dynamic_v2": run_task4,
}


def run_officemem(system, r_modes, task, cluster_filter=None):
    config = get_config()

    qas = load_task_qas(task)
    if not qas:
        print(f"No QAs for task={task}")
        return

    if cluster_filter:
        qas = [q for q in qas if q.get("cluster_id") in cluster_filter]

    print(f"\n{'='*60}")
    print(f"OfficeMem-Eval | {system} | {task} | {len(qas)} QAs | {','.join(r.upper() for r in r_modes)}")
    print(f"{'='*60}")

    # 加载 docs
    _, cluster_to_docs = load_cluster_mapping()
    qa_clusters = set(q.get("cluster_id", "") for q in qas)
    needed_doc_ids = set()
    for c in qa_clusters:
        if c in cluster_to_docs:
            needed_doc_ids.update(cluster_to_docs[c])
    if not needed_doc_ids:
        needed_doc_ids = None

    print(f"  Loading docs (clusters: {len(qa_clusters)}, docs: {len(needed_doc_ids) if needed_doc_ids else 'all'})...")
    docs = load_docs(needed_doc_ids)
    print(f"  Loaded {len(docs)} docs")

    # Ingest
    save_dir = f"/tmp/bench_officemem/{system}_{task}"
    mem = create_memory(system, save_dir)
    print(f"  Ingesting {len(docs)} docs...")
    t0 = time.time()
    n_chunks = ingest_docs(mem, system, docs, save_dir=save_dir)
    ingest_time = time.time() - t0
    print(f"  Ingested {n_chunks} chunks in {ingest_time:.0f}s")

    # 调用 task-specific runner
    runner = TASK_RUNNERS.get(task)
    if runner:
        runner(system, r_modes, qas, mem, config)
    else:
        print(f"  [ERR] No runner for task={task}")

    mem.reset()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=["simple", "mem0", "hipporag", "amem", "raptor", "mem0g", "memgpt"])
    parser.add_argument("--task", default="task1", help="task1|task2_conflict|task3_cross_doc|task4_dynamic_v2|all")
    parser.add_argument("--r", default="r1,r2,r3", help="Comma-separated: r1,r2,r3")
    parser.add_argument("--cluster", default=None, help="Filter by cluster_id, comma-separated")
    args = parser.parse_args()

    r_modes = [r.strip() for r in args.r.split(",")]
    cluster_filter = set(args.cluster.split(",")) if args.cluster else None

    if args.task == "all":
        tasks = list(TASK_RUNNERS.keys())
    else:
        tasks = [args.task]

    for task in tasks:
        run_officemem(args.system, r_modes, task=task, cluster_filter=cluster_filter)


if __name__ == "__main__":
    main()
