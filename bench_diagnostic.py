#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W/R/U 抽样诊断脚本

对每个 benchmark × category 抽样少量 case，跑 R1/R2/R3 并记录完整 trace。
用 LLM judge 每轮 evidence 是否包含答案，精确分解 Write/Read/Utilization failure。

用法:
  python bench_diagnostic.py --system simple
  python bench_diagnostic.py --system mem0
  python bench_diagnostic.py --system hipporag --bench memory_probe
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, OpenAIClient
from adaptors import SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor, StepTrace
from bench_r123 import create_memory, needs_build, get_top_k


config = get_config()

def make_llm():
    return OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])


def evidence_contains_answer(llm, question, gold, evidence_text):
    """LLM judge: evidence 是否包含回答问题所需的信息"""
    if not evidence_text.strip():
        return False
    prompt = (
        "Does the following evidence contain enough information to answer the question?\n\n"
        f"Question: {question}\n"
        f"Reference answer: {gold}\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Answer ONLY 'yes' or 'no'."
    )
    r = llm.generate(prompt, temperature=0.0, max_tokens=10)
    return "yes" in r.lower()


def classify_wru(llm, question, gold, traces, pred_correct):
    """精确 W/R/U 分类

    1. 检查 R1 的 evidence（正常 top_k）是否包含答案 → Read check
    2. 如果 R1 没有，检查后续轮次是否找到 → 区分 Read failure vs deeper issues
    3. pred 对了 → Correct
    4. evidence 有但 pred 错 → Utilization failure
    5. evidence 没有 → Read failure（简化：Write+Read 合并，因为无法区分）
    """
    if pred_correct:
        return "correct"

    # 检查所有轮次的 evidence 是否包含答案
    all_evidence = "\n".join(
        text for t in traces for text in t.evidence_texts
    )
    if evidence_contains_answer(llm, question, gold, all_evidence):
        return "util_failure"  # 检索到了但没用对

    # 只看第一轮（R1 等效）
    if traces and traces[0].evidence_texts:
        first_evidence = "\n".join(traces[0].evidence_texts)
        if evidence_contains_answer(llm, question, gold, first_evidence):
            return "util_failure"  # 第一轮就有，后续轮反而丢了

    return "read_failure"  # 所有轮次都没找到（可能是 Write 或 Read 问题）


def judge_answer(llm, question, pred, reference):
    ref_text = reference if isinstance(reference, str) else reference.get("text", "")
    prompt = (
        "Does the predicted answer semantically match the reference?\n"
        "Answer ONLY 'yes' or 'no'.\n\n"
        f"Question: {question}\nReference: {ref_text}\nPredicted: {pred}\n\nMatch:"
    )
    r = llm.generate(prompt, temperature=0.0, max_tokens=10)
    return "yes" in r.lower()


# ═══════════════════════════════════════════════════════════════
# memory-probe 抽样
# ═══════════════════════════════════════════════════════════════

def diagnose_memory_probe(system):
    print(f"\n{'='*60}\nmemory-probe 诊断 | {system}\n{'='*60}")

    data = json.load(open("memory-probe/data/locomo10.json"))
    convs = data if isinstance(data, list) else data.get("conversations", [data])
    conv = convs[0]  # 只用 conv 0
    top_k = get_top_k(system)

    # Ingest conv 0
    mem = create_memory(system, f"/tmp/bench_diag/{system}_mp_0")
    llm = make_llm()
    conversation = conv["conversation"]
    session_keys = sorted(
        [k for k in conversation.keys() if re.match(r"session_\d+$", k)],
        key=lambda x: int(x.split("_")[1])
    )
    for sk in session_keys:
        date = conversation.get(sk + "_date_time", "")
        turns = conversation[sk]
        header = f"[{date}]" if date else ""
        body = "\n".join(f"{t.get('speaker','')}: {t.get('text','')}" for t in turns)
        mem.add_memory((header + "\n" + body).strip())
    if needs_build(system):
        mem.build_index()

    # 每 category 抽 3 QA
    qas = conv.get("qa", [])
    cat_qas = defaultdict(list)
    for qa in qas:
        cat_qas[qa.get("category", 0)].append(qa)

    results = []
    for cat in sorted(cat_qas.keys()):
        sample = cat_qas[cat][:3]
        for qa in sample:
            question = qa["question"]
            gold = str(qa.get("answer", ""))

            qa_result = {"question": question[:80], "gold": gold[:60], "category": cat, "r_results": {}}

            for r_name, AdaptorCls in [("R1", SingleTurnAdaptor), ("R2", IterativeAdaptor), ("R3", PlanAndActAdaptor)]:
                llm_inst = make_llm()
                if r_name == "R3":
                    adaptor = AdaptorCls(llm_inst, mem, max_expansion_steps=6)
                else:
                    adaptor = AdaptorCls(llm_inst, mem)

                result = adaptor.run(question, top_k=top_k)
                correct = judge_answer(llm_inst, question, result.answer, gold)
                wru = classify_wru(llm_inst, question, gold, result.traces, correct)

                qa_result["r_results"][r_name] = {
                    "pred": result.answer[:120],
                    "correct": correct,
                    "wru": wru,
                    "steps": result.steps_taken,
                    "traces": [asdict(t) for t in result.traces],
                }

                print(f"  cat={cat} {r_name}: {wru:15s} | correct={correct} steps={result.steps_taken} | Q={question[:40]}...")

            results.append(qa_result)

    mem.reset()
    return results


# ═══════════════════════════════════════════════════════════════
# StructMemEval 抽样
# ═══════════════════════════════════════════════════════════════

def diagnose_structmemeval(system):
    print(f"\n{'='*60}\nStructMemEval 诊断 | {system}\n{'='*60}")

    BASE = Path("StructMemEval/benchmark")
    CATEGORIES = {
        "state_machine_location": BASE / "data" / "state_machine_location",
        "tree_based": BASE / "tree_based" / "graph_configs",
        "recommendations": BASE / "recommendations" / "data",
    }
    top_k = get_top_k(system)
    results = []

    for cat, cat_dir in CATEGORIES.items():
        fps = sorted(cat_dir.rglob("*.json"))[:1]  # 每 cat 1 case
        for fp in fps:
            case = json.load(open(fp))
            case_id = case.get("case_id", fp.stem)
            queries = case.get("queries", [])
            if not queries:
                continue

            mem = create_memory(system, f"/tmp/bench_diag/{system}_sme_{case_id}")
            llm = make_llm()

            for session in case.get("sessions", []):
                msgs = session.get("messages", [])
                if cat == "tree_based":
                    body = "\n".join(m["content"] for m in msgs)
                else:
                    body = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
                mem.add_memory(f"[Session: {session.get('session_id', '?')}]\n{body}")
            if needs_build(system):
                mem.build_index()

            for q in queries[:2]:  # 每 case 最多 2 QA
                question = q["question"]
                ref = q.get("reference_answer", {})
                gold = ref.get("text", "") if isinstance(ref, dict) else str(ref)

                qa_result = {"question": question[:80], "gold": gold[:60], "category": cat, "case_id": case_id, "r_results": {}}

                for r_name, AdaptorCls in [("R1", SingleTurnAdaptor), ("R2", IterativeAdaptor), ("R3", PlanAndActAdaptor)]:
                    llm_inst = make_llm()
                    adaptor = AdaptorCls(llm_inst, mem) if r_name != "R3" else AdaptorCls(llm_inst, mem, max_expansion_steps=6)
                    result = adaptor.run(question, top_k=top_k)
                    correct = judge_answer(llm_inst, question, result.answer, gold)
                    wru = classify_wru(llm_inst, question, gold, result.traces, correct)

                    qa_result["r_results"][r_name] = {
                        "pred": result.answer[:120],
                        "correct": correct,
                        "wru": wru,
                        "steps": result.steps_taken,
                        "traces": [asdict(t) for t in result.traces],
                    }
                    print(f"  {cat[:15]:15s} {r_name}: {wru:15s} | correct={correct} steps={result.steps_taken}")

                results.append(qa_result)
            mem.reset()

    return results


# ═══════════════════════════════════════════════════════════════
# AMemGym 抽样
# ═══════════════════════════════════════════════════════════════

def diagnose_amemgym(system):
    print(f"\n{'='*60}\nAMemGym 诊断 | {system}\n{'='*60}")

    data = json.load(open("data/amemgym/v1.base/data.json"))
    users = data if isinstance(data, list) else list(data.values())
    user = users[0]  # 1 user
    top_k = get_top_k(system)
    is_incremental = system in ("simple", "mem0")

    results = []
    # 只看 period 0 和 period 10（最早和最晚）
    for pi in [0, len(user["periods"]) - 1]:
        period = user["periods"][pi]
        period_state = period["state"]

        if is_incremental:
            if pi == 0:
                mem = create_memory(system, f"/tmp/bench_diag/{system}_ag_0")
            # Add this period's data
            for session in period.get("sessions", []):
                query = session.get("query", "")
                exposed = session.get("exposed_states", {})
                if not query: continue
                parts = [f"User query: {query}"]
                if exposed:
                    parts.append("States: " + ", ".join(f"{k}={v}" for k, v in exposed.items()))
                mem.add_memory("\n".join(parts))
        else:
            mem = create_memory(system, f"/tmp/bench_diag/{system}_ag_p{pi}")
            for p in user["periods"][:pi+1]:
                for session in p.get("sessions", []):
                    query = session.get("query", "")
                    exposed = session.get("exposed_states", {})
                    if not query: continue
                    parts = [f"User query: {query}"]
                    if exposed:
                        parts.append("States: " + ", ".join(f"{k}={v}" for k, v in exposed.items()))
                    mem.add_memory("\n".join(parts))
            if needs_build(system):
                mem.build_index()

        qas = user.get("qas", [])[:3]  # 3 QA
        for qa in qas:
            question = qa["query"]
            required_info = qa.get("required_info", [])
            correct_state = [period_state.get(k, "") for k in required_info]
            choices = qa.get("answer_choices", [])
            correct_idx = next((i for i, c in enumerate(choices) if c.get("state") == correct_state), 0)
            gold = choices[correct_idx].get("text", "")[:60] if correct_idx < len(choices) else "?"

            qa_result = {"question": question[:80], "gold": gold, "period": pi, "r_results": {}}

            for r_name, AdaptorCls in [("R1", SingleTurnAdaptor), ("R2", IterativeAdaptor)]:
                llm_inst = make_llm()
                adaptor = AdaptorCls(llm_inst, mem)
                choices_str = "\n".join(f"  ({i}) {c.get('text','')}" for i, c in enumerate(choices))
                task = f"Question: {question}\n\nChoices:\n{choices_str}\n\nReply with ONLY the choice number."
                result = adaptor.run(task, top_k=top_k)

                m = re.search(r'\d+', result.answer)
                pred_idx = int(m.group()) if m and 0 <= int(m.group()) < len(choices) else 0
                correct = (pred_idx == correct_idx)

                wru = classify_wru(llm_inst, question, gold, result.traces, correct)

                qa_result["r_results"][r_name] = {
                    "pred_idx": pred_idx,
                    "correct": correct,
                    "wru": wru,
                    "steps": result.steps_taken,
                    "traces": [asdict(t) for t in result.traces],
                }
                print(f"  period={pi} {r_name}: {wru:15s} | correct={correct} steps={result.steps_taken}")

            results.append(qa_result)

        if not is_incremental:
            mem.reset()

    if is_incremental:
        mem.reset()
    return results


# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=["simple", "mem0", "hipporag", "amem", "raptor"])
    parser.add_argument("--bench", default="all", help="memory_probe|structmemeval|amemgym|all")
    args = parser.parse_args()

    all_results = {}

    benches = ["memory_probe", "structmemeval", "amemgym"] if args.bench == "all" else [args.bench]

    for bench in benches:
        if bench == "memory_probe":
            all_results[bench] = diagnose_memory_probe(args.system)
        elif bench == "structmemeval":
            all_results[bench] = diagnose_structmemeval(args.system)
        elif bench == "amemgym":
            all_results[bench] = diagnose_amemgym(args.system)

    # 汇总
    print(f"\n{'='*60}\nW/R/U 汇总 | {args.system}\n{'='*60}")
    for bench, results in all_results.items():
        print(f"\n  [{bench}]")
        for r_name in ["R1", "R2", "R3"]:
            counts = defaultdict(int)
            for qa in results:
                if r_name in qa.get("r_results", {}):
                    counts[qa["r_results"][r_name]["wru"]] += 1
            total = sum(counts.values())
            if total == 0:
                continue
            print(f"    {r_name}: correct={counts['correct']}/{total} "
                  f"read_fail={counts['read_failure']}/{total} "
                  f"util_fail={counts['util_failure']}/{total}")

    # 保存
    out_path = f"results_diagnostic_{args.system}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n保存到 {out_path}")


if __name__ == "__main__":
    main()
