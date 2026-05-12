#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一 R1/R2/R3 评测脚本

对指定系统 × 指定 benchmark，ingest 一次后依次跑 R1/R2/R3 infer。
结果分别保存到 results_{bench}_{system}_r{1,2,3}.json

用法:
  python bench_r123.py --system simple --bench memory_probe
  python bench_r123.py --system hipporag --bench structmemeval
  python bench_r123.py --system mem0 --bench amemgym
  python bench_r123.py --system simple --bench all   # 跑全部 3 bench
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from simpleMem_src import get_config, OpenAIClient
from dataclasses import asdict
from adaptors import (
    SingleTurnAdaptor, IterativeAdaptor, PlanAndActAdaptor,
    AdaptorResult,
)


# ── System factory ───────────────────────────────────────────

def create_memory(system: str, save_dir: str):
    if system == "simple":
        from simpleMem_src import SimpleRAGMemory
        return SimpleRAGMemory()
    elif system == "mem0":
        from mem0_bench_src import Mem0RAGMemory
        # 用 save_dir 持久化 Qdrant，支持断点续传
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        return Mem0RAGMemory(collection_name=Path(save_dir).name, storage_path=save_dir)
    elif system == "hipporag":
        from hipporag_bench_src import HippoRAGMemory
        return HippoRAGMemory(save_dir=save_dir)
    elif system == "amem":
        from amem_bench_src import AMemBenchMemory
        return AMemBenchMemory(save_dir=save_dir)
    elif system == "raptor":
        from raptor_bench_src import RaptorBenchMemory
        # chunk_size + tb_max_tokens 都调大，禁用 raptor 内部两层切分
        return RaptorBenchMemory(save_dir=save_dir, chunk_size=8000, tb_max_tokens=8000)
    elif system == "mem0g":
        from mem0g_bench_src import Mem0GMemory
        return Mem0GMemory(collection_name=Path(save_dir).name)
    elif system == "memgpt":
        from memgpt_bench_src import MemGPTMemory
        return MemGPTMemory(agent_name=Path(save_dir).name)
    else:
        raise ValueError(f"Unknown system: {system}")


def needs_build(system: str) -> bool:
    return system in ("hipporag", "amem", "raptor")  # mem0g/memgpt: incremental, no build


def get_top_k(system: str) -> int:
    return {"simple": 5, "mem0": 5, "hipporag": 5, "amem": 10, "raptor": 10, "mem0g": 10, "memgpt": 5}.get(system, 10)


# ── Adaptor factory ──────────────────────────────────────────

def make_adaptor(r_mode: str, llm, mem):
    if r_mode == "r1":
        return SingleTurnAdaptor(llm, mem)
    elif r_mode == "r2":
        return IterativeAdaptor(llm, mem)
    elif r_mode == "r3":
        return PlanAndActAdaptor(llm, mem, max_expansion_steps=6)
    else:
        raise ValueError(f"Unknown r_mode: {r_mode}")


# ── Judge ────────────────────────────────────────────────────

def judge_answer(llm, question, pred, reference, category="default"):
    ref_text = reference if isinstance(reference, str) else reference.get("text", "")
    if category == "recommendations":
        criteria = reference.get("evaluation_criteria", []) if isinstance(reference, dict) else []
        criteria_str = "\n".join(f"- {c}" for c in criteria) if criteria else ""
        prompt = (
            "You are a strict judge evaluating a memory recall answer.\n\n"
            f"Question: {question}\nReference answer: {ref_text}\n"
            + (f"Evaluation criteria:\n{criteria_str}\n" if criteria_str else "")
            + f"Predicted answer: {pred}\n\n"
            "Does the predicted answer satisfy the criteria and semantically match the reference?\n"
            "Answer ONLY 'yes' or 'no'."
        )
    else:
        prompt = (
            "Does the predicted answer semantically match the reference?\n"
            "Answer ONLY 'yes' or 'no'.\n\n"
            f"Question: {question}\nReference: {ref_text}\nPredicted: {pred}\n\nMatch:"
        )
    r = llm.generate(prompt, temperature=0.0, max_tokens=10)
    return "yes" in r.lower()


# ═══════════════════════════════════════════════════════════════
# memory-probe
# ═══════════════════════════════════════════════════════════════

def run_memory_probe(system, r_modes, start=0, end=None):
    data = json.load(open("memory-probe/data/locomo10.json"))
    convs = data if isinstance(data, list) else data.get("conversations", [data])
    end = end or len(convs)
    top_k = get_top_k(system)
    config = get_config()

    suffix = f"_{start}_{end}" if start > 0 or end < len(convs) else ""

    # Per-R-mode state: results + done_ids
    r_state = {}
    for r_mode in r_modes:
        results_path = Path(f"results_memory_probe_{system}_r{r_mode[-1]}{suffix}.json")
        prior = []
        done_ids = set()
        if results_path.exists():
            prior = json.load(open(results_path)).get("results", [])
            done_ids = {r["conv_id"] for r in prior}
        r_state[r_mode] = {"path": results_path, "results": list(prior), "done_ids": done_ids}
    print(f"\n{'='*60}\nmemory-probe | {system} | {','.join(r.upper() for r in r_modes)} [{start},{end}) (ingest-once)\n{'='*60}")

    for ci, conv in list(enumerate(convs))[start:end]:
        conv_id = conv.get("sample_id", ci)
        # Skip if ALL R modes already done for this conv
        pending_r = [r for r in r_modes if conv_id not in r_state[r]["done_ids"]]
        if not pending_r:
            continue

        try:
            mem = create_memory(system, f"/tmp/bench_r123/{system}_mp_{ci}")
            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])

            # Ingest ONCE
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

            # Eval ALL pending R modes on same memory
            qas = conv.get("qa", [])
            for r_mode in pending_r:
                adaptor = make_adaptor(r_mode, llm, mem)
                correct = 0
                qa_results = []

                for qa in qas:
                    question = qa["question"]
                    reference = str(qa.get("answer", ""))
                    category = qa.get("category", 0)

                    result = adaptor.run(question, top_k=top_k)
                    pred = result.answer
                    ok = judge_answer(llm, question, pred, reference)
                    if ok:
                        correct += 1
                    qa_results.append({
                        "question": question[:80],
                        "category": category,
                        "correct": ok,
                        "pred": pred[:120],
                        "reference": reference[:80],
                        "steps": result.steps_taken,
                        "traces": [asdict(t) for t in result.traces],
                    })

                r_state[r_mode]["results"].append({
                    "conv_id": conv_id,
                    "n_queries": len(qas),
                    "correct": correct,
                    "qa_results": qa_results,
                })

                # Incremental save per R mode
                with open(r_state[r_mode]["path"], "w") as f:
                    json.dump({"results": r_state[r_mode]["results"], "system": system, "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

                n_done = len(r_state[r_mode]["results"])
                print(f"  [{n_done:2d}/{len(convs)}] conv={ci} {r_mode.upper()} {correct}/{len(qas)}  steps_avg={sum(q['steps'] for q in qa_results)/len(qa_results):.1f}")

        except Exception as e:
            print(f"  [ERR] conv={ci} ERROR: {e}")
            import traceback; traceback.print_exc()
            continue

        mem.reset()

    for r_mode in r_modes:
        res = r_state[r_mode]["results"]
        total_c = sum(r["correct"] for r in res)
        total_q = sum(r["n_queries"] for r in res)
        if total_q:
            print(f"  {r_mode.upper()} 总准确率: {total_c}/{total_q} ({total_c/total_q*100:.1f}%)")


# ═══════════════════════════════════════════════════════════════
# StructMemEval
# ═══════════════════════════════════════════════════════════════

def run_structmemeval(system, r_modes, start=0, end=None):
    BASE = Path("StructMemEval/benchmark")
    CATEGORIES = {
        "state_machine_location": BASE / "data" / "state_machine_location",
        "tree_based": BASE / "tree_based" / "graph_configs",
        "recommendations": BASE / "recommendations" / "data",
    }
    top_k = get_top_k(system)
    config = get_config()

    tasks = []
    for cat, cat_dir in CATEGORIES.items():
        if cat_dir.exists():
            for fp in sorted(cat_dir.rglob("*.json")):
                tasks.append({"category": cat, "path": fp})

    end = end or len(tasks)
    tasks_slice = list(enumerate(tasks))[start:end]
    suffix = f"_{start}_{end}" if start > 0 or end < len(tasks) else ""

    # Per-R-mode state
    r_state = {}
    for r_mode in r_modes:
        results_path = Path(f"results_structmemeval_{system}_r{r_mode[-1]}{suffix}.json")
        prior = []
        done_keys = set()
        if results_path.exists():
            prior = json.load(open(results_path)).get("results", [])
            done_keys = {(r["category"], r["case_id"]) for r in prior if not r.get("skipped")}
        r_state[r_mode] = {"path": results_path, "results": list(prior), "done_keys": done_keys}

    print(f"\n{'='*60}\nStructMemEval | {system} | {','.join(r.upper() for r in r_modes)} [{start},{end}) (ingest-once)\n{'='*60}")

    for ti, task in tasks_slice:
        cat = task["category"]
        fp = task["path"]
        case = json.load(open(fp))
        case_id = case.get("case_id", fp.stem)
        queries = case.get("queries", [])

        # Skip if ALL R modes already done for this case
        pending_r = [r for r in r_modes if (cat, case_id) not in r_state[r]["done_keys"]]
        if not pending_r or not queries:
            continue

        try:
            mem = create_memory(system, f"/tmp/bench_r123/{system}_sme_{ti}")
            llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])

            # Ingest ONCE
            for session in case.get("sessions", []):
                msgs = session.get("messages", [])
                if cat == "tree_based":
                    body = "\n".join(m["content"] for m in msgs)
                else:
                    body = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
                mem.add_memory(f"[Session: {session.get('session_id', '?')}]\n{body}")

            if needs_build(system):
                mem.build_index()

            # Eval ALL pending R modes on same memory
            for r_mode in pending_r:
                adaptor = make_adaptor(r_mode, llm, mem)
                correct = 0
                qa_results = []

                for q in queries:
                    result = adaptor.run(q["question"], top_k=top_k)
                    pred = result.answer
                    ok = judge_answer(llm, q["question"], pred, q.get("reference_answer", {}), cat)
                    if ok:
                        correct += 1
                    qa_results.append({"question": q["question"][:80], "correct": ok, "pred": pred[:120], "steps": result.steps_taken, "traces": [asdict(t) for t in result.traces]})

                r_state[r_mode]["results"].append({
                    "case_id": case_id, "category": cat,
                    "n_queries": len(queries), "correct": correct,
                    "qa_results": qa_results,
                })

                with open(r_state[r_mode]["path"], "w") as f:
                    json.dump({"results": r_state[r_mode]["results"], "system": system, "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

                n_done = len(r_state[r_mode]["results"])
                print(f"  [{n_done:3d}/{len(tasks)}] {cat[:20]:20s} {case_id[:25]:25s} {r_mode.upper()} {correct}/{len(queries)}")

        except Exception as e:
            print(f"  [ERR/{len(tasks)}] {cat[:20]:20s} {case_id[:25]:25s} ERROR: {e}")
            import traceback; traceback.print_exc()
            continue

        mem.reset()

    for r_mode in r_modes:
        valid = [r for r in r_state[r_mode]["results"] if not r.get("skipped")]
        total_c = sum(r["correct"] for r in valid)
        total_q = sum(r["n_queries"] for r in valid)
        if total_q:
            print(f"  {r_mode.upper()} 总准确率: {total_c}/{total_q} ({total_c/total_q*100:.1f}%)")


# ═══════════════════════════════════════════════════════════════
# AMemGym (on-policy)
# ═══════════════════════════════════════════════════════════════

def find_correct_index(qa, period_state):
    required_info = qa.get("required_info", [])
    correct_state = [period_state.get(k, "") for k in required_info]
    for i, choice in enumerate(qa.get("answer_choices", [])):
        if choice.get("state") == correct_state:
            return i
    return 0


def run_amemgym(system, r_modes, start=0, end=None):
    data = json.load(open("data/amemgym/v1.base/data.json"))
    all_users = data if isinstance(data, list) else list(data.values())
    end = end or len(all_users)
    users = list(enumerate(all_users))[start:end]
    top_k = get_top_k(system)
    config = get_config()
    is_incremental = system in ("simple", "mem0", "mem0g", "memgpt")
    suffix = f"_{start}_{end}" if start > 0 or end < len(all_users) else ""

    # Per-R-mode state
    r_state = {}
    for r_mode in r_modes:
        results_path = Path(f"results_amemgym_{system}_r{r_mode[-1]}{suffix}.json")
        r_state[r_mode] = {"path": results_path, "results": [], "user_data": {}}

    print(f"\n{'='*60}\nAMemGym on-policy | {system} | {','.join(r.upper() for r in r_modes)} [{start},{end}) (ingest-once)\n{'='*60}")

    for uid, user in users:
        save_dir = f"/tmp/bench_r123/{system}_ag_{uid}"
        periods = user.get("periods", [])
        qas = user.get("qas", [])

        # Per-R-mode accumulators for this user
        r_accum = {}
        for r_mode in r_modes:
            r_accum[r_mode] = {"total_correct": 0, "total_evals": 0, "period_results": []}

        if is_incremental:
            mem = create_memory(system, save_dir)

        for pi in range(len(periods)):
            period_state = periods[pi]["state"]

            if is_incremental:
                # Add only this period (ONCE)
                for session in periods[pi].get("sessions", []):
                    query = session.get("query", "")
                    exposed = session.get("exposed_states", {})
                    session_time = session.get("session_time", "")
                    if not query: continue
                    parts = [f"[Time: {session_time}]", f"User query: {query}"]
                    if exposed:
                        parts.append("States: " + ", ".join(f"{k}={v}" for k, v in exposed.items()))
                    mem.add_memory("\n".join(parts))
            else:
                # Cumulative rebuild
                mem = create_memory(system, save_dir)
                for p in periods[:pi+1]:
                    for session in p.get("sessions", []):
                        query = session.get("query", "")
                        exposed = session.get("exposed_states", {})
                        session_time = session.get("session_time", "")
                        if not query: continue
                        parts = [f"[Time: {session_time}]", f"User query: {query}"]
                        if exposed:
                            parts.append("States: " + ", ".join(f"{k}={v}" for k, v in exposed.items()))
                        mem.add_memory("\n".join(parts))
                if needs_build(system):
                    mem.build_index()

            # Eval ALL R modes on same memory state (ingest-once per period)
            for r_mode in r_modes:
                llm = OpenAIClient(api_key=config.llm["api_key"], base_url=config.llm["base_url"], model=config.llm["model"])
                adaptor = make_adaptor(r_mode, llm, mem)
                period_correct = 0

                for qa in qas:
                    correct_idx = find_correct_index(qa, period_state)
                    choices = qa.get("answer_choices", [])
                    choices_str = "\n".join(f"  ({i}) {c['answer'][:150]}" for i, c in enumerate(choices))
                    task = f"Question: {qa['query']}\n\nChoices:\n{choices_str}\n\nReply with ONLY the choice number."

                    try:
                        result = adaptor.run(task, top_k=top_k)
                        m = re.search(r'\d+', result.answer)
                        pred_idx = int(m.group()) if m and 0 <= int(m.group()) < len(choices) else 0
                    except Exception as e:
                        print(f"[QA_ERROR] {system} {r_mode} uid={uid} period={pi}: {type(e).__name__}: {str(e)[:100]}")
                        pred_idx = 0
                    if pred_idx == correct_idx:
                        period_correct += 1

                r_accum[r_mode]["total_correct"] += period_correct
                r_accum[r_mode]["total_evals"] += len(qas)
                r_accum[r_mode]["period_results"].append({"period_idx": pi, "correct": period_correct})

            if not is_incremental:
                mem.reset()

        if is_incremental:
            mem.reset()

        # Save per-R-mode results for this user
        for r_mode in r_modes:
            acc_data = r_accum[r_mode]
            acc = acc_data["total_correct"] / acc_data["total_evals"] * 100 if acc_data["total_evals"] else 0
            per_p = " ".join(str(pr["correct"]) for pr in acc_data["period_results"])
            print(f"  [{uid+1:2d}] user={uid} {r_mode.upper()} {acc_data['total_correct']}/{acc_data['total_evals']} ({acc:.1f}%)  [{per_p}]")

            r_state[r_mode]["results"].append({
                "user_id": user.get("id", str(uid)),
                "total_correct": acc_data["total_correct"],
                "total_evals": acc_data["total_evals"],
                "period_results": acc_data["period_results"],
            })

            with open(r_state[r_mode]["path"], "w") as f:
                json.dump({"results": r_state[r_mode]["results"], "system": system, "r_mode": r_mode}, f, indent=2, ensure_ascii=False)

    for r_mode in r_modes:
        res = r_state[r_mode]["results"]
        total_c = sum(r["total_correct"] for r in res)
        total_e = sum(r["total_evals"] for r in res)
        if total_e:
            print(f"  {r_mode.upper()} 总准确率: {total_c}/{total_e} ({total_c/total_e*100:.1f}%)")


# ═══════════════════════════════════════════════════════════════

BENCH_MAP = {
    "memory_probe": run_memory_probe,
    "structmemeval": run_structmemeval,
    "amemgym": run_amemgym,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=["simple", "mem0", "hipporag", "amem", "raptor", "mem0g", "memgpt"])
    parser.add_argument("--bench", required=True, help="memory_probe|structmemeval|amemgym|all")
    parser.add_argument("--r", default="r1,r2,r3", help="Comma-separated: r1,r2,r3")
    parser.add_argument("--start", type=int, default=0, help="Start index (conv/case/user)")
    parser.add_argument("--end", type=int, default=None, help="End index (conv/case/user)")
    args = parser.parse_args()

    r_modes = [r.strip() for r in args.r.split(",")]

    if args.bench == "all":
        benches = ["memory_probe", "structmemeval", "amemgym"]
    else:
        benches = [args.bench]

    for bench in benches:
        fn = BENCH_MAP[bench]
        fn(args.system, r_modes, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
