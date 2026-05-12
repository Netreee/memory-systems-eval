#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一 W/R vs U 分析

对 4 个 benchmark × 所有系统 × R1R2R3，分类每道 QA：
- Correct: 答对
- Retrieval Failure (W+R 合并): 找不到信息
- Utilization Failure: 找到了但用错

分类规则:
- 答对 → Correct
- 答案为空/"不知道" → Retrieval Failure
- 其他错答 → Utilization Failure
"""

import json
import glob
import os
import re
from collections import defaultdict
from pathlib import Path
import pandas as pd

AGEMEM_ROOT = Path(__file__).resolve().parent
DEFAULT_MEMORAXIS_ROOT = AGEMEM_ROOT.parent / "memoRaxis"
MAB_BENCH_DATA = Path(
    os.environ.get("MAB_BENCH_DATA", DEFAULT_MEMORAXIS_ROOT / "MemoryAgentBench" / "data")
)
MAB_RESULTS_DIR = Path(os.environ.get("MAB_RESULTS_DIR", AGEMEM_ROOT / "mab_data"))


# ── "不知道"关键词 ───────────────────────────────────────────
IDK_PATTERNS = [
    "don't know", "i don't", "do not know",
    "not mentioned", "not found", "no information",
    "cannot determine", "cannot find", "unable to",
    "not provided", "not specified", "no relevant",
    "does not mention", "not clear", "not available",
    "信息不足", "无法确定", "没有提到", "无法回答",
    "没有信息", "不清楚", "没有相关", "未提及",
    "insufficient", "lack of information",
    "not enough context", "not enough information",
]


def classify_failure(pred, correct):
    """根据 pred 文本和 correct 标志分类"""
    if correct:
        return "correct"
    if not pred or not str(pred).strip():
        return "retrieval_failure"
    p = str(pred).lower()
    if any(kw in p for kw in IDK_PATTERNS):
        return "retrieval_failure"
    return "util_failure"


# ── AR/CR/TTL/LR 评估（复用 memoRaxis 规则）──────────────────

def ar_correct(pred, gold_list):
    """AR: 任一 gold 是否出现在 pred 中（关键词包含）"""
    p = str(pred).lower()
    for g in gold_list:
        if str(g).lower() in p:
            return True
    return False


def ttl_correct(pred, gold_list):
    """TTL: Entity ID 匹配（类似 AR）"""
    return ar_correct(pred, gold_list)


def cr_correct(pred, gold_list):
    """CR: substring match"""
    return ar_correct(pred, gold_list)


def extract_answer_from_pred(pred):
    """TTL 预测里可能包含推理过程，需要提取答案"""
    return str(pred)


# ── 加载 MAB ground truth ────────────────────────────────

def load_mab_gt():
    """返回 {task: {inst_idx: {q_idx: [gold_answers]}}}"""
    mapping = {
        "AR": "Accurate_Retrieval",
        "CR": "Conflict_Resolution",
        "LR": "Long_Range_Understanding",
        "TTL": "Test_Time_Learning",
    }
    gt = {}
    for task, fname in mapping.items():
        df = pd.read_parquet(MAB_BENCH_DATA / f"{fname}-00000-of-00001.parquet")
        gt[task] = {}
        for inst_idx in range(len(df)):
            row = df.iloc[inst_idx]
            answers = row["answers"]
            gt[task][inst_idx] = {}
            for q_idx, a in enumerate(answers):
                gt[task][inst_idx][q_idx] = list(a) if hasattr(a, "__iter__") else [str(a)]
    return gt


# ── MAB 结果处理 ─────────────────────────────────────────

def parse_mab_filename(fname):
    """从文件名解析 (system, task, inst_idx, r_mode)"""
    name = os.path.basename(fname).replace(".json", "")

    # 任务识别
    if "acc_ret" in name or "accurate_retrieval" in name.lower():
        task = "AR"
    elif "conflict" in name or "_cr_" in name:
        task = "CR"
    elif "long_range" in name or "_lr_" in name:
        task = "LR"
    elif "ttl" in name:
        task = "TTL"
    else:
        return None

    # R mode
    r_mode = "R1"
    if re.search(r'_r2\b', name) or re.search(r'_r2[_.]', name):
        r_mode = "R2"
    elif re.search(r'_r3\b', name) or re.search(r'_r3[_.]', name):
        r_mode = "R3"

    # instance idx
    m = re.search(r'(\d+)', name)
    inst_idx = int(m.group()) if m else 0

    return task, inst_idx, r_mode


def process_mab_file(f, gt):
    """处理单个 MAB 结果文件，返回 [(task, r_mode, correct, pred), ...]"""
    parsed = parse_mab_filename(f)
    if not parsed:
        return []
    task, inst_idx, r_default = parsed

    try:
        d = json.load(open(f))
    except Exception:
        return []

    results = d.get("results")
    if results is None:
        return []

    items = []
    task_gt = gt.get(task, {}).get(inst_idx, {})

    # 结构可能是 dict({R1,R2,R3: [...]}) 或 list([...])
    if isinstance(results, dict):
        for r_mode in ["R1", "R2", "R3"]:
            qas = results.get(r_mode, [])
            for q_idx, qa in enumerate(qas):
                pred = qa.get("answer", "")
                gold_list = task_gt.get(q_idx, [])
                if not gold_list:
                    continue
                # 根据 task 评估
                if task in ("AR", "TTL", "CR"):
                    correct = ar_correct(pred, gold_list)
                else:  # LR 跳过（需要 F1 judge）
                    continue
                items.append((task, r_mode, correct, pred))
    elif isinstance(results, list):
        for q_idx, qa in enumerate(results):
            pred = qa.get("answer", "")
            gold_list = task_gt.get(q_idx, [])
            if not gold_list:
                continue
            if task in ("AR", "TTL", "CR"):
                correct = ar_correct(pred, gold_list)
            else:
                continue
            items.append((task, r_default, correct, pred))

    return items


# ── 主流程 ───────────────────────────────────────────────

def analyze_mab():
    """分析 MAB 数据"""
    print("加载 MAB ground truth...")
    gt = load_mab_gt()
    print(f"  AR:{len(gt['AR'])}  CR:{len(gt['CR'])}  LR:{len(gt['LR'])}  TTL:{len(gt['TTL'])}")

    system_dirs = {
        "simpleMem": "out/simpleMemory_MAB/results",
        "mem0": "out/mem0",
        "mem0g": "out/mem0g",
        "HippoRAG": "out/hipporag",
        "A-MEM": "out/amem",
        "RAPTOR": "out/raptor",
        "memGPT": "results/memgpt",
        "MemOS": "out/memOS",
        "MIRIX": "out/mirix",
    }

    # 结果: {system: {task: {r_mode: counts}}}
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))

    for sys_name, dir_pat in system_dirs.items():
        full_dir = MAB_RESULTS_DIR / dir_pat
        if not os.path.exists(full_dir):
            continue
        files = glob.glob(str(full_dir / "**" / "*.json"), recursive=True)
        for f in files:
            items = process_mab_file(f, gt)
            for task, r_mode, correct, pred in items:
                cat = classify_failure(pred, correct)
                stats[sys_name][task][r_mode][cat] += 1
                stats[sys_name][task][r_mode]["total"] += 1

    return stats


def analyze_our_benches():
    """分析 memory-probe / StructMemEval / AMemGym"""
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))

    system_map = {
        "simple": "simpleMem",
        "mem0": "mem0",
        "hipporag": "HippoRAG",
        "raptor": "RAPTOR",
        "amem": "A-MEM",
    }

    for sys_key, sys_name in system_map.items():
        # memory-probe
        for r in ["r1", "r2", "r3"]:
            files = glob.glob(str(AGEMEM_ROOT / f"results_memory_probe_{sys_key}_{r}*.json"))
            for f in files:
                d = json.load(open(f))
                for res in d.get("results", []):
                    for qa in res.get("qa_results", []):
                        cat = classify_failure(qa.get("pred", ""), qa.get("correct", False))
                        stats[sys_name]["memory-probe"][r.upper()][cat] += 1
                        stats[sys_name]["memory-probe"][r.upper()]["total"] += 1

        # StructMemEval
        for r in ["r1", "r2", "r3"]:
            files = glob.glob(str(AGEMEM_ROOT / f"results_structmemeval_{sys_key}_{r}*.json"))
            for f in files:
                d = json.load(open(f))
                for res in d.get("results", []):
                    if res.get("skipped"):
                        continue
                    for qa in res.get("qa_results", []):
                        cat = classify_failure(qa.get("pred", ""), qa.get("correct", False))
                        stats[sys_name]["StructMemEval"][r.upper()][cat] += 1
                        stats[sys_name]["StructMemEval"][r.upper()]["total"] += 1

        # AMemGym (special — uses MCQ pred_idx)
        for r in ["r1", "r2", "r3"]:
            files = glob.glob(str(AGEMEM_ROOT / f"results_amemgym_{sys_key}_{r}*.json"))
            for f in files:
                d = json.load(open(f))
                for res in d.get("results", []):
                    for pr in res.get("period_results", []):
                        # AMemGym 只有 correct 统计，没有 pred 文本，无法做 W/R/U 分类
                        pass
                    # 用 total_correct / total_evals 作为正确率
                    c = res.get("total_correct", 0)
                    t = res.get("total_evals", 0)
                    stats[sys_name]["AMemGym"][r.upper()]["correct"] += c
                    stats[sys_name]["AMemGym"][r.upper()]["retrieval_failure"] += 0  # 无法区分
                    stats[sys_name]["AMemGym"][r.upper()]["util_failure"] += 0
                    stats[sys_name]["AMemGym"][r.upper()]["total"] += t

    return stats


def print_table(stats, title):
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")

    # 收集所有 bench 和 system
    benches = set()
    for sys in stats:
        benches.update(stats[sys].keys())

    for bench in sorted(benches):
        print(f"\n  [{bench}]")
        print(f"  {'System':12s} {'R':4s} {'Correct':>10s} {'Retr Fail':>12s} {'Util Fail':>12s} {'Total':>8s}")
        print("  " + "─" * 60)

        for sys in sorted(stats.keys()):
            if bench not in stats[sys]:
                continue
            for r in ["R1", "R2", "R3"]:
                if r not in stats[sys][bench]:
                    continue
                c = stats[sys][bench][r]
                total = c["total"]
                if total == 0:
                    continue
                correct = c["correct"]
                rf = c["retrieval_failure"]
                uf = c["util_failure"]
                print(f"  {sys:12s} {r:4s} "
                      f"{correct/total*100:>8.1f}% "
                      f"{rf/total*100:>10.1f}% "
                      f"{uf/total*100:>10.1f}% "
                      f"{total:>7d}")
            print()


def main():
    print("=" * 90)
    print("  统一 W/R vs U 分析 (所有系统 × 所有 benchmark)")
    print("=" * 90)

    our_stats = analyze_our_benches()
    print_table(our_stats, "Our 3 Benchmarks (memory-probe / StructMemEval / AMemGym)")

    mab_stats = analyze_mab()
    print_table(mab_stats, "MAB (AR / CR / TTL)")

    # 保存到 JSON
    def stats_to_dict(s):
        return {sys: {bench: {r: dict(counts) for r, counts in rmode.items()}
                      for bench, rmode in benches.items()}
                for sys, benches in s.items()}

    out = {
        "our_benches": stats_to_dict(our_stats),
        "mab": stats_to_dict(mab_stats),
    }
    with open("wru_analysis.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n结果已保存到 wru_analysis.json")


if __name__ == "__main__":
    main()
