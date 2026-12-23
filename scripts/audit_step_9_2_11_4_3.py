"""
scripts/audit_step_9_2_11_4_3.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Independent audit script for Step 9.2.11.4.2 A2 Scheme-Isolation Ablation.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scipy import stats
from verity.retrieval.retriever import EvidenceRetriever

BENCH_PATH = Path("data/evaluation/benchmark_dataset.jsonl")
A0_PATH = Path("data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_3_4_A0_current_temporal_enabled.jsonl")
A2_PATH = Path("data/evaluation/results/eval_dev_ollama_100case_step_9_2_11_4_2_A2_scheme_isolation.jsonl")
MANIFEST_PATH = Path("research/reports/step_9_2_11_4_2_A2_experiment_manifest.json")
PAIRED_PATH = Path("research/reports/step_9_2_11_4_2_A2_paired_comparison.json")
REPORT_PATH = Path("research/reports/step_9_2_11_4_2_A2_scheme_isolation_ablation.md")
CHUNKS_PATH = Path("data/vector_store/chunks.json")
SOURCES_PATH = Path("data/sources.csv")

CLASSES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    print("=" * 80)
    print("STEP 9.2.11.4.3: INDEPENDENT A2 ABLATION AUDIT")
    print("=" * 80)

    # 1. Artifact Integrity
    bench_hash = sha256_file(BENCH_PATH)
    a0_hash = sha256_file(A0_PATH)
    a2_hash = sha256_file(A2_PATH)
    manifest_hash = sha256_file(MANIFEST_PATH)
    paired_hash = sha256_file(PAIRED_PATH)

    print(f"Benchmark SHA-256: {bench_hash}")
    print(f"A0 SHA-256:        {a0_hash}")
    print(f"A2 SHA-256:        {a2_hash}")
    print(f"Manifest SHA-256:  {manifest_hash}")
    print(f"Paired SHA-256:    {paired_hash}")

    # Load benchmark
    with open(BENCH_PATH, "r", encoding="utf-8") as f:
        bench_cases = [json.loads(line) for line in f if line.strip()]
    dev_bench = [c for c in bench_cases if c.get("split") == "DEV"]
    test_bench = [c for c in bench_cases if c.get("split") == "TEST"]
    print(f"Total benchmark cases: {len(bench_cases)} (DEV: {len(dev_bench)}, TEST: {len(test_bench)})")

    dev_bench_by_id = {c["case_id"]: c for c in dev_bench}
    assert len(dev_bench_by_id) == 100, f"Expected 100 unique DEV cases, got {len(dev_bench_by_id)}"

    # Load A0 and A2
    with open(A0_PATH, "r", encoding="utf-8") as f:
        a0_records = [json.loads(line) for line in f if line.strip()]
    with open(A2_PATH, "r", encoding="utf-8") as f:
        a2_records = [json.loads(line) for line in f if line.strip()]

    print(f"A0 record count: {len(a0_records)}, A2 record count: {len(a2_records)}")

    # Check case IDs, splits, labels
    a0_by_id = {r["case_id"]: r for r in a0_records}
    a2_by_id = {r["case_id"]: r for r in a2_records}

    assert set(a0_by_id.keys()) == set(dev_bench_by_id.keys()), "A0 case IDs do not match benchmark DEV IDs"
    assert set(a2_by_id.keys()) == set(dev_bench_by_id.keys()), "A2 case IDs do not match benchmark DEV IDs"
    assert len(a0_records) == 100 and len(a2_records) == 100

    for cid in dev_bench_by_id:
        b_case = dev_bench_by_id[cid]
        r_a0 = a0_by_id[cid]
        r_a2 = a2_by_id[cid]
        assert r_a0.get("split") == "DEV", f"A0 case {cid} split != DEV"
        assert r_a2.get("split") == "DEV", f"A2 case {cid} split != DEV"
        assert r_a0.get("expected_category") == b_case.get("expected_category"), f"A0 label mismatch on {cid}"
        assert r_a2.get("expected_category") == b_case.get("expected_category"), f"A2 label mismatch on {cid}"
        assert r_a2.get("execution_status") == "SUCCESS", f"A2 execution status not SUCCESS on {cid}"

    print("Artifact integrity verified: 100 unique DEV cases, matching labels, zero TEST access, 100/100 SUCCESS.")

    # 2. Metric Reconstruction
    def calc_metrics(records):
        cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
        correct = 0
        total = len(records)
        for r in records:
            g = r["expected_category"]
            p = r["predicted_category"]
            cm[g][p] += 1
            if g == p:
                correct += 1

        acc = correct / total
        per_class = {}
        active_classes = []
        for c in CLASSES:
            tp = cm[c][c]
            pred_tot = sum(cm[g][c] for g in CLASSES)
            gold_tot = sum(cm[c][p] for p in CLASSES)
            prec = tp / pred_tot if pred_tot > 0 else 0.0
            rec = tp / gold_tot if gold_tot > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if gold_tot > 0:
                active_classes.append(c)
            per_class[c] = {"tp": tp, "pred": pred_tot, "gold": gold_tot, "prec": prec, "rec": rec, "f1": f1}

        macro_f1_active = sum(per_class[c]["f1"] for c in active_classes) / len(active_classes)
        macro_prec_active = sum(per_class[c]["prec"] for c in active_classes) / len(active_classes)
        macro_rec_active = sum(per_class[c]["rec"] for c in active_classes) / len(active_classes)
        balanced_acc = macro_rec_active
        macro_f1_all = sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES)

        weighted_prec = sum(per_class[c]["prec"] * per_class[c]["gold"] for c in CLASSES) / total
        weighted_rec = sum(per_class[c]["rec"] * per_class[c]["gold"] for c in CLASSES) / total
        weighted_f1 = sum(per_class[c]["f1"] * per_class[c]["gold"] for c in CLASSES) / total

        return {
            "correct": correct,
            "accuracy": acc,
            "balanced_accuracy": balanced_acc,
            "macro_precision_active": macro_prec_active,
            "macro_recall_active": macro_rec_active,
            "macro_f1_active": macro_f1_active,
            "macro_f1_all": macro_f1_all,
            "weighted_precision": weighted_prec,
            "weighted_recall": weighted_rec,
            "weighted_f1": weighted_f1,
            "per_class": per_class,
            "confusion_matrix": cm,
            "active_classes": active_classes,
        }

    m_a0 = calc_metrics(a0_records)
    m_a2 = calc_metrics(a2_records)

    print("\n--- RECONSTRUCTED METRICS ---")
    print(f"A0 Accuracy:          {m_a0['accuracy']:.4f}")
    print(f"A2 Accuracy:          {m_a2['accuracy']:.4f}")
    print(f"A0 Balanced Accuracy: {m_a0['balanced_accuracy']:.4f}")
    print(f"A2 Balanced Accuracy: {m_a2['balanced_accuracy']:.4f}")
    print(f"A0 Active Macro F1:   {m_a0['macro_f1_active']:.4f}")
    print(f"A2 Active Macro F1:   {m_a2['macro_f1_active']:.4f}")
    print(f"A0 All-Class Macro F1:{m_a0['macro_f1_all']:.4f}")
    print(f"A2 All-Class Macro F1:{m_a2['macro_f1_all']:.4f}")
    print(f"A0 Weighted F1:       {m_a0['weighted_f1']:.4f}")
    print(f"A2 Weighted F1:       {m_a2['weighted_f1']:.4f}")
    print(f"A0 Supported Prec:    {m_a0['per_class']['SUPPORTED']['prec']:.4f}")
    print(f"A2 Supported Prec:    {m_a2['per_class']['SUPPORTED']['prec']:.4f}")
    print(f"A0 Contradicted Rec:  {m_a0['per_class']['CONTRADICTED']['rec']:.4f}")
    print(f"A2 Contradicted Rec:  {m_a2['per_class']['CONTRADICTED']['rec']:.4f}")

    # Per-scheme accuracy
    from verity.retrieval.retriever import EvidenceRetriever
    schemes = ["PM-KISAN", "PM-JAY", "PMAY-U", "PMUY", "CSSS"]
    def scheme_acc(records):
        res = {s: {"tot": 0, "corr": 0} for s in schemes}
        for r in records:
            raw_s = r.get("scheme", "")
            matched = None
            for s in schemes:
                if EvidenceRetriever._is_same_scheme(raw_s, s):
                    matched = s
                    break
            if matched:
                res[matched]["tot"] += 1
                if r["predicted_category"] == r["expected_category"]:
                    res[matched]["corr"] += 1
        return res

    s_a0 = scheme_acc(a0_records)
    s_a2 = scheme_acc(a2_records)
    print("\n--- PER-SCHEME ACCURACY ---")
    for s in schemes:
        c0, t0 = s_a0[s]["corr"], s_a0[s]["tot"]
        c2, t2 = s_a2[s]["corr"], s_a2[s]["tot"]
        print(f"{s:<10}: A0={c0}/{t0} ({c0/t0*100:.1f}%) | A2={c2}/{t2} ({c2/t2*100:.1f}%) | Diff={(c2-c0)/t0*100:+.1f}%")

    # 3. Paired Contingency & McNemar
    a, b, c, d = 0, 0, 0, 0
    regressions = []
    rescues = []
    for cid in dev_bench_by_id:
        r0 = a0_by_id[cid]
        r2 = a2_by_id[cid]
        gold = r0["expected_category"]
        p0 = r0["predicted_category"]
        p2 = r2["predicted_category"]
        corr0 = (p0 == gold)
        corr2 = (p2 == gold)
        if corr0 and corr2:
            a += 1
        elif corr0 and not corr2:
            b += 1
            regressions.append((cid, r0["scheme"], gold, p0, p2))
        elif not corr0 and corr2:
            c += 1
            rescues.append((cid, r0["scheme"], gold, p0, p2))
        else:
            d += 1

    print(f"\nContingency Table: a={a}, b={b}, c={c}, d={d}")
    assert a == 53, f"Expected a=53, got {a}"
    assert b == 8, f"Expected b=8, got {b}"
    assert c == 2, f"Expected c=2, got {c}"
    assert d == 37, f"Expected d=37, got {d}"

    mcnemar_chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_chi2 = 1.0 - stats.chi2.cdf(mcnemar_chi2, df=1)
    binom_p = stats.binomtest(k=b, n=b+c, p=0.5, alternative="two-sided").pvalue
    print(f"McNemar chi2 (continuity-corrected): {mcnemar_chi2:.4f}, p = {p_chi2:.6f}")
    print(f"Exact Binomial two-sided p-value:    {binom_p:.6f}")

    # Newcombe paired CI
    n = 100
    p1 = (a + b) / n
    p2 = (a + c) / n
    delta = p2 - p1
    z = 1.959963984540054
    l1 = (2 * n * p1 + z * z - z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    u1 = (2 * n * p1 + z * z + z * math.sqrt(z * z + 4 * n * p1 * (1 - p1))) / (2 * (n + z * z))
    l2 = (2 * n * p2 + z * z - z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))
    u2 = (2 * n * p2 + z * z + z * math.sqrt(z * z + 4 * n * p2 * (1 - p2))) / (2 * (n + z * z))
    denom = math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    phi = (a * d - b * c) / (n * n * denom) if denom > 0 else 0.0
    ci_lower = delta - math.sqrt((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2)
    ci_upper = delta + math.sqrt((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2)
    print(f"95% Paired CI for Delta Acc ({delta:.4f}): [{ci_lower:.4f}, {ci_upper:.4f}]")

    # 4. False-conflict audit
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks_raw = json.load(f)
    chunk_map = {c["chunk_id"]: c for c in chunks_raw["chunks"]}

    conflicts = [r for r in a2_records if r["predicted_category"] == "CONFLICTING_EVIDENCE"]
    print(f"\nTotal CONFLICTING_EVIDENCE in A2: {len(conflicts)}")
    conflict_audit = []
    for r in conflicts:
        cid = r["case_id"]
        gold = r["expected_category"]
        p0 = a0_by_id[cid]["predicted_category"]
        ret_ev = r.get("retrieved_evidence_ids", [])
        chunk_ids = [eid.split("-")[-1] for eid in ret_ev]
        tgt_s = r.get("scheme")
        
        same_s_chunks = []
        cross_s_chunks = []
        for chk_id in chunk_ids:
            chk_meta = chunk_map.get(chk_id, {}).get("metadata", {})
            chk_scheme = chk_meta.get("scheme")
            src_id = chk_meta.get("source_id")
            if EvidenceRetriever._is_same_scheme(chk_scheme, tgt_s):
                same_s_chunks.append((chk_id, chk_scheme, src_id))
            else:
                cross_s_chunks.append((chk_id, chk_scheme, src_id))

        mod_sig = r.get("module_signals") or {}
        reasons = r.get("decision_reasons") or []
        conflict_audit.append({
            "case_id": cid,
            "target_scheme": tgt_s,
            "gold_label": gold,
            "a0_pred": p0,
            "a2_pred": "CONFLICTING_EVIDENCE",
            "same_scheme_count": len(same_s_chunks),
            "cross_scheme_count": len(cross_s_chunks),
            "same_scheme_chunks": same_s_chunks,
            "cross_scheme_chunks": cross_s_chunks,
            "reasons": reasons,
            "module_signals": mod_sig,
        })
        print(f"Conflict Case {cid} ({tgt_s}): Gold={gold}, A0={p0} | Same={len(same_s_chunks)}, Cross={len(cross_s_chunks)}")
        for chk in cross_s_chunks:
            print(f"   Cross: {chk[0][:10]} | Scheme: {chk[1]} | Source: {chk[2]}")

    # 5. Cross-Scheme Penetration Audit
    tot_pen_cases = 0
    tot_pen_chunks = 0
    pen_by_scheme = {s: {"cases": 0, "pen_cases": 0, "pen_chunks": 0} for s in schemes}

    for r in a2_records:
        cid = r["case_id"]
        tgt_s = r.get("scheme", "")
        matched_s = None
        for s in schemes:
            if EvidenceRetriever._is_same_scheme(tgt_s, s):
                matched_s = s
                break
        if matched_s:
            pen_by_scheme[matched_s]["cases"] += 1

        chunk_ids = [eid.split("-")[-1] for eid in r.get("retrieved_evidence_ids", [])]
        cross = []
        for chk_id in chunk_ids:
            chk_scheme = chunk_map.get(chk_id, {}).get("metadata", {}).get("scheme")
            if not EvidenceRetriever._is_same_scheme(chk_scheme, tgt_s):
                cross.append(chk_id)
        if cross:
            tot_pen_cases += 1
            tot_pen_chunks += len(cross)
            if matched_s:
                pen_by_scheme[matched_s]["pen_cases"] += 1
                pen_by_scheme[matched_s]["pen_chunks"] += len(cross)

    print(f"\nCross-Scheme Penetration: {tot_pen_cases}/100 cases ({tot_pen_cases}%), {tot_pen_chunks} chunks")
    for s in schemes:
        d_s = pen_by_scheme[s]
        print(f"  {s:<10}: {d_s['pen_cases']}/{d_s['cases']} cases ({d_s['pen_cases']/d_s['cases']*100:.1f}%), {d_s['pen_chunks']} chunks")

    # 6. Latency & Token Telemetry Audit
    lat_a0 = [r["processing_time_ms"] for r in a0_records if r.get("processing_time_ms")]
    lat_a2 = [r["processing_time_ms"] for r in a2_records if r.get("processing_time_ms")]
    lat_a0.sort()
    lat_a2.sort()

    mean_lat_a0 = sum(lat_a0) / len(lat_a0)
    median_lat_a0 = lat_a0[len(lat_a0)//2]
    mean_lat_a2 = sum(lat_a2) / len(lat_a2)
    median_lat_a2 = lat_a2[len(lat_a2)//2]

    in_tok_a0 = sum(r.get("input_tokens", 0) for r in a0_records)
    out_tok_a0 = sum(r.get("output_tokens", 0) for r in a0_records)
    tot_tok_a0 = sum(r.get("total_tokens", 0) for r in a0_records)

    in_tok_a2 = sum(r.get("input_tokens", 0) for r in a2_records)
    out_tok_a2 = sum(r.get("output_tokens", 0) for r in a2_records)
    tot_tok_a2 = sum(r.get("total_tokens", 0) for r in a2_records)

    print("\n--- LATENCY & TOKENS ---")
    print(f"Latency A0: Mean={mean_lat_a0:.2f} ms ({mean_lat_a0/1000:.2f}s), Median={median_lat_a0:.2f} ms ({median_lat_a0/1000:.2f}s)")
    print(f"Latency A2: Mean={mean_lat_a2:.2f} ms ({mean_lat_a2/1000:.2f}s), Median={median_lat_a2:.2f} ms ({median_lat_a2/1000:.2f}s)")
    print(f"Tokens A0: Input={in_tok_a0}, Output={out_tok_a0}, Total={tot_tok_a0}")
    print(f"Tokens A2: Input={in_tok_a2}, Output={out_tok_a2}, Total={tot_tok_a2}")

    audit_results = {
        "hashes": {
            "benchmark_dataset_sha256": bench_hash,
            "a0_prediction_sha256": a0_hash,
            "a2_prediction_sha256": a2_hash,
            "manifest_sha256": manifest_hash,
            "paired_sha256": paired_hash,
        },
        "metrics_a0": m_a0,
        "metrics_a2": m_a2,
        "scheme_acc_a0": s_a0,
        "scheme_acc_a2": s_a2,
        "contingency": {"a": a, "b": b, "c": c, "d": d},
        "mcnemar": {
            "chi2": mcnemar_chi2,
            "p_chi2": p_chi2,
            "exact_p": binom_p,
            "ci_95": [ci_lower, ci_upper],
        },
        "conflicts": conflict_audit,
        "penetration": {
            "total_cases": tot_pen_cases,
            "total_chunks": tot_pen_chunks,
            "by_scheme": pen_by_scheme,
        },
        "telemetry": {
            "latency": {
                "a0": {"mean": mean_lat_a0, "median": median_lat_a0},
                "a2": {"mean": mean_lat_a2, "median": median_lat_a2},
            },
            "tokens": {
                "a0": {"input": in_tok_a0, "output": out_tok_a0, "total": tot_tok_a0},
                "a2": {"input": in_tok_a2, "output": out_tok_a2, "total": tot_tok_a2},
            },
        },
    }

    with open("research/reports/step_9_2_11_4_3_audit_reconstruction.json", "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2, default=str)
    print("\nAudit reconstruction saved to research/reports/step_9_2_11_4_3_audit_reconstruction.json")

if __name__ == "__main__":
    main()
