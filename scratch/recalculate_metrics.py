import json
from collections import defaultdict, Counter

CANONICAL_CATEGORIES = [
    "SUPPORTED",
    "CONTRADICTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "CONFLICTING_EVIDENCE",
    "TEMPORALLY_UNDETERMINED",
]

f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

def analyze_raw(path, name):
    recs = [json.loads(line) for line in open(path, 'r', encoding='utf-8') if line.strip()]
    total_selected = len(recs)
    success_recs = [r for r in recs if r.get('execution_status') == 'SUCCESS']
    completed_count = len(success_recs)
    timeout_count = sum(1 for r in recs if r.get('execution_status') == 'TIMEOUT')
    other_fail_count = total_selected - (completed_count + timeout_count)
    
    completion_rate = completed_count / total_selected
    timeout_rate = timeout_count / total_selected
    
    # Classification metrics on completed cases
    y_true = [r['expected_category'] for r in success_recs]
    y_pred = [r['predicted_category'] for r in success_recs]
    
    # Confusion matrix
    # rows: true, cols: pred
    cat_to_idx = {c: i for i, c in enumerate(CANONICAL_CATEGORIES)}
    cm = [[0]*6 for _ in range(6)]
    for yt, yp in zip(y_true, y_pred):
        cm[cat_to_idx[yt]][cat_to_idx[yp]] += 1
        
    # Accuracy on completed
    correct_count = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy_completed = (correct_count / completed_count) if completed_count > 0 else 0.0
    coverage_adjusted_yield = correct_count / total_selected  # selective accuracy
    
    # Per-class metrics
    per_class = {}
    precisions = []
    recalls = []
    f1s = []
    supports = []
    
    # Active classes for balanced accuracy
    active_recalls = []
    
    for idx, cat in enumerate(CANONICAL_CATEGORIES):
        tp = cm[idx][idx]
        fp = sum(cm[r][idx] for r in range(6) if r != idx)
        fn = sum(cm[idx][c] for c in range(6) if c != idx)
        supp = sum(cm[idx])
        
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        
        per_class[cat] = {
            'support': supp,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': prec,
            'recall': rec,
            'f1': f1,
        }
        
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(supp)
        if supp > 0:
            active_recalls.append(rec)
            
    # Macro metrics across all 6 classes
    macro_precision = sum(precisions) / 6.0
    macro_recall = sum(recalls) / 6.0
    macro_f1 = sum(f1s) / 6.0
    
    # Macro metrics across active classes (support > 0)
    active_classes = [c for c in CANONICAL_CATEGORIES if per_class[c]['support'] > 0]
    active_macro_prec = sum(per_class[c]['precision'] for c in active_classes) / len(active_classes) if active_classes else 0.0
    active_macro_rec = sum(per_class[c]['recall'] for c in active_classes) / len(active_classes) if active_classes else 0.0
    active_macro_f1 = sum(per_class[c]['f1'] for c in active_classes) / len(active_classes) if active_classes else 0.0
    
    # Balanced accuracy: unweighted mean of recall across active classes with support > 0
    balanced_acc = sum(active_recalls) / len(active_recalls) if active_recalls else 0.0
    
    # Weighted metrics
    total_supp = sum(supports)
    weighted_prec = sum(p * s for p, s in zip(precisions, supports)) / total_supp if total_supp > 0 else 0.0
    weighted_rec = sum(r * s for r, s in zip(recalls, supports)) / total_supp if total_supp > 0 else 0.0
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / total_supp if total_supp > 0 else 0.0
    
    # Per-scheme metrics
    scheme_data = defaultdict(list)
    for r in recs:
        scheme_data[r['scheme']].append(r)
        
    scheme_metrics = {}
    for s, s_recs in sorted(scheme_data.items()):
        s_total = len(s_recs)
        s_succ = [r for r in s_recs if r.get('execution_status') == 'SUCCESS']
        s_comp = len(s_succ)
        s_corr = sum(1 for r in s_succ if r.get('predicted_category') == r.get('expected_category'))
        s_acc_comp = (s_corr / s_comp) if s_comp > 0 else 0.0
        s_acc_sel = s_corr / s_total
        s_lats = [r.get('processing_time_ms', 0) for r in s_recs if r.get('processing_time_ms')]
        s_mean_lat = (sum(s_lats) / len(s_lats) / 1000.0) if s_lats else 0.0
        scheme_metrics[s] = {
            'total': s_total,
            'completed': s_comp,
            'completion_rate': s_comp / s_total,
            'correct': s_corr,
            'accuracy_completed': s_acc_comp,
            'coverage_adjusted_yield': s_acc_sel,
            'mean_latency_s': s_mean_lat,
        }
        
    return {
        'name': name,
        'total_selected': total_selected,
        'completed_count': completed_count,
        'completion_rate': completion_rate,
        'timeout_count': timeout_count,
        'timeout_rate': timeout_rate,
        'other_fail_count': other_fail_count,
        'correct_count': correct_count,
        'accuracy_completed': accuracy_completed,
        'coverage_adjusted_yield': coverage_adjusted_yield,
        'balanced_accuracy': balanced_acc,
        'macro_precision_6class': macro_precision,
        'macro_recall_6class': macro_recall,
        'macro_f1_6class': macro_f1,
        'macro_precision_active': active_macro_prec,
        'macro_recall_active': active_macro_rec,
        'macro_f1_active': active_macro_f1,
        'weighted_precision': weighted_prec,
        'weighted_recall': weighted_rec,
        'weighted_f1': weighted_f1,
        'per_class': per_class,
        'confusion_matrix': cm,
        'scheme_metrics': scheme_metrics,
        'y_true': y_true,
        'y_pred': y_pred,
    }

base_res = analyze_raw(f_base, "Configuration A: Baseline Top-5 Full")
opt_res = analyze_raw(f_opt, "Configuration B: Optimized Top-3 Compact")

print(json.dumps({'baseline': {k: v for k, v in base_res.items() if k not in ('y_true', 'y_pred')},
                  'optimized': {k: v for k, v in opt_res.items() if k not in ('y_true', 'y_pred')}}, indent=2))
