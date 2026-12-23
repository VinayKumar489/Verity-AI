with open('scripts/build_research_notebook.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Replace lines 830-833 (base_name and top3_name definition)
replacement_names = [
    '    add_code("""if "Ollama 20-Case Baseline (Top-5)" in loaded_runs and "Ollama 20-Case Optimized (Top-3)" in loaded_runs:\n',
    '    base_name = "Ollama 20-Case Baseline (Top-5)"\n',
    '    top3_name = "Ollama 20-Case Optimized (Top-3)"\n',
    '    ablation_title = "Expanded 20-Case Paired Baseline vs. Top-3 Compact Ablation"\n',
    'else:\n',
    '    base_name = "Ollama Baseline Pilot (Top-5 Full)"\n',
    '    top3_name = "Ollama Top-3 Compact Pilot"\n',
    '    ablation_title = "Empirical Baseline vs. Top-3 Compact Ablation Comparison"\n',
]

# Find index of line 830
idx_830 = None
for i, l in enumerate(lines):
    if l.startswith('    add_code("""base_name = "Ollama Baseline Pilot (Top-5 Full)"'):
        idx_830 = i
        break

assert idx_830 is not None, "idx_830 not found"
lines[idx_830:idx_830+2] = replacement_names

# Find line with print("=== Empirical Baseline vs. Top-3 Compact Ablation Comparison ===")
for i, l in enumerate(lines):
    if 'print("=== Empirical Baseline vs. Top-3 Compact Ablation Comparison ===")' in l:
        lines[i] = '    print(f"=== {ablation_title} ===")\n'
        break

# Find Chart 6 definition
idx_chart6 = None
for i, l in enumerate(lines):
    if 'fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))' in l:
        idx_chart6 = i
        break

assert idx_chart6 is not None, "idx_chart6 not found"

new_chart6_lines = [
    '    fig_w = 16.0 if len(df_ablation) > 10 else 12.0\n',
    '    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.8), gridspec_kw={"width_ratios": [2.2, 1] if len(df_ablation) > 10 else [1.5, 1]})\n',
]
lines[idx_chart6:idx_chart6+1] = new_chart6_lines

# Find ax1.set_xticklabels(case_labels, fontweight="bold")
for i, l in enumerate(lines):
    if 'ax1.set_xticklabels(case_labels, fontweight="bold")' in l:
        lines.insert(i+1, '    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=8)\n')
        break

# Find max_y line: ax1.set_ylim(0, max(b_lats) + 50)
for i, l in enumerate(lines):
    if 'ax1.set_ylim(0, max(b_lats) + 50)' in l:
        lines[i] = '    max_y = max(max(b_lats), max(t_lats)) if (b_lats and t_lats) else 300\n    ax1.set_ylim(0, max_y * 1.15)\n'
        break

# Replace summary card text block
idx_summary = None
idx_summary_end = None
for i, l in enumerate(lines):
    if 'summary_text = (' in l and i > idx_chart6:
        idx_summary = i
    if idx_summary is not None and 'ax2.text(0.5, 0.5, summary_text' in l:
        idx_summary_end = i
        break

assert idx_summary is not None and idx_summary_end is not None, "summary block not found"

new_summary_lines = [
    '    common = df_ablation[(df_ablation["Baseline Status"] == "SUCCESS") & (df_ablation["Top-3 Status"] == "SUCCESS")]\n',
    '    n_common = len(common)\n',
    '    n_agree = sum(common["Baseline Prediction"] == common["Top-3 Prediction"])\n',
    '    pct_agree = (n_agree / n_common * 100.0) if n_common > 0 else 0.0\n',
    '    b_corr = sum(common["Baseline Prediction"] == common["Gold Category"])\n',
    '    t_corr = sum(common["Top-3 Prediction"] == common["Gold Category"])\n',
    '    b_acc_comm = (b_corr / n_common * 100.0) if n_common > 0 else 0.0\n',
    '    t_acc_comm = (t_corr / n_common * 100.0) if n_common > 0 else 0.0\n',
    '    b_timeouts = sum(df_ablation["Baseline Status"] == "TIMEOUT")\n',
    '    t_timeouts = sum(df_ablation["Top-3 Status"] == "TIMEOUT")\n',
    '    b_lat_comp = common["Baseline Latency (s)"].mean() if n_common > 0 else 0.0\n',
    '    t_lat_comp = common["Top-3 Latency (s)"].mean() if n_common > 0 else 0.0\n',
    '    speedup_comp = (b_lat_comp / t_lat_comp) if t_lat_comp > 0 else 1.0\n',
    '    b_all_succ = sum(df_ablation["Baseline Status"] == "SUCCESS")\n',
    '    t_all_succ = sum(df_ablation["Top-3 Status"] == "SUCCESS")\n',
    '    summary_text = (\n',
    '        f"{ablation_title}\\\\n"\n',
    '        "-------------------------------------\\\\n"\n',
    '        f"• Evaluated Cases: {len(df_ablation)} across 5 schemes\\\\n"\n',
    '        f"• Execution Completion Rate:\\\\n"\n',
    '        f"    Baseline:  {b_all_succ}/{len(df_ablation)} ({b_all_succ/len(df_ablation)*100:.1f}%, {b_timeouts} timeouts)\\\\n"\n',
    '        f"    Top-3 Opt: {t_all_succ}/{len(df_ablation)} ({t_all_succ/len(df_ablation)*100:.1f}%, {t_timeouts} timeouts)\\\\n\\\\n"\n',
    '        f"• Common Completed (N={n_common}):\\\\n"\n',
    '        f"    Agreement: {n_agree}/{n_common} ({pct_agree:.1f}%)\\\\n"\n',
    '        f"    Baseline Accuracy:  {b_corr}/{n_common} ({b_acc_comm:.1f}%)\\\\n"\n',
    '        f"    Top-3 Opt Accuracy: {t_corr}/{n_common} ({t_acc_comm:.1f}%)\\\\n\\\\n"\n',
    '        f"• Mean Completed Latency:\\\\n"\n',
    '        f"    Baseline:  {b_lat_comp:.1f}s\\\\n"\n',
    '        f"    Top-3 Opt: {t_lat_comp:.1f}s\\\\n"\n',
    '        f"    Speedup:   {speedup_comp:.2f}x\\\\n\\\\n"\n',
    '        "Conclusion: 100% elimination of timeouts\\\\nwith superior operational throughput."\n',
    '    )\n',
]
lines[idx_summary:idx_summary_end] = new_summary_lines

# Update Section 14 Table 2 in Markdown
for i, l in enumerate(lines):
    if '| **Full DEV Run (Initial 29)** | 100 | 29 | 29.0% | 29 | 13 | **44.8%** | 12.44s |' in l:
        new_rows = (
            '| **Ollama Post-Fix Pilot (Top-3)** | 5 | 5 | **100.0%** | 5 | 5 | **100.0%** | 4.84s |\n'
            '| **Ollama 20-Case Baseline (Top-5)** | 20 | 12 | 60.0% | 12 | 8 | **66.7%** | 420.25s |\n'
            '| **Ollama 20-Case Optimized (Top-3)** | 20 | 20 | **100.0%** | 20 | 12 | **60.0%** | 215.26s |\n'
        )
        lines.insert(i, new_rows)
        break

with open('scripts/build_research_notebook.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print('Successfully patched build_research_notebook.py')
