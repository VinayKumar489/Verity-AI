import json

benchmark_path = 'data/evaluation/benchmark_dataset.jsonl'
schemes = {
    'PM-KISAN': ['BENCH-PMK-001', 'BENCH-PMK-002', 'BENCH-PMK-003', 'BENCH-PMK-004'],
    'Ayushman Bharat PM-JAY': ['BENCH-JAY-001', 'BENCH-JAY-002', 'BENCH-JAY-003', 'BENCH-JAY-004'],
    'PM Awas Yojana Urban': ['BENCH-PMA-001', 'BENCH-PMA-002', 'BENCH-PMA-003', 'BENCH-PMA-004'],
    'PM Ujjwala Yojana': ['BENCH-PMU-001', 'BENCH-PMU-002', 'BENCH-PMU-003', 'BENCH-PMU-004'],
    'National Scholarship Portal - CSSS': ['BENCH-CSS-001', 'BENCH-CSS-002', 'BENCH-CSS-003', 'BENCH-CSS-004']
}

all_selected_ids = []
for ids in schemes.values():
    all_selected_ids.extend(ids)

records = {}
with open(benchmark_path, 'r', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['case_id'] in all_selected_ids:
            records[r['case_id']] = r

print(f'Total selected: {len(records)}')
for sname, ids in schemes.items():
    print(f'\n=== {sname} ===')
    for cid in ids:
        r = records[cid]
        split = r.get('split')
        gold = r.get('expected_category')
        diff = r.get('difficulty')
        claim = r.get('claim_text')
        print(f'{cid} | Split: {split} | Gold: {gold} | Diff: {diff} | Claim: {claim[:75]}...')

