import json

f_base = 'data/evaluation/results/eval_dev_ollama_20case_baseline_top5.jsonl'
f_opt = 'data/evaluation/results/eval_dev_ollama_20case_opt_top3.jsonl'

r_b = json.loads(open(f_base).readline())
r_o = json.loads(open(f_opt).readline())

print("Keys in baseline record:")
print(list(r_b.keys()))

print("\nAny token keys in record?")
for k in r_b.keys():
    if 'token' in k.lower():
        print("  Found:", k)

# Check module signals
print("\nModule signals keys:", list(r_b.get('module_signals', {}).keys()))

# Check Ollama client implementation
with open('verity/llm/ollama_client.py', 'r', encoding='utf-8') as f:
    text = f.read()

print("\nDoes OllamaClient track prompt_tokens, eval_count, or token counts?")
for term in ['prompt_eval_count', 'eval_count', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'usage']:
    if term in text:
        print(f"  Found '{term}' in ollama_client.py")
    else:
        print(f"  '{term}' NOT in ollama_client.py")

