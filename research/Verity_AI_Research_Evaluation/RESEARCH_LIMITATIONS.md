# Research Limitations

1. Small sample size (`N=100` DEV, `N=100` TEST) with sparse minority classes (`CONFLICTING_EVIDENCE`=5, `TEMPORALLY_UNDETERMINED`=4).
2. DEV (4 gold classes) vs TEST (6 gold classes) asymmetry.
3. Timeout difference (`240s` historical DEV vs `480s` TEST).
4. CPU-only `qwen3:4b` inference; 7B/8B scaling untested due to `15.68 GB` RAM constraint.
5. Absence of independent chunk-level retrieval relevance annotations.
