# eval-starter

Offline, reproducible Python starter pipeline for normalizing CSV/JSON records, catching schema/date errors early, gating low-confidence rows for human review, and emitting audit summaries.

## Pipeline
`raw input` -> `schema/validation checks` -> `deterministic cleaning` -> `LLM/classifier pass` -> `confidence/error log` -> `human-review queue`

## Run
```bash
python3 clean_and_eval.py