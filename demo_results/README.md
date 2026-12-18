# SAMPLE DATA (`demo_results/`)

> **SAMPLE DATA — NOT A REAL EVALUATION RUN**
>
> All files in `demo_results/` contain synthetic placeholder outputs created so
> you can preview the EvalKit Streamlit dashboard before running live model
> evaluations. No API keys, live LLM calls, or private data are included.

## Files

- `sample_qa.jsonl` — Sample QA outputs for `gemini-flash` and `groq-llama` across `qa_direct` and `qa_step_by_step` prompts against `data/sample_qa.jsonl` (includes pre-recorded token usage, latency, and synthetic judge accuracy verdicts).
- `hallucination.jsonl` — Sample claim-verification and abstention outputs against `data/hallucination.jsonl` (`h1`–`h3` answerable, `h4`–`h5` unanswerable).
- `consistency.jsonl` — Sample repeated-sampling self-consistency and paraphrase-consistency outputs.
- `human_labels.jsonl` — Synthetic human vs. judge pairwise preference labels (`"synthetic": true`).
- `judge_bias.json` — Synthetic position-bias and verbosity-bias check results.

## Using real results

When you run `evalkit run --config experiments/example.yaml` locally, outputs are
written to `results/`. The dashboard checks `results/` first and falls back to
`demo_results/` when `results/` has no evaluation files.
