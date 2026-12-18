# EvalKit

EvalKit checks the answers of large language models for accuracy, hallucination, and consistency, then shows the results in one report. You can send the same questions to several models and prompt styles through any OpenAI-compatible API, and every model call is cached on disk so reruns cost no new requests. The framework scores answers with exact match, token F1, or an LLM judge, checks each claim against a reference text, and tests if a model gives the same answer across repeated samples and paraphrased questions. It also compares judge labels with your own labels through Cohen's kappa, checks the judge for position and verbosity bias, and uses bootstrap confidence intervals to say if two models really differ. One command turns the saved results into a Markdown report with tables, charts, costs, and the worst outputs.

## Architecture

```mermaid
flowchart LR
    A[evalkit.yaml + .env] --> B[config.py]
    B --> C[runner.py]
    D[data/*.jsonl] --> C
    E[prompts/*.txt] --> C
    C --> F[clients: OpenAI-compatible client]
    F --> G[(disk cache)]
    F --> H[daily budget + retry]
    F --> I[LLM endpoints]
    C --> J[results/*.jsonl]
    J --> K[stats.py: bootstrap CI + paired test]
    J --> L[scorers: accuracy, hallucination, consistency]
    M[data/human_labels.jsonl] --> N[calibration.py: kappa + bias checks]
    K --> O[report.py]
    L --> O
    N --> O
    O --> P[results/report.md + charts/*.png]
```

## Quick start

Run these 4 commands from the `evalkit/` folder.

```bash
cp .env.example .env        # add GEMINI_API_KEY and GROQ_API_KEY
python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
evalkit run --config experiments/example.yaml
evalkit report
```

`run` writes `results/sample_qa.jsonl`. `report` writes `results/report.md` and charts in `results/charts/`.
Each command prints the file it saved.

## Results

| Model | Prompt | Mean score | 95% CI | Est. cost (USD) | Mean latency (ms) |
|---|---|---:|---:|---:|---:|
| _model name_ | _prompt name_ | _score_ | _[low, high]_ | _cost_ | _latency_ |

Replace this table with the numbers from your latest `results/report.md`.

## What went wrong and how I fixed it

Use this template for each problem you met.

### Problem: _short title_

- **What happened:** _what you saw and where you saw it._
- **Why it happened:** _the cause you found._
- **How I fixed it:** _the change you made and the file or commit._
- **How I checked it:** _the test, command, or output that showed the fix._

### Problem: _short title_

- **What happened:**
- **Why it happened:**
- **How I fixed it:**
- **How I checked it:**

## Limitations

USER MUST FILL: write your own paragraph below for your real run report. Keep the facts, remove the blanks.

> This evaluation uses _N_ items per model. _State if differences are statistically significant._ The judge agrees with my labels at Cohen's kappa _value_. _State any small samples or weak judge agreement._ Results only cover _the data and prompts in this run_, so _state what the results cannot show_.

Project limitations:

- Model scoring needs API keys. No real model call runs without `.env`.
- The report scores outputs with token F1 against the reference answer. It does not run the LLM judge or the hallucination scorer in the report.
- Cost starts at 0.0000 until you set `input_cost_per_1m` and `output_cost_per_1m` in `evalkit.yaml`.
- Latency is the time around one cached or live call. Cached calls make the mean latency lower.
- CIs and kappa need many samples to be useful. With small sets the intervals are wide.
- The config loader reads only a small part of YAML. It does not support anchors or lists of mappings.
- The judge model must differ from each model under test. `enforce_judge_independence` raises an error when they match, unless `allow_same_judge: true` is set.
- The project handles one question and one answer per sample. It does not test multi-turn chat.
- `report` requires `results/sample_qa.jsonl`. Run an experiment before you build a report.

## Future work

- Force a different judge model for each model under test and warn when they match.
- Run the accuracy judge, hallucination scorer, and consistency scorer from the experiment config and save their scores with each result.
- Add more YAML support or use a real parser.
- Let the report show scores by prompt and by category with confidence intervals.
- Add more human labels and run the position and verbosity bias checks from the report command.
- Try more model providers and add a price table for common models.
