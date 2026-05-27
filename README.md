# Agentic Search Eval

Feasibility study for evaluating how different LLMs perform on web-search-grounded question answering, across different prompting strategies.

## What it does

Given a set of questions with known answers, the pipeline:
1. **Runs** each question through 2 models × 3 prompt variants using an agentic search loop (Tavily)
2. **Judges** every answer automatically using a separate LLM judge
3. **Reports** accuracy, variance between models/prompts, and full failure analysis

## Architecture

```
questions.json
      ↓
  runner.py  — GPT-4 + Llama 3.3 70B × 3 prompt variants → raw_results.json
      ↓
  judge.py   — GPT-4o-mini judges each answer (correct / wrong) → judgements.json
      ↓
  report.py  — report.csv + report.html
```

## Models

| Role | Model | Provider |
|------|-------|----------|
| Tested | `gpt-4` | OpenAI |
| Tested | `Llama-3.3-70B-Instruct-Turbo` | Together.ai |
| Judge | `gpt-4o-mini` | OpenAI |
| Web search | Tavily | Tavily API |

## Prompt variants

| Variant | Description |
|---------|-------------|
| `zero_shot` | Simple instruction to use web search |
| `detailed` | Instructs model to identify info type and refine queries |
| `few_shot` | Includes a ReAct-style example (Thought → Search → Observation → Answer) |

## Output files

| File | Description |
|------|-------------|
| `raw_results.json` | All model answers + search steps |
| `judgements.json` | Same + judge verdict and reasoning |
| `report.csv` | One row per question, all model×variant columns side by side, empty `human_verdict` column |
| `report.html` | Accuracy table, high-variance questions, failure drill-down with full search chains |

## Usage

### One-time setup — download questions
```bash
python hotpotqa.py        # downloads HotpotQA validation split, saves questions.json
```

### Run full pipeline
```bash
caffeinate -i python main.py
```

`caffeinate` prevents macOS sleep during the run (screen lock is fine).

### Run steps individually
```bash
python runner.py          # → raw_results.json
python judge.py           # → judgements.json
python report.py          # → report.csv + report.html
```

## Required API keys (.env)

```
OPENAI_API_KEY=...
TOGETHER_API_KEY=...
TAVILY_API_KEY=...
```

## Dataset

Questions come from [HotpotQA](https://hotpotqa.github.io/) (distractor setting, validation split) — multi-hop reasoning questions that require chaining multiple search steps to answer. The dataset is downloaded once via `hotpotqa.py` and stored locally in `questions.json`.

## Current status

- [x] Pipeline end-to-end working
- [x] Runner: GPT-4 + Llama 3.3 70B, 3 prompt variants, Tavily search
- [x] Judge: GPT-4o-mini, binary verdict + reasoning
- [x] Report: CSV for human review, HTML with failure analysis and search chain comparison
- [ ] Full 30-question run not yet completed (in progress)
- [ ] Pattern analysis: characterizing which question types each model/prompt fails on
