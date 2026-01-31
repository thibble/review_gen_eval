# Review Generation & Evaluation Framework

A framework for benchmarking prompt engineering strategies for LLM-based scientific peer review generation. Built for the paper *"Comparison of Different Prompt Engineering Approaches for Review Generation"* (TUM, Hot Topics in Machine Learning seminar).

## What This Does

1. Takes scientific papers from the [PeerRead](https://github.com/allenai/PeerRead) dataset (ICLR 2017)
2. Generates peer reviews using 12 different prompting strategies (zero-shot, few-shot, chain-of-thought, role-based, ICLR guidelines, and combinations)
3. Evaluates the generated reviews against human reviews using 8 metrics:
   - **Reference-based**: rating accuracy, exact match, decision accuracy, Pearson correlation, Elo (pairwise LLM judge), embedding similarity
   - **Reference-free**: absolute quality score (LLM judge)
4. Produces comparison charts and result tables

## Project Structure

```
configs/          YAML run configurations (model, strategies, metrics)
data/             PeerRead dataset loader and Pydantic schemas
inference/        12 prompt strategy implementations (strategy pattern)
evaluation/       Evaluators: rating alignment, LLM judge, embedding similarity, absolute quality
llm/              LLM client (OpenAI/Anthropic via LangChain), async parallel executor, tracing
output/           Result writer with resume support, matplotlib visualizations
scripts/          Utility scripts for charts, Elo recomputation, trace inspection
tests/            Pytest suite (unit + integration)
main.py           Entry point — runs the full pipeline
```

## Setup

```bash
pip install -r requirements.txt
```

Set API keys in `.env`:
```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

## Usage

```bash
# Full run with a config
python main.py --config configs/default.yaml

# Quick test (fewer papers, fewer strategies)
python main.py --config configs/quick_test.yaml

# Monitor a running experiment
python show_progress.py
```

Results go to `outputs/` with per-paper reviews, aggregated metrics, and figures.

## Key Design Choices

- **Provider-agnostic**: swap between OpenAI and Anthropic models via config
- **Resumable**: progress is saved per-review, so interrupted runs pick up where they left off
- **Parallel inference**: async execution with configurable rate limiting
- **Separate judge model**: uses a different model family for LLM-as-judge evaluation to reduce self-preference bias
- **Style transfer**: human reviews are rewritten to match LLM style before Elo comparison, isolating content from formatting effects

## Tech Stack

Python, LangChain, Pydantic, matplotlib, pandas, pytest
