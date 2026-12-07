# BlindSpot Drafting (BSD)

Code for **BlindSpot Drafting: Agreement-Gated Small Drafters that Correct Retrieval-Augmented Readers, and When They Help** (manuscript under review).

A distilled 3B *drafter* writes several short answers to a multi-hop question, each from a different subset of the retrieved evidence. The 7B–14B RAG *reader* then picks among its own answer and the drafts with one multiple-choice chain-of-thought (MC-CoT) call. An **agreement gate** decides whether that pick may overrule the reader: with the frozen global rule (k, j) = (1, 0), a non-abstaining reader is overruled only if at least one draft supports the pick and no draft agrees with the reader. We also study *when* drafting helps (blind-spot rescue and echo rates), cross-family and pooled drafters, and equal-compute baselines (self-consistency, self-drafting, and SC + BSD).

## Layout

| Path | Contents |
|---|---|
| `specpath/` | Core library: indexing (entity graph + embeddings), path retrieval, evidence grouping, drafting, LLM wrapper (vLLM), metrics |
| `scripts/` | Experiment and analysis scripts (drafter distillation, MC-CoT selection, gate exploration, equal-compute baselines, analyses) |
| `jobs/` | The exact job scripts run in our experiments, in order (`queue.sh` runs `jobs/NN_*.sh` one at a time) |
| `configs/` | Tuned retrieval/drafting configurations |
| `queue.sh` | Unattended job queue (create `jobs/STOP` to stop after the current job) |

## Setup

Tested on WSL2 Ubuntu 24.04, Python 3.12, one 20 GB GPU (RTX 4000 Ada).

```bash
python3 -m venv ~/venvs/specpath && source ~/venvs/specpath/bin/activate
pip install -r requirements.txt
```

All models are open and ungated on the Hugging Face Hub (Qwen2.5-3B/7B/14B-AWQ, Mistral-7B-Instruct-v0.3, OLMo-3-7B-Instruct, Falcon3-7B-Instruct, Granite-4.2-8B, SmolLM3-3B). Datasets: 2WikiMultiHopQA, MuSiQue (answerable) and HotpotQA distractor, from the HippoRAG release (see `setup_downloads.sh`).

## Reproducing the main results

1. **Index and reader-only baselines**: `bash run.sh <dataset> <n>` (see `run_all.sh`, `run_std.sh`).
2. **Drafter distillation** (Qwen2.5-3B, LoRA, on 7B rationales from a disjoint split): `bash distill_all.sh` (`scripts/train_drafter.py`).
3. **Drafts and MC-CoT selection** for a reader: `scripts/run_reader.sh`, then `python -m scripts.choose --name <set>`.
4. **Gate**: `python -m scripts.gate_explore [tag]` chooses the rule on development data and reports test once. `FIXED_RULE = (1, 0, "cot")` is the frozen global rule.
5. **Cross-family / pooled drafter**: `scripts/run_reader_xfam.sh`, `python -m scripts.make_pool <root>`.
6. **Equal compute**: `scripts/run_extra.sh` (reader samples, self-drafting), `python -m scripts.equal_compute <root>/results test`, `python -m scripts.hybrid_explore ...` (SC + BSD), `python -m scripts.sc17_compare ...` (16-sample self-consistency), `python -m scripts.eq_table` (all table numbers).
7. **Analyses**: `scripts/offline_analyses.py`, `scripts/overlap.py` (rescue/echo), `scripts/cost_table.py`, `scripts/case_study.py`, `scripts/fig_scaling.py`.
8. **Graph-RAG baselines** (official HippoRAG 2 and PropRAG, unmodified except the documented patches): `scripts/hippo_patch.sh`, `scripts/proprag_patch.sh`, `scripts/baseline_patch*.sh`, `run_proprag.sh`.

Every selection rule and hyperparameter is fixed on the development splits (`*_300_o1000`); test splits (`*_1000`) are evaluated once per configuration.

## Citation

The paper is under review; citation details will be added on publication.

## License

MIT (see `LICENSE`).
