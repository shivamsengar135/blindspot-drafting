# BlindSpot Drafting (BSD)

Code for **BlindSpot Drafting: When and How Small Drafters Help Retrieval-Augmented Readers** (manuscript under review).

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
7. **Analyses**: `scripts/offline_analyses.py`, `scripts/overlap.py` (rescue/echo), `scripts/cost_table.py`, `scripts/case_study.py`, `scripts/fig_scaling.py`, `scripts/fig_devgrid.py`, `scripts/fig_decomp.py`, `scripts/fig_errors.py`.
8. **Graph-RAG baselines** (official HippoRAG 2 and PropRAG, unmodified except the documented patches): `scripts/hippo_patch.sh`, `scripts/proprag_patch.sh`, `scripts/baseline_patch*.sh`, `run_proprag.sh`.

Every selection rule and hyperparameter is fixed on the development splits (`*_300_o1000`); test splits (`*_1000`) are evaluated once per configuration.

## Baseline patches

The official HippoRAG 2 and PropRAG code was run unchanged except for these fixes, each needed to run it end-to-end with a local 7B model (original files are kept beside the patched ones):

- **Prediction dump (both).** `main.py` discarded the per-question output of `rag_qa`; predictions and metrics are now saved so that paired tests are possible.
- **Non-fatal extraction failures (HippoRAG 2).** A handful of NER/triple failures among about 11k chunks aborted the run; as in the original HippoRAG release, they are logged and the chunk receives no entities. Indexes are rebuilt from scratch.
- **Embedding model instance (PropRAG).** The embedding-model factory returned the Contriever class instead of an instance.
- **Bounded retries (PropRAG).** With a 7B extractor, unbounded retry loops regenerated identical degenerate outputs indefinitely. They are bounded to 2,048 new tokens, 2 API attempts, 2 JSON-repair attempts and 1 regeneration; a passage that still fails yields no propositions (3.0% / 1.2% / 3.8% of passages on 2Wiki / MuSiQue / HotpotQA).
- **Numeric entities (PropRAG).** Entities emitted as JSON numbers (e.g., years) are cast to strings before hashing.

## Paper tables and figures → scripts

| Result in the paper | Scripts |
|---|---|
| Reader runs, drafts and selection | `scripts/run_reader.sh`, `scripts/run_reader_xfam.sh`, `scripts/choose.py` |
| Gate and Abstain2Draft evaluation, significance tests | `scripts/gate_explore.py`, `scripts/final_pvals.sh` |
| Main comparison with HippoRAG 2 and PropRAG | `scripts/compare_baselines.py` |
| LightRAG baseline | `scripts/lightrag_run.py`, `scripts/lightrag_eval.py` |
| Reader sweep, figure of gain against reader EM | `scripts/final_pvals.sh`, `scripts/fig_scaling.py` |
| Development-set grids, gate-setting heatmap | `scripts/dev_grid.py`, `scripts/fig_devgrid.py` |
| Reader × drafter swap | `scripts/xfam_interaction.py` |
| Equal-compute baselines, pooled drafter, SC-5 + BSD | `scripts/self_samples.py`, `scripts/make_pool.py`, `scripts/equal_compute.py`, `scripts/hybrid_explore.py` |
| Token-matched vote, cost figure | `scripts/nomc_hybrid.py`, `scripts/fig_cost.py` |
| Seed robustness, added-voter controls, Holm correction | `scripts/controls_offline.py` |
| Full-evidence drafts (gate and adopted SC-5 + full-evidence vote) | `scripts/fullev_drafts.py`, `scripts/fullev_gated.py`, `scripts/fullev_extra.py` (jobs `67b`, `69`) |
| Blind-spot statistics (rescue, echo) | `scripts/overlap.py` |
| Gain decomposition (and its figure), gate sensitivity, question types | `scripts/offline_analyses.py`, `scripts/fig_decomp.py` |
| Cost table | `scripts/cost_table.py` |
| Case study, error analysis (and its figure) | `scripts/case_study.py`, `scripts/error_sample.py`, `scripts/error_stats.py`, `scripts/fig_errors.py` |
| Truncation check | `scripts/truncation_check.py` |
| Holm correction for the gate sweep (all and complete outputs) | `scripts/gate_holm.py` |
| BSD-Vote diagnostics: rescue correlation, truncation, overruling | `scripts/vote_diag.py` |
| BSD-Vote weight sensitivity (development data only) | `scripts/vote_weights_dev.py` |
| Error analysis recounted with BSD-Vote (Fig. 7) | `scripts/error_stats_vote.py` |
| BSD-Gate fixes on the labelled errors | `scripts/error_stats_gate.py` |
| Dense-retriever robustness | `jobs/67_dense_retriever.sh`, `scripts/dense_eval.py` |
| Held-out reader Qwen3-8B | `jobs/70_qwen3_8b.sh`, `scripts/reader_post.py`, `scripts/paper_qwen3.sh` |
| Distillation data and drafter training | `scripts/distill_data.py`, `scripts/train_drafter.py` |

## Citation

The paper is under review; citation details will be added on publication.

## License

MIT (see `LICENSE`).
