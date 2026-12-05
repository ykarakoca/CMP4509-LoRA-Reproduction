# Stage 7 extended experiment

This directory extends the four-method Stage 5 reproduction at commit `ff0bffcbb1ac81f306c5767caab371609f04772a`. Stage 6 repeated that baseline on a Tesla T4 and reproduced all 10,464 final predictions. Stage 7 is a separate six-run experiment. No independent public GPU reproduction of Stage 7 has been performed.

[Protocol](evidence/official_40k_10ep_v1/locked/configs/protocol.json) · [Split manifest](evidence/official_40k_10ep_v1/locked/configs/sst2_split_manifest.json) · [Locked source](evidence/official_40k_10ep_v1/locked/src/) · [Checkpoint index](evidence/official_40k_10ep_v1/selection_lock/selected_checkpoints.json) · [Final evaluator](evidence/reproduction/stage7_final_evaluation_colab.py) · [Per-run CSV](results/per_run.csv) · [Summary JSON](results/summary.json)

## Stage 7 — Saved-Evidence Reconstruction and CPU Verification

[Open the Stage 7 notebook in Colab](https://colab.research.google.com/github/ykarakoca/CMP4509-LoRA-Reproduction/blob/main/notebooks/stage7_audit.ipynb). Select a CPU runtime and choose **Runtime → Run all**. The notebook retrieves the public evidence at `49305e3cf873ec2b30ef53867ce02eed14c219ed`, calls the audit below, checks every published result field, displays the per-run and aggregate tables, and writes `per_run.csv`, `summary.json` and `stage5_vs_stage7.csv`. It prints the output folder for download through the Files pane.

This verifies the archived outputs. A requirement to train all six models afresh on a public GPU would require a separate training and evaluation workflow. This CPU notebook does not fulfill that fresh-training requirement.

## Run the evidence audit

From the repository root, run the following with Python 3.9 or later. No GPU, third-party Python packages, model download or account is required. The script reads this extension and the baseline manifest and predictions from the same checkout.

```bash
python extensions/stage7/audit.py --output ../stage7-audit
```

A successful exit prints the reconstructed summary and writes `per_run.csv` and `summary.json` to the requested directory. Omit the flag for a read-only audit. Compare with the shipping tables under `results/`. The script checks evidence inventories, lock records, ordered splits, tuning selections, saved logits, per-example predictions, confusion matrices, accuracies, mean cross-entropies and seed summaries. Resource statistics come from the ten recorded training epochs per run. Expected count: 6 runs × 872 sentences = 5,232 predictions. Timing is the synchronized training loop only. Memory is the maximum allocated training memory in each run, averaged over seeds.

## Recorded results

| Protocol | Full FT accuracy (%) | LoRA rank 8 accuracy (%) | Full FT minus LoRA (pp) |
|---|---:|---:|---:|
| Stage 5 · 10,000 examples × 5 epochs | 92.6223 ± 0.2886 | 92.3165 ± 0.1986 | 0.3058 |
| Stage 7 · 40,000 examples × 10 epochs | 94.5336 ± 0.5657 | 94.3043 ± 0.4342 | 0.2294 |

Each project cell is a mean ± sample SD for seeds 17, 42 and 123 under that specific protocol. Both stages use the same 1,000 tuning and 872 evaluation examples. The increases in dataset size and epoch count cannot be separated here. Three seeds do not establish statistical equivalence. Hu et al., Table 2, report 94.8% for Full FT from prior work and 95.1 ± 0.2% for RoBERTa-base LoRA on SST-2. Their five-seed median and benchmark protocol differ from ours.

| Stage 7 measure | Full FT | LoRA r=8 | LoRA reduction vs. Full FT |
|---|---:|---:|---:|
| Trainable parameters | 124,647,170 | 887,042 | 99.29% |
| Mean training minutes | 52.85 | 31.08 | 41.2% |
| Mean peak allocated GPU memory, GiB | 2.541 | 0.946 | 62.8% |

## Source and provenance

The original export SHA-256 is `64a033e43fe8abf7fb32bc8a85c967d4f7a373a26de382d06b0f140e630faf60`. Unpacked export members are under `evidence/`. Its inventory hashes the other 33 files. In `evidence/official_40k_10ep_v1/`:

- `locked/configs/` contains the protocol, ordered SST-2 split IDs and content hashes.
- `locked/src/` contains the exact custom adapters, injection code, worker and runtime. Some Stage 7 files retain Stage 5 names because they reuse the training implementation. Preserve these paths and bytes for hash verification.
- `runs/official/` contains six completed training records with epoch metrics, environment, resource measurements and restore checks.
- `selection_lock/selected_checkpoints.json` names the selected checkpoint for each method and seed and records its size and SHA-256.
- `final_evaluation/` contains the common evaluator's scores, predictions, provenance and checksums. `evidence/reproduction/stage7_final_evaluation_colab.py` is the corresponding evaluator source.
- `evidence/data_review/` and `evidence/feasibility/` are pre-experiment records, separate from the six official results.

The five standard training runs used Transformers 5.22.1. LoRA seed 123 used 5.23.0. The common evaluator used 5.24.0, PyTorch 2.14.1+cu130 and Datasets 4.8.5. The locked protocol and each run record contain the remaining environment details. Model and dataset revisions are pinned in the Stage 7 protocol.

## Replay from the six original checkpoints

This optional procedure requires a Colab GPU, access to the pinned model and dataset, and all six original checkpoint files from the team's Drive. The source archive omits the weights. Use a Python 3.13 Colab environment compatible with the recorded CUDA PyTorch build. The evaluator also records tokenizers 0.23.3. Mount a Drive containing the archived `CMP4509_Stage7/official_40k_10ep_v1/` tree with the locked package, selection index, six result records and checkpoint bytes at their indexed paths. The evaluator validates their hashes before scoring. In a Colab cell, run the following after setting the current directory to the checkout root:

```python
%run extensions/stage7/evidence/reproduction/stage7_final_evaluation_colab.py
```

The evaluator writes a fresh UUID-named result folder in that Drive tree. It is bound to the official selection index. New training runs would generate different artifacts and require a separately frozen index and evaluator configuration. No new training or checkpoint-based inference was performed during integration. Stage 7 has six official runs and a verified offline audit. Independent GPU reproduction through the public notebook is unverified.

## Original training entry point

For reference, the locked worker takes a method (`full` or `lora8`) and seed (`17`, `42` or `123`). The recorded entry point was `python locked/src/train_worker.py METHOD SEED`, relative to the Stage 7 experiment directory, in a fresh GPU Python process per run. It builds `runs/` beside `locked/`. A future training repetition should begin with a separate working directory containing only a copy of `locked/`, so archived results cannot be overwritten. The audit above requires no training.
