"""Audit the exported Stage 7 evidence with the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVIDENCE = HERE / "evidence"
OFFICIAL = EVIDENCE / "official_40k_10ep_v1"
LOCKED = OFFICIAL / "locked"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(path):
    for name, expected in read(path).items():
        check(digest(path.parent / name) == expected, f"Hash mismatch: {name}")


def score(records, labels):
    matrix = [[0, 0], [0, 0]]
    losses = []
    check([(r["idx"], r["label"]) for r in records] == labels, "ID/label mismatch")
    for row in records:
        logits = row["logits"]
        check(len(logits) == 2 and all(map(math.isfinite, logits)), "Invalid logits")
        prediction = int(logits[1] > logits[0])
        check(prediction == row["prediction"], "Prediction differs from argmax")
        label = row["label"]
        matrix[label][prediction] += 1
        high = max(logits)
        losses.append(high - logits[label] + math.log1p(math.exp(-abs(logits[0] - logits[1]))))
    return matrix, mean(losses)


def audit():
    inventory(EVIDENCE / "EVIDENCE_SHA256SUMS.json")
    inventory(LOCKED / "SHA256SUMS.json")
    final, = (OFFICIAL / "final_evaluation").iterdir()
    inventory(final / "SHA256SUMS.json")
    prov = read(final / "provenance.json")
    selection = OFFICIAL / "selection_lock/selected_checkpoints.json"
    check(digest(selection) == prov["selection_sha256"], "Selection index")
    index = read(selection)
    check(index["status"] == "frozen_before_final_evaluation", "Selection status")
    check(digest(LOCKED / "SHA256SUMS.json") == index["package_sha256"] == prov["package_sha256"], "Locked package")
    manifest = LOCKED / "configs/sst2_split_manifest.json"
    check(digest(manifest) == index["split_manifest_sha256"], "Split manifest")
    check(digest(LOCKED / "configs/protocol.json") == index["protocol_sha256"] == prov["protocol_sha256"], "Protocol")
    splits = read(manifest)["splits"]
    baseline = read(REPO / "configs/sst2_split_manifest.json")["splits"]
    for name in ("tuning", "final_evaluation"):
        check(splits[name]["ids_in_order"] == baseline[name]["ids_in_order"] and
              splits[name]["sha256"] == baseline[name]["sha256"], f"Reused split: {name}")
    check(splits["training"]["ids_in_order"][:10000] == baseline["training"]["ids_in_order"], "Training prefix")
    check(len(set(splits["training"]["ids_in_order"])) == 40000 and splits["tuning"]["size"] == 1000, "Split size")
    frozen = read(REPO / "results/frozen/full_seed17_predictions.json")
    labels = [(r["idx"], r["label"]) for r in frozen]
    check([i for i, _ in labels] == splits["final_evaluation"]["ids_in_order"] and len(set(i for i, _ in labels)) == 872, "Evaluation IDs")
    pairs = {(m, s) for m in ("full","lora8") for s in (17,42,123)}
    check(len(index["runs"]) == 6 and {(r["method"], r["seed"]) for r in index["runs"]} == pairs, "Six distinct runs")
    rows = []
    for entry in index["runs"]:
        method, seed = entry["method"], entry["seed"]
        record = final / f"{method}_seed{seed}.json"
        ev = read(record)
        runfile = OFFICIAL / entry["result_path"]
        run = read(runfile)
        check(digest(runfile) == entry["result_sha256"] and run["status"] == "completed" and run["reload"]["verified"], "Run record")
        cfg = run["config"]
        check((cfg["method"],cfg["seed"],cfg["epochs"],cfg["train_samples"],cfg["tune_samples"]) == (method,seed,10,40000,1000), "Run configuration")
        epochs = run["epochs"]
        check([e["epoch"] for e in epochs] == list(range(1,11)) and all(e["training"]["optimizer_steps"] == 1250 for e in epochs), "Epochs and steps")
        chosen = min(epochs, key=lambda e: (-e["tuning"]["accuracy"], e["tuning"]["loss"], e["epoch"]))
        check(chosen["epoch"] == ev["selected_epoch"] == entry["selected_epoch"] == run["best"]["epoch"], "Checkpoint selection")
        check(run["best"]["checkpoint"]["sha256"] == entry["checkpoint_sha256"] == ev["checkpoint_sha256"], "Recorded checkpoint hashes")
        pred = final / ev["predictions_file"]
        check(digest(pred) == ev["predictions_sha256"], "Prediction file")
        matrix, loss = score(read(pred), labels)
        correct = matrix[0][0] + matrix[1][1]
        check(matrix == ev["confusion_matrix_true_rows_predicted_columns"] and correct == ev["correct"] and correct/872 == ev["accuracy"], "Final score")
        check(abs(loss - ev["cross_entropy"]) < 1e-12, "Cross-entropy")
        metrics = [e["training"] for e in epochs]
        version = run["environment"]["packages"]["transformers"]
        check(version == ev["training_transformers"], "Trainer version")
        rows.append(dict(method=method, seed=seed, epoch=chosen["epoch"], correct=correct, accuracy_pct=100*correct/872,
                         cross_entropy=loss, trainable=run["trainable_parameters"], train_minutes=sum(e["training_seconds"] for e in metrics)/60,
                         peak_allocated_gib=max(e["peak_allocated_bytes"] for e in metrics)/2**30,
                         transformers=version, ce_error=abs(loss-ev["cross_entropy"])))
    summary = {}
    reported = read(final / "summary.json")
    for m in ("full","lora8"):
        group = [r for r in rows if r["method"] == m]
        summary[m] = {k: {"mean":mean(r[k] for r in group),"sample_sd":stdev(r[k] for r in group)}
                      for k in ("accuracy_pct","cross_entropy","trainable","train_minutes","peak_allocated_gib")}
        for k in ("accuracy_pct","cross_entropy"):
            for stat, value in summary[m][k].items():
                check(abs(reported["by_method"][m][f"{k}_{stat}"] - value) < 1e-12, f"Method summary {m}/{k}")
    gap = summary["full"]["accuracy_pct"]["mean"] - summary["lora8"]["accuracy_pct"]["mean"]
    check(abs(gap-reported["full_minus_lora_percentage_points_mean"]) < 1e-12, "Mean gap")
    return rows, dict(methods=summary, gap_pp=gap, predictions=len(labels)*len(rows),
                      evaluator_transformers=prov["packages"]["transformers"],
                      max_ce_error=max(r["ce_error"] for r in rows),
                      reduction_pct={k:100*(1-summary["lora8"][k]["mean"]/summary["full"][k]["mean"])
                                     for k in ("trainable","train_minutes","peak_allocated_gib")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional directory for per-run CSV and aggregate JSON")
    args = parser.parse_args()
    rows, summary = audit()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output/"per_run.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))
