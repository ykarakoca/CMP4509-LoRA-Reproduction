import gc
import hashlib
import json
import math
import platform
import random
import runpy
import statistics
import sys
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from google.colab import drive
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer, DataCollatorWithPadding, RobertaForSequenceClassification,
)

drive.mount("/content/drive")
assert torch.cuda.is_available(), "Colab'da GPU runtime seç."
root = Path("/content/drive/MyDrive/CMP4509_Stage7/official_40k_10ep_v1")
locked = root / "locked"
selection_path = root / "selection_lock/selected_checkpoints.json"
selection_sha = "85d28044fd5cb96fccdf88d995049545579c127ff5d2c51575f2682e9cead233"
package_sha = "5d148299263e7963508eaf6ac8ea817f2f836fdd7351605e34528b93bb4edb5a"

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def write_json(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)

# Önce bütün kaynak ve checkpoint'leri doğrula.
assert digest(selection_path) == selection_sha
selection = json.loads(selection_path.read_bytes())
assert selection["status"] == "frozen_before_final_evaluation"
assert digest(locked / "SHA256SUMS.json") == selection["package_sha256"] == package_sha
sources = json.loads((locked / "SHA256SUMS.json").read_bytes())
for name, expected in sources.items():
    assert digest(locked / name) == expected, name

protocol_path = locked / "configs/protocol.json"
manifest_path = locked / "configs/sst2_split_manifest.json"
assert digest(protocol_path) == selection["protocol_sha256"]
assert digest(manifest_path) == selection["split_manifest_sha256"]
protocol = json.loads(protocol_path.read_bytes())
manifest = json.loads(manifest_path.read_bytes())
runs = selection["runs"]
expected_pairs = {(m, s) for m in protocol["methods"] for s in protocol["seeds"]}
assert len(runs) == 6
assert {(r["method"], r["seed"]) for r in runs} == expected_pairs

for r in runs:
    assert digest(root / r["result_path"]) == r["result_sha256"], r["result_path"]
    assert digest(root / r["checkpoint_path"]) == r["checkpoint_sha256"], r["checkpoint_path"]
print("Eğitim paketi, seçim listesi ve altı checkpoint doğrulandı.", flush=True)

# Manifestteki sırayı ve orijinal cümle/etiket/ID içerik hash'ini doğrula.
info = manifest["splits"]["final_evaluation"]
assert info["source_split"] == "validation" and info["size"] == 872
raw = load_dataset(
    protocol["data"]["dataset"], protocol["data"]["configuration"],
    split=info["source_split"], revision=protocol["data"]["revision"],
)
positions = {int(idx): i for i, idx in enumerate(raw["idx"])}
assert len(positions) == len(raw)
ids = info["ids_in_order"]
assert len(ids) == len(set(ids)) == 872
data = raw.select([positions[i] for i in ids])
rows = [{k: row[k] for k in ("idx", "sentence", "label")} for row in data]
canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")).encode()
assert hashlib.sha256(canonical).hexdigest() == info["sha256"]
assert info["sha256"] == protocol["data"]["splits"]["final_evaluation"]["sha256"]

tokenizer = AutoTokenizer.from_pretrained(
    protocol["model_name"], revision=protocol["model_revision"]
)
def tokenize(batch):
    features = tokenizer(batch["sentence"], truncation=True,
                         max_length=protocol["training"]["max_length"], padding=False)
    features["labels"] = batch["label"]
    return features

tokens = data.map(tokenize, batched=True, remove_columns=data.column_names)
loader = DataLoader(tokens, batch_size=16, shuffle=False,
                    collate_fn=DataCollatorWithPadding(tokenizer))
labels = torch.tensor(data["label"][:], dtype=torch.long)
assert set(labels.tolist()) == {0, 1}

# Eğitimde doğrulanan model kurma ve checkpoint geri yükleme fonksiyonlarını kullan.
src = locked / "src"
sys.path.insert(0, str(src))
import lora_linear
import lora_injection

for module in (lora_linear, lora_injection):
    name = Path(module.__file__).name
    assert digest(Path(module.__file__)) == sources[f"src/{name}"], name

rt = runpy.run_path(str(src / "stage5_official_runtime.py"), init_globals={
    "torch": torch, "np": np, "random": random, "Path": Path,
    "RobertaForSequenceClassification": RobertaForSequenceClassification,
    "LoRALinear": lora_linear.LoRALinear,
    "inject_roberta_lora": lora_injection.inject_roberta_lora,
    "MODEL_NAME": protocol["model_name"], "MODEL_REVISION": protocol["model_revision"],
    "EXPECTED_COUNTS": protocol["expected_trainable_parameters"],
    "file_sha256": digest, "manifest_copy": manifest_path,
    "current_env": {"source_sha256": protocol["source_sha256"]},
})
torch.backends.cuda.matmul.allow_tf32 = protocol["measurement"]["cuda_matmul_allow_tf32"]
torch.backends.cudnn.allow_tf32 = protocol["measurement"]["cudnn_allow_tf32"]

# Her çalıştırma kendi dizinine yazar. summary.json altı model bitince yayımlanır.
out = root / "final_evaluation" / uuid.uuid4().hex
out.mkdir(parents=True, exist_ok=False)
print("Çıktı klasörü:", out, flush=True)
write_json(out / "provenance.json", {
    "selection_sha256": selection_sha, "package_sha256": package_sha,
    "protocol_sha256": selection["protocol_sha256"],
    "final_split_sha256": info["sha256"], "dataset_revision": protocol["data"]["revision"],
    "model_revision": protocol["model_revision"],
    "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
    "packages": {p: version(p) for p in ("torch", "transformers", "datasets", "tokenizers")},
    "cuda_build": torch.version.cuda, "batch_size": 16,
    "evaluation": "FP32, model.eval(), inference_mode, manifest order",
    "loss": "mean cross-entropy in float64 from saved FP32 logits",
})

results = []
for r in runs:
    method, seed = r["method"], r["seed"]
    tag = f"{method}_seed{seed}"
    model, metadata = rt["restore_model_checkpoint"](
        root / r["checkpoint_path"], r["checkpoint_sha256"]
    )
    assert (metadata["method"], metadata["seed"], metadata["epoch"]) == (
        method, seed, r["selected_epoch"]
    )
    model = model.to("cuda").eval()
    batches = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.cuda() for k, v in batch.items() if k != "labels"}
            batches.append(model(**inputs).logits.cpu())
    logits = torch.cat(batches)
    assert logits.shape == (872, 2) and torch.isfinite(logits).all()
    predicted = logits.argmax(dim=1)
    cm = torch.bincount(2 * labels + predicted, minlength=4).reshape(2, 2)
    correct = int(cm.diag().sum())
    loss = F.cross_entropy(logits.double(), labels).item()

    predictions_path = out / f"{tag}_predictions.json"
    write_json(predictions_path, [
        {"idx": idx, "label": label, "prediction": pred, "logits": scores}
        for idx, label, pred, scores in zip(
            ids, labels.tolist(), predicted.tolist(), logits.tolist(), strict=True
        )
    ])
    result = {
        "method": method, "seed": seed, "selected_epoch": r["selected_epoch"],
        "checkpoint_sha256": r["checkpoint_sha256"],
        "training_transformers": r["packages"]["transformers"],
        "examples": len(ids), "correct": correct, "accuracy": correct / len(ids),
        "cross_entropy": loss, "confusion_matrix_true_rows_predicted_columns": cm.tolist(),
        "predictions_file": predictions_path.name, "predictions_sha256": digest(predictions_path),
    }
    write_json(out / f"{tag}.json", result)
    results.append(result)
    print(f"{tag}: {correct}/872 | accuracy={correct/872:.4%} | CE={loss:.5f}", flush=True)
    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()

by_method = {}
for method in protocol["methods"]:
    subset = [r for r in results if r["method"] == method]
    assert len(subset) == 3
    by_method[method] = {
        "accuracy_pct_mean": statistics.mean(r["accuracy"] * 100 for r in subset),
        "accuracy_pct_sample_sd": statistics.stdev(r["accuracy"] * 100 for r in subset),
        "cross_entropy_mean": statistics.mean(r["cross_entropy"] for r in subset),
        "cross_entropy_sample_sd": statistics.stdev(r["cross_entropy"] for r in subset),
    }

accuracy = {(r["method"], r["seed"]): r["accuracy"] for r in results}
gap = {str(s): 100 * (accuracy["full", s] - accuracy["lora8", s])
       for s in protocol["seeds"]}
summary = {
    "status": "completed", "runs": len(results), "predictions": sum(r["examples"] for r in results),
    "selection_sha256": selection_sha, "by_method": by_method,
    "full_minus_lora_percentage_points_by_seed": gap,
    "full_minus_lora_percentage_points_mean": statistics.mean(gap.values()),
}
assert summary["predictions"] == 5232
write_json(out / "summary.json", summary)
write_json(out / "SHA256SUMS.json", {
    p.name: digest(p) for p in sorted(out.glob("*.json")) if p.name != "SHA256SUMS.json"
})
print("\nSTAGE 7 FINAL EVALUATION COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", out)