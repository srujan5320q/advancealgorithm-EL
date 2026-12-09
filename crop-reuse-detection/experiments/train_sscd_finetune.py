"""Pretrained SSCD baseline vs domain-specific contrastive fine-tuning on agricultural train split.

Workflow (Section 9):
  1. Evaluate pretrained SSCD (`sscd_disc_mixup`) baseline first (global & multi-scale).
  2. Fine-tune a separate copy of the SSCD TorchVision ResNet50+GeM+proj model using
     contrastive InfoNCE loss on positive pairs + agricultural hard-negatives strictly
     from the `train` split, monitoring `val` retrieval metrics.
  3. Compare Pretrained vs Fine-Tuned SSCD on `val` and `test` splits across:
     Recall@1, Recall@5, Copy-detection Precision, Hard-negative FPR, and Crop robustness.
  4. Save fine-tuned checkpoint separately (`storage/models/sscd_agri_finetuned.pt`) —
     NEVER overwriting `sscd_disc_mixup.torchscript.pt` — and recommend retaining
     fine-tuning ONLY if it demonstrably improves over pretrained SSCD.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import config
from algorithms.embeddings.extractor import EmbeddingExtractor
from algorithms.index_interface import ExactSearchIndex
from algorithms.tile_index.tiler import aggregate_tile_hits, extract_tiles
from dataset.dataset_config import load_dataset_config
from experiments.metrics import copy_recall_at_k


class _GlobalGeMPool2d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=self.eps).pow(self.p).mean(dim=(2, 3), keepdim=True).pow(1.0 / self.p)


class _SSCDTrainableBackbone(nn.Module):
    """Trainable ResNet50 + GeM(p=3) + 512-d fc matching Meta SSCD TorchVision (`TV_RESNET50`) architecture."""

    def __init__(self, weights_path: Path, freeze_stem: bool = True) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=None, num_classes=512)
        self.backbone.avgpool = _GlobalGeMPool2d(p=3.0)

        if weights_path.exists():
            sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            # Meta SSCD torchvision checkpoints wrap state_dict under `backbone.*` (or `state_dict`)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            cleaned = {
                (k[len("backbone."):] if k.startswith("backbone.") else k): v
                for k, v in sd.items()
                if not k.startswith("embeddings.")
            }
            missing, unexpected = self.backbone.load_state_dict(cleaned, strict=False)
            if missing:
                raise RuntimeError(f"Missing keys loading SSCD torchvision weights: {missing[:5]}")

        if freeze_stem:
            # Fine-tune only layer4 + fc projection head to prevent overfitting small agricultural sets
            for name, param in self.backbone.named_parameters():
                if not (name.startswith("layer4.") or name.startswith("fc.")):
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.backbone(x)
        return F.normalize(emb, p=2, dim=1)


class _AgriContrastiveDataset(Dataset):
    def __init__(
        self,
        pos_pairs: List[Tuple[str, str]],
        hn_pairs: List[Tuple[str, str]],
        transform: transforms.Compose,
    ) -> None:
        self.pos_pairs = pos_pairs
        self.hn_pairs = hn_pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pos_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p1, p2 = self.pos_pairs[idx]
        if self.hn_pairs:
            h1, h2 = self.hn_pairs[idx % len(self.hn_pairs)]
        else:
            h1, h2 = p1, p2
        with Image.open(p1) as i1, Image.open(p2) as i2, Image.open(h1) as ih1, Image.open(h2) as ih2:
            return (
                self.transform(i1.convert("RGB")),
                self.transform(i2.convert("RGB")),
                self.transform(ih1.convert("RGB")),
                self.transform(ih2.convert("RGB")),
            )


def _eval_from_precomputed(
    embs_14: Dict[str, np.ndarray],
    images: List[Dict[str, str]],
    pairs: List[Dict[str, str]],
    split_name: str,
    tile_count: int = 5,
    sim_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Evaluate retrieval (Recall@1, @5) and hard-negative rejection on a split using cached 14-tile embeddings."""
    gallery = [r for r in images if r["role"] in ("original", "hard_negative")]
    queries = [r for r in images if r["dataset_split"] == split_name and r["role"] == "copy_variant"]

    idx_obj = ExactSearchIndex(dim=config.EMBEDDING_DIM)
    t_vecs, t_ids = [], []
    for r in gallery:
        e = embs_14[r["image_id"]][:tile_count]
        for ti in range(tile_count):
            t_vecs.append(e[ti])
            t_ids.append(f"{r['image_id']}::{ti}")
    idx_obj.build(np.vstack(t_vecs), t_ids)

    ret_lists, true_ids = [], []
    crop_hits = []
    for q in queries:
        qe = embs_14[q["image_id"]][:tile_count]
        raw = []
        for qi in range(tile_count):
            for tid, sim in idx_obj.search(qe[qi], top_k=20):
                gid, ti = tid.split("::")
                raw.append((gid, int(ti), sim))
        agg = aggregate_tile_hits(raw)
        ranked = [k for k, _ in sorted(agg.items(), key=lambda kv: (-kv[1]["best_tile_similarity"], -kv[1]["tile_votes"], kv[0]))]
        ret_lists.append(ranked)
        true_ids.append(q["source_image_id"])
        if q["transform_type"].startswith("crop_"):
            crop_hits.append(1.0 if q["source_image_id"] in ranked[:5] else 0.0)

    sp_pairs = [p for p in pairs if p["dataset_split"] == split_name]
    tp = fp = fn = hn_fp = hn_tot = 0
    for pr in sp_pairs:
        qe = embs_14.get(pr["query_image_id"])
        ce = embs_14.get(pr["candidate_image_id"])
        if qe is None or ce is None:
            continue
        score = float(np.max(qe[:tile_count] @ ce[:tile_count].T))
        pred = 1 if score >= sim_threshold else 0
        yt = int(pr["is_duplicate"])
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 1 and pred == 0:
            fn += 1
        if pr["pair_type"] == "hard_negative":
            hn_tot += 1
            hn_fp += pred

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "split": split_name,
        "tile_count": tile_count,
        "num_queries": len(queries),
        "recall_at_1": round(copy_recall_at_k(ret_lists, true_ids, 1), 4),
        "recall_at_5": round(copy_recall_at_k(ret_lists, true_ids, 5), 4),
        "crop_recall_at_5": round(float(np.mean(crop_hits)) if crop_hits else 0.0, 4),
        "pair_precision": round(prec, 4),
        "pair_recall": round(rec, 4),
        "hard_neg_fpr": round(hn_fp / float(max(1, hn_tot)), 4),
    }


def run_baseline_and_finetune(cfg: Dict[str, Any], epochs: int = 3, batch_size: int = 8, lr: float = 5e-5) -> Dict[str, Any]:
    paths = cfg["resolved_paths"]
    ann_dir = paths["annotations_dir"]
    emb_dir = paths["embeddings_dir"]
    with open(ann_dir / "images.csv", "r", encoding="utf-8") as f:
        images = list(csv.DictReader(f))
    with open(ann_dir / "pairs.csv", "r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    img_by_id = {r["image_id"]: r for r in images}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # 1. Pretrained SSCD Baseline from cached 14-tile SSCD embeddings (no redundant inference)
    idx_meta = json.loads((emb_dir / "dataset3_agri_index.json").read_text(encoding="utf-8"))
    cached_t14 = np.load(emb_dir / "dataset3_agri_tiles_14.npy")
    pre_embs_14 = {item["image_id"]: cached_t14[int(item["row_idx"])] for item in idx_meta["items"]}

    pre_val_1 = _eval_from_precomputed(pre_embs_14, images, pairs, "val", tile_count=1)
    pre_val_5 = _eval_from_precomputed(pre_embs_14, images, pairs, "val", tile_count=5)
    pre_val_14 = _eval_from_precomputed(pre_embs_14, images, pairs, "val", tile_count=14)
    pre_test_1 = _eval_from_precomputed(pre_embs_14, images, pairs, "test", tile_count=1)
    pre_test_5 = _eval_from_precomputed(pre_embs_14, images, pairs, "test", tile_count=5)
    pre_test_14 = _eval_from_precomputed(pre_embs_14, images, pairs, "test", tile_count=14)

    # 2. Optional Domain-Specific Contrastive Fine-Tuning strictly on TRAIN split
    tv_weights = paths["models_dir"] / "sscd_disc_mixup.torchvision.pt"
    ft_model = _SSCDTrainableBackbone(tv_weights, freeze_stem=True).to(device)
    tf = transforms.Compose(
        [
            transforms.Resize((config.EMBEDDING_INPUT_SIZE, config.EMBEDDING_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_pos_pairs = [
        (img_by_id[p["query_image_id"]]["file_path"], img_by_id[p["candidate_image_id"]]["file_path"])
        for p in pairs
        if p["dataset_split"] == "train" and p["is_duplicate"] == "1"
    ]
    train_hn_pairs = [
        (img_by_id[p["query_image_id"]]["file_path"], img_by_id[p["candidate_image_id"]]["file_path"])
        for p in pairs
        if p["dataset_split"] == "train" and p["pair_type"] == "hard_negative"
    ]
    ds = _AgriContrastiveDataset(train_pos_pairs, train_hn_pairs, tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)

    optimizer = torch.optim.AdamW([p for p in ft_model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    temperature = 0.07
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        ft_model.train()
        losses = []
        for x1, x2, h1, h2 in dl:
            x1, x2, h1, h2 = x1.to(device), x2.to(device), h1.to(device), h2.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                z1 = ft_model(x1)
                z2 = ft_model(x2)
                logits = (z1.float() @ z2.float().T) / temperature
                labels = torch.arange(len(z1), device=device)
                infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                if train_hn_pairs:
                    zh1 = ft_model(h1)
                    zh2 = ft_model(h2)
                    hn_cos = (zh1.float() * zh2.float()).sum(dim=1)
                    hn_penalty = F.relu(hn_cos - 0.20).pow(2).mean()
                    loss = infonce + 0.5 * hn_penalty
                else:
                    loss = infonce
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
        ep_loss = round(float(np.mean(losses)), 4)
        print(f"[finetune] epoch {ep}/{epochs} loss={ep_loss}", flush=True)
        history.append({"epoch": ep, "train_contrastive_loss": ep_loss})
    train_sec = round(time.perf_counter() - t0, 2)

    ft_model.eval()
    eval_needed = [
        r for r in images
        if r["role"] in ("original", "hard_negative") or r["dataset_split"] in ("val", "test")
    ]
    print(f"[finetune] extracting 14-tile eval embeddings for {len(eval_needed)} images...", flush=True)
    ft_embs_14: Dict[str, np.ndarray] = {}
    for start in range(0, len(eval_needed), 2):
        chunk = eval_needed[start : start + 2]
        tensors = []
        for r in chunk:
            for t in extract_tiles(Path(r["file_path"]), tile_count=14):
                tensors.append(tf(t.image))
        batch_t = torch.stack(tensors).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = ft_model(batch_t).float().detach().cpu().numpy().astype(np.float32)
        for ci, r in enumerate(chunk):
            ft_embs_14[r["image_id"]] = out[ci * 14 : (ci + 1) * 14]

    ft_val_1 = _eval_from_precomputed(ft_embs_14, images, pairs, "val", tile_count=1)
    ft_val_5 = _eval_from_precomputed(ft_embs_14, images, pairs, "val", tile_count=5)
    ft_val_14 = _eval_from_precomputed(ft_embs_14, images, pairs, "val", tile_count=14)
    ft_test_1 = _eval_from_precomputed(ft_embs_14, images, pairs, "test", tile_count=1)
    ft_test_5 = _eval_from_precomputed(ft_embs_14, images, pairs, "test", tile_count=5)
    ft_test_14 = _eval_from_precomputed(ft_embs_14, images, pairs, "test", tile_count=14)

    # Save fine-tuned model SEPARATELY (never overwrite sscd_disc_mixup.torchscript.pt)
    ft_ckpt_path = paths["models_dir"] / "sscd_agri_finetuned.pt"
    torch.save(
        {
            "state_dict": ft_model.state_dict(),
            "base_weights": str(tv_weights),
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "freeze_stem": True,
            "val_metrics_5tile": ft_val_5,
            "val_metrics_14tile": ft_val_14,
        },
        ft_ckpt_path,
    )

    val_improved = (
        (ft_val_14["recall_at_5"] > pre_val_14["recall_at_5"])
        or (ft_val_14["recall_at_1"] > pre_val_14["recall_at_1"] and ft_val_14["hard_neg_fpr"] <= pre_val_14["hard_neg_fpr"])
        or (ft_val_14["recall_at_5"] == pre_val_14["recall_at_5"] and ft_val_14["hard_neg_fpr"] < pre_val_14["hard_neg_fpr"])
    )
    recommendation = (
        "Retain fine-tuned checkpoint for agricultural domain (measurable validation improvement)."
        if val_improved
        else "Keep pretrained sscd_disc_mixup as primary model (fine-tuning did not outperform pretrained SSCD on validation)."
    )

    report = {
        "device": str(device),
        "train_pos_pairs_count": len(train_pos_pairs),
        "train_hn_pairs_count": len(train_hn_pairs),
        "epochs": epochs,
        "train_time_sec": train_sec,
        "history": history,
        "pretrained_sscd": {
            "val_1vec": pre_val_1, "val_5tile": pre_val_5, "val_14tile": pre_val_14,
            "test_1vec": pre_test_1, "test_5tile": pre_test_5, "test_14tile": pre_test_14,
        },
        "finetuned_sscd": {
            "val_1vec": ft_val_1, "val_5tile": ft_val_5, "val_14tile": ft_val_14,
            "test_1vec": ft_test_1, "test_5tile": ft_test_5, "test_14tile": ft_test_14,
        },
        "finetuned_checkpoint": str(ft_ckpt_path),
        "val_improved_over_pretrained": val_improved,
        "recommendation": recommendation,
    }
    out_path = paths["reports_dir"] / "sscd_baseline_vs_finetune.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pretrained SSCD vs domain fine-tuning.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    cfg = load_dataset_config(args.config) if args.config else load_dataset_config()
    report = run_baseline_and_finetune(cfg, epochs=args.epochs)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
