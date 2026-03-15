"""
Train HDT Self-Rationalizer for ICD coding with evidence extraction.

Supports single-GPU and multi-GPU (DDP) training.

Usage:
    # Single GPU
    python scripts/train_rationalizer.py \
        --data_path data/mimiciii_icd9_50_with_sections.feather \
        --checkpoint howey/HDT-E \
        --output_dir outputs/rationalizer_50

    # 8 GPU DDP
    torchrun --nproc_per_node=8 scripts/train_rationalizer.py \
        --data_path data/mimiciii_icd9_50_with_sections.feather \
        --checkpoint howey/HDT-E \
        --output_dir outputs/rationalizer_50
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from sklearn.metrics import f1_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

# Add HDT source to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.HDT import HDTEncoderModel, HDTConfig
from src.HDT.tokenization_hdt import HDTTokenizer
from src.HDT.modeling_self_rationalizer import HDTSelfRationalizer


# ============================================================
# Distributed helpers
# ============================================================

def setup_distributed():
    """Initialize DDP if launched with torchrun."""
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0  # single GPU


def is_main_process(rank):
    return rank == 0


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


# ============================================================
# Dataset & Collation
# ============================================================

def load_dataset(feather_path, split, tokenizer, code_list=None):
    """Load MIMIC-III ICD dataset with HDT tokenization."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "mimic_icd", str(Path(__file__).parent.parent / "src" / "data" / "mimic_icd.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod.MimicICDDataset(
        feather_path=feather_path,
        split=split,
        tokenizer=tokenizer,
        code_list=code_list,
    )


def collate_fn(batch):
    """Collate batch: stack numpy arrays, keep lists."""
    result = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if key in ("_id", "document"):
            result[key] = values
        elif isinstance(values[0], np.ndarray):
            result[key] = torch.from_numpy(np.stack(values))
        else:
            result[key] = values
    return result


def batch_to_device(batch, device):
    """Move batch tensors to device and restructure keep_ids/hash_ids/position_ids."""
    result = {}
    result["keep_ids"] = [
        batch["keep_ids_0"].to(device, dtype=torch.int32),
        batch["keep_ids_1"].to(device, dtype=torch.int32),
        batch["keep_ids_2"].to(device, dtype=torch.int32),
    ]
    result["hash_ids"] = [
        batch["hash_ids_0"].to(device, dtype=torch.int32),
        batch["hash_ids_1"].to(device, dtype=torch.int32),
        batch["hash_ids_2"].to(device, dtype=torch.int32),
    ]
    result["position_ids"] = [
        batch["position_ids_0"].to(device),
        batch["position_ids_1"].to(device),
        batch["position_ids_2"].to(device),
    ]
    result["input_ids"] = batch["input_ids"].to(device, dtype=torch.long)
    result["label"] = batch["label"].to(device)
    return result


# ============================================================
# Model loading
# ============================================================

def load_hdt_encoder(checkpoint):
    """Load HDT-E encoder with key mapping."""
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download

    config = HDTConfig.from_pretrained(checkpoint)
    encoder = HDTEncoderModel(config)

    model_path = hf_hub_download(checkpoint, "model.safetensors")
    hf_state = {}
    with safe_open(model_path, framework="pt") as f:
        for k in f.keys():
            hf_state[k] = f.get_tensor(k)

    mapped_state = {}
    for k, v in hf_state.items():
        if k.startswith("cls."):
            continue
        new_k = k.replace("model.", "", 1) if k.startswith("model.") else k
        if new_k == "shared.weight":
            new_k = "encoder.embed_tokens.weight"
        mapped_state[new_k] = v

    missing, unexpected = encoder.load_state_dict(mapped_state, strict=False)
    return encoder, missing, unexpected


# ============================================================
# Evaluation (consistent with PLM-ICD evaluation.py)
# ============================================================

def intersect_size(yhat, y, axis):
    return np.logical_and(yhat, y).sum(axis=axis).astype(float)


def compute_all_metrics(yhat, y, yhat_raw, k_list=[5, 8, 15]):
    """Compute all metrics consistent with PLM-ICD.

    Args:
        yhat: binary predictions [N, C]
        y: binary labels [N, C]
        yhat_raw: raw probabilities [N, C]
        k_list: list of k values for @k metrics
    """
    metrics = {}

    # === Macro (per-label, then average) ===
    macro_prec_per_label = intersect_size(yhat, y, 0) / (yhat.sum(axis=0) + 1e-10)
    macro_rec_per_label = intersect_size(yhat, y, 0) / (y.sum(axis=0) + 1e-10)
    metrics["prec_macro"] = np.mean(macro_prec_per_label)
    metrics["rec_macro"] = np.mean(macro_rec_per_label)
    p, r = metrics["prec_macro"], metrics["rec_macro"]
    metrics["f1_macro"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # === Micro (flatten all) ===
    ymic = y.ravel()
    yhatmic = yhat.ravel()
    metrics["prec_micro"] = intersect_size(yhatmic, ymic, 0) / (yhatmic.sum() + 1e-10)
    metrics["rec_micro"] = intersect_size(yhatmic, ymic, 0) / (ymic.sum() + 1e-10)
    p, r = metrics["prec_micro"], metrics["rec_micro"]
    metrics["f1_micro"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # === AUC ===
    try:
        import warnings as _w
        from sklearn.metrics import roc_auc_score
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            metrics["auc_micro"] = roc_auc_score(y, yhat_raw, average="micro")
            metrics["auc_macro"] = roc_auc_score(y, yhat_raw, average="macro")
    except ValueError:
        metrics["auc_micro"] = 0.0
        metrics["auc_macro"] = 0.0

    # === @K metrics ===
    sortd = np.argsort(yhat_raw, axis=1)[:, ::-1]
    for k in k_list:
        topk = sortd[:, :k]
        rec_vals, prec_vals = [], []
        for i, tk in enumerate(topk):
            num_true = y[i, tk].sum()
            denom_rec = y[i, :].sum()
            rec_vals.append(num_true / denom_rec if denom_rec > 0 else 0.0)
            prec_vals.append(num_true / len(tk) if len(tk) > 0 else 0.0)
        rec_at_k = np.mean(rec_vals)
        prec_at_k = np.mean(prec_vals)
        metrics[f"rec_at_{k}"] = rec_at_k
        metrics[f"prec_at_{k}"] = prec_at_k
        metrics[f"f1_at_{k}"] = 2 * prec_at_k * rec_at_k / (prec_at_k + rec_at_k) if (prec_at_k + rec_at_k) > 0 else 0.0

    return metrics


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate with optimal threshold search + full PLM-ICD metrics."""
    model.eval()
    all_logits, all_labels = [], []

    for batch in tqdm(dataloader, desc="Evaluating", leave=False, disable=not is_main_process(0)):
        batch = batch_to_device(batch, device)
        m = model.module if isinstance(model, DDP) else model
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = m(
                input_ids=batch["input_ids"],
                keep_ids=batch["keep_ids"],
                hash_ids=batch["hash_ids"],
                position_ids=batch["position_ids"],
            )
        all_logits.append(output["logits"].float().cpu())
        all_labels.append(batch["label"].cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    probs = torch.sigmoid(logits).numpy()
    labels_np = labels.numpy()

    # Debug: print probs distribution
    print(f"    [DEBUG] eval probs: min={probs.min():.3f}, max={probs.max():.3f}, "
          f"mean={probs.mean():.3f}, >0.5={np.sum(probs > 0.5)}, >0.3={np.sum(probs > 0.3)}")

    # Search optimal threshold by micro F1
    best_f1, best_thresh = 0.0, 0.5
    for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        preds = (probs >= t).astype(float)
        tp = np.logical_and(preds, labels_np).sum()
        p = tp / (preds.sum() + 1e-10)
        r = tp / (labels_np.sum() + 1e-10)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    preds = (probs >= best_thresh).astype(float)
    metrics = compute_all_metrics(preds, labels_np, probs)
    metrics["threshold"] = best_thresh

    return metrics


# ============================================================
# Training Loop
# ============================================================

def train(args):
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    distributed = world_size > 1

    if is_main_process(rank):
        print(f"World size: {world_size}, Device: {device}")
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"rationalizer-bs{args.batch_size*world_size}-lr{args.lr}",
            config=vars(args),
        )

    # Load tokenizer
    from transformers import AutoTokenizer
    base_tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    hdt_tokenizer = HDTTokenizer(base_tokenizer, max_document_length=args.max_length)

    # Load datasets
    if is_main_process(rank):
        print("Loading datasets...")
    train_ds = load_dataset(args.data_path, "train", hdt_tokenizer)
    val_ds = load_dataset(args.data_path, "val", hdt_tokenizer, code_list=train_ds.get_code_list())
    test_ds = load_dataset(args.data_path, "test", hdt_tokenizer, code_list=train_ds.get_code_list())

    # DataLoaders with DistributedSampler for DDP
    train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if distributed else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn, num_workers=args.num_workers, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        sampler=val_sampler,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    if is_main_process(rank):
        print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
        print(f"Num labels: {train_ds.num_labels}")

    # Load model
    if is_main_process(rank):
        print(f"Loading HDT encoder from {args.checkpoint}...")
    encoder, missing, unexpected = load_hdt_encoder(args.checkpoint)
    if is_main_process(rank):
        print(f"  Loaded weights. Missing: {missing}, Unexpected: {unexpected}")

    model = HDTSelfRationalizer(
        encoder=encoder,
        num_labels=train_ds.num_labels,
        n_warmup_epochs=args.warmup_epochs,
        clf_weight=args.clf_weight,
        pos_weight=args.pos_weight,
        comp_weight=args.comp_weight,
        reg_weight=args.reg_weight,
    )
    model.to(device)

    # Resume from teacher checkpoint (skip warmup)
    start_epoch = 0
    if args.resume_teacher:
        if is_main_process(rank):
            print(f"Resuming from teacher checkpoint: {args.resume_teacher}")
        state = torch.load(args.resume_teacher, map_location=device, weights_only=True)
        raw_missing, raw_unexpected = model.load_state_dict(state, strict=False)
        if is_main_process(rank):
            print(f"  Loaded. Missing: {raw_missing[:5]}..., Unexpected: {raw_unexpected[:5]}...")
        start_epoch = args.warmup_epochs  # skip warmup

    # Initialize frozen copies (before DDP wrap)
    model.parameters_updated()

    # Wrap with DDP
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # Access underlying model for methods
    raw_model = model.module if distributed else model

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    # GradScaler for mixed precision
    scaler = torch.amp.GradScaler("cuda")

    # Training
    output_dir = Path(args.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = 0.0

    for epoch in range(start_epoch, args.epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_losses = []
        step_in_epoch = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                     disable=not is_main_process(rank))

        for batch in pbar:
            batch = batch_to_device(batch, device)

            # Forward pass — pass labels so MaRC only computes for GT codes (saves memory)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = raw_model(
                    input_ids=batch["input_ids"],
                    keep_ids=batch["keep_ids"],
                    hash_ids=batch["hash_ids"],
                    position_ids=batch["position_ids"],
                    labels=batch["label"],
                )

            # === Debug: print first batch of each epoch ===
            if step_in_epoch == 0 and is_main_process(rank):
                with torch.no_grad():
                    probs = torch.sigmoid(output["logits"])
                    mask = output["mask"]
                    print(f"\n  [DEBUG] Epoch {epoch+1} first batch:")
                    print(f"    logits:  min={output['logits'].min():.3f}, max={output['logits'].max():.3f}, mean={output['logits'].mean():.3f}")
                    print(f"    probs:   min={probs.min():.3f}, max={probs.max():.3f}, mean={probs.mean():.3f}")
                    print(f"    probs>0.5: {(probs > 0.5).sum().item()}, probs>0.3: {(probs > 0.3).sum().item()}, probs>0.1: {(probs > 0.1).sum().item()}")
                    print(f"    labels:  positive={batch['label'].sum().item():.0f}/{batch['label'].numel()}")
                    print(f"    sents:   K={[c for c in output['sent_counts']]}")
                    print(f"    mask:    min={mask.min():.3f}, max={mask.max():.3f}, mean={mask.mean():.3f}, >0.5={int((mask>0.5).sum())}, >0.1={int((mask>0.1).sum())}")
                    print(f"    sigmas:  min={output['sigmas'].min():.3f}, max={output['sigmas'].max():.3f}, mean={output['sigmas'].mean():.3f}")
                    print(f"    weights: min={output['weights'].min():.3f}, max={output['weights'].max():.3f}, mean={output['weights'].mean():.3f}")

            # Compute loss (under autocast for FP16)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss_dict = raw_model.compute_training_loss(
                    output=output,
                    labels=batch["label"],
                    epoch=epoch,
                )

            loss = loss_dict["loss"]

            # Backward with GradScaler
            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # === Debug: gradient norm + loss breakdown ===
            if step_in_epoch == 0 and is_main_process(rank):
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                total_norm = total_norm ** 0.5
                print(f"    grad_norm: {total_norm:.4f}")
                print(f"    loss: {loss.item():.4f} = clf:{loss_dict['loss_clf']:.4f} + pos:{loss_dict.get('loss_pos',0):.4f} + comp:{loss_dict.get('loss_comp',0):.4f} + reg:{loss_dict.get('loss_reg',0):.4f}")

            scaler.unscale_(optimizer)
            if args.grad_clip_type == "norm":
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            elif args.grad_clip_type == "value":
                torch.nn.utils.clip_grad_value_(model.parameters(), args.grad_clip)
            # else "none": no clipping
            scaler.step(optimizer)
            scaler.update()

            # Update frozen model
            if epoch >= args.warmup_epochs:
                raw_model.parameters_updated()

            epoch_losses.append(loss.item())
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "clf": f"{loss_dict['loss_clf']:.4f}",
            })

            if is_main_process(rank):
                log_dict = {
                    "train/loss": loss.item(),
                    "train/loss_clf": loss_dict["loss_clf"],
                    "train/loss_pos": loss_dict.get("loss_pos", 0),
                    "train/loss_comp": loss_dict.get("loss_comp", 0),
                    "train/loss_reg": loss_dict.get("loss_reg", 0),
                }
                with torch.no_grad():
                    mask = output["mask"]
                    log_dict["train/mask_mean"] = float(mask.mean())
                    log_dict["train/mask_max"] = float(mask.max())
                    log_dict["train/mask_gt05"] = int((mask > 0.5).sum())
                    log_dict["train/sigma_mean"] = float(output["sigmas"].mean())
                    log_dict["train/grad_norm"] = float(sum(
                        p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None
                    ) ** 0.5) if step_in_epoch == 0 else log_dict.get("train/grad_norm", 0)
                wandb.log(log_dict)

            step_in_epoch += 1

        # Logging (rank 0 only)
        if is_main_process(rank):
            avg_loss = np.mean(epoch_losses)
            print(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")

            # Validation
            val_metrics = evaluate(model, val_loader, device)
            print(f"  Val: micro_f1={val_metrics['f1_micro']:.4f}, macro_f1={val_metrics['f1_macro']:.4f}, "
                  f"micro_p={val_metrics['prec_micro']:.4f}, micro_r={val_metrics['rec_micro']:.4f}, "
                  f"auc_micro={val_metrics['auc_micro']:.4f}, thresh={val_metrics['threshold']:.2f}")

            # Save best
            if val_metrics["f1_micro"] > best_val_f1:
                best_val_f1 = val_metrics["f1_micro"]
                torch.save(raw_model.state_dict(), output_dir / "best_model.pt")
                print(f"  New best! Saved to {output_dir / 'best_model.pt'}")

            # During warmup: always save best as teacher checkpoint (for resuming later)
            if epoch < args.warmup_epochs and val_metrics["f1_micro"] >= best_val_f1:
                teacher_path = output_dir / "teacher_checkpoint.pt"
                torch.save(raw_model.state_dict(), teacher_path)
                print(f"  Teacher checkpoint saved to {teacher_path}")

            # Log to wandb (clean: only key metrics)
            wandb.log({
                "train/avg_loss": avg_loss,
                "epoch": epoch + 1,
                "val/f1_micro": val_metrics["f1_micro"],
                "val/f1_macro": val_metrics["f1_macro"],
                "val/prec_micro": val_metrics["prec_micro"],
                "val/prec_macro": val_metrics["prec_macro"],
                "val/rec_micro": val_metrics["rec_micro"],
                "val/rec_macro": val_metrics["rec_macro"],
                "val/auc_micro": val_metrics["auc_micro"],
                "val/threshold": val_metrics["threshold"],
            })
            with open(output_dir / "training_log.jsonl", "a") as f:
                log = {"epoch": epoch + 1, "avg_loss": avg_loss,
                       **{k: float(v) for k, v in val_metrics.items()}}
                f.write(json.dumps(log) + "\n")

        if distributed:
            dist.barrier()

    # Test evaluation (rank 0 only)
    if is_main_process(rank):
        print("\nLoading best model for test evaluation...")
        raw_model.load_state_dict(torch.load(output_dir / "best_model.pt", weights_only=True))
        test_metrics = evaluate(model, test_loader, device)
        print(f"Test: micro_f1={test_metrics['f1_micro']:.4f}, macro_f1={test_metrics['f1_macro']:.4f}, "
              f"micro_p={test_metrics['prec_micro']:.4f}, micro_r={test_metrics['rec_micro']:.4f}, "
              f"auc_micro={test_metrics['auc_micro']:.4f}, thresh={test_metrics['threshold']:.2f}")

        with open(output_dir / "test_metrics.json", "w") as f:
            json.dump(test_metrics, f, indent=2)

        wandb.log({
            "test/f1_micro": test_metrics["f1_micro"],
            "test/f1_macro": test_metrics["f1_macro"],
            "test/prec_micro": test_metrics["prec_micro"],
            "test/prec_macro": test_metrics["prec_macro"],
            "test/rec_micro": test_metrics["rec_micro"],
            "test/rec_macro": test_metrics["rec_macro"],
            "test/auc_micro": test_metrics["auc_micro"],
        })
        wandb.finish()
        print("Done!")

    cleanup()


def main():
    parser = argparse.ArgumentParser(description="Train HDT Self-Rationalizer")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/rationalizer")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--grad_clip_type", type=str, default="norm", choices=["norm", "value", "none"])
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--clf_weight", type=float, default=2.0, help="Teacher clf loss weight")
    parser.add_argument("--pos_weight", type=float, default=1.0, help="Student loss weight")
    parser.add_argument("--comp_weight", type=float, default=2.0, help="Complement loss weight")
    parser.add_argument("--reg_weight", type=float, default=1.0, help="Regularization loss weight")
    parser.add_argument("--resume_teacher", type=str, default=None,
                        help="Path to teacher_checkpoint.pt to resume from (skip warmup)")
    parser.add_argument("--wandb_project", type=str, default="hdt-self-rationalizer")
    parser.add_argument("--wandb_run_name", type=str, default=None)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
