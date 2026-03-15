"""
HDT Self-Rationalizer: HDT + RTP-style differentiable self-training.

Combines HDT's hierarchical encoding with RTP's three-player game to jointly
learn ICD classification and sentence-level evidence extraction.

Key components:
- LabelAttention: per-code attention over [SENT] anchor vectors (PLM-ICD LAAT style)
- MaRC masking: continuous Gaussian masking on [SENT] anchors
- Three-player loss: Teacher/Student/Complement game
- Soft masking: Student/Complement evaluate via frozen LAAT on mask-weighted sent_vectors
  (single encoder forward, no re-forward needed)
"""

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelAttention(nn.Module):
    """Per-label attention over sentence vectors (LAAT-style).

    Adapted from PLM-ICD's proven LAAT implementation:
    /data/PLM-ICD/src/modeling_longformer_new.py

    Architecture:
        hidden → tanh(first_linear) → second_linear → softmax(dim=seq)
        → weighted aggregation → third_linear → logits
    """

    def __init__(self, d_model: int, num_labels: int):
        super().__init__()
        self.first_linear = nn.Linear(d_model, d_model, bias=False)
        self.second_linear = nn.Linear(d_model, num_labels, bias=False)
        self.third_linear = nn.Linear(d_model, num_labels)
        self.num_labels = num_labels

    def forward(self, sent_vectors: torch.Tensor, sent_mask: Optional[torch.Tensor] = None):
        """
        Args:
            sent_vectors: [batch, K, d] sentence anchor vectors
            sent_mask: [batch, K] boolean mask (True = valid sentence)

        Returns:
            logits: [batch, num_labels]
            attn_weights: [batch, num_labels, K]
        """
        # Step 1: Nonlinear transformation
        weights = torch.tanh(self.first_linear(sent_vectors))  # [batch, K, d]

        # Step 2: Per-label attention scores
        att_scores = self.second_linear(weights)  # [batch, K, num_labels]

        if sent_mask is not None:
            att_scores = att_scores.masked_fill(~sent_mask.unsqueeze(-1), float("-inf"))

        # Step 3: Softmax over sequence dimension, then transpose
        # nan_to_num handles case where all sentences are masked (-inf → NaN after softmax)
        attn_weights = F.softmax(att_scores, dim=1).nan_to_num(0.0).transpose(1, 2)  # [batch, num_labels, K]

        # Step 4: Weighted aggregation
        weighted_output = attn_weights @ sent_vectors  # [batch, num_labels, d]

        # Step 5: Per-label classification (element-wise multiply + sum)
        logits = (self.third_linear.weight * weighted_output).sum(dim=2) + self.third_linear.bias
        # [batch, num_labels]

        return logits, attn_weights


class HDTSelfRationalizer(nn.Module):
    """HDT encoder + RTP-style self-rationalization on [SENT] anchors.

    Architecture:
        HDT Encoder → [SENT] anchors → MaRC mask + Label Attention → logits + evidence

    Training:
        Three-player game (Teacher/Student/Complement).
        Single encoder forward — Student/Complement use frozen LAAT on
        soft-masked sent_vectors (no encoder re-forward needed).
    """

    def __init__(self, encoder, num_labels: int = 50, n_warmup_epochs: int = 3,
                 clf_weight: float = 2.0, pos_weight: float = 1.0,
                 comp_weight: float = 2.0, reg_weight: float = 1.0):
        """
        Args:
            encoder: HDTEncoderModel instance (pretrained or fresh).
            num_labels: Number of ICD codes.
            n_warmup_epochs: Epochs of classification-only training before mask training.
            clf_weight: Teacher classification loss coefficient.
            pos_weight: Student (positive/rationale) loss coefficient.
            comp_weight: Complement loss coefficient.
            reg_weight: Regularization loss coefficient.
        """
        super().__init__()
        self.encoder = encoder
        d_model = encoder.config.d_model
        self.num_labels = num_labels
        self.n_warmup_epochs = n_warmup_epochs
        self.clf_weight = clf_weight
        self.pos_weight = pos_weight
        self.comp_weight = comp_weight
        self.reg_weight = reg_weight

        # Label Attention + classifier
        self.label_attn = LabelAttention(d_model, num_labels)

        # Rationale head: produces (sigma, weight) per [SENT] per label
        self.rationale_head = nn.Linear(d_model, 2 * num_labels)

        # Frozen copy of LAAT for Student/Complement evaluation
        # (only LAAT is frozen; encoder is NOT deepcopied — soft masking
        #  operates on cached sent_vectors, no encoder re-forward needed)
        self.frozen_label_attn = None

    def extract_sent_anchors(self, hidden_states, keep_ids):
        """Extract [SENT] anchor vectors from HDT encoder output.

        [SENT] anchors are tokens where keep_ids[0]==1 AND keep_ids[1]==1.
        These are the CLS tokens at the start of each sentence.

        Args:
            hidden_states: [batch, seq_len, d_model]
            keep_ids: list of 3 tensors, each [batch, seq_len]

        Returns:
            padded_vectors: [batch, max_K, d_model] padded sentence vectors
            sent_mask: [batch, max_K] boolean mask (True = valid sentence)
            sent_counts: list of int, number of sentences per sample
        """
        batch_size = hidden_states.size(0)
        d_model = hidden_states.size(2)

        # Find [SENT] positions: keep_ids[0]==1 AND keep_ids[1]==1
        anchor_mask = (keep_ids[0] == 1) & (keep_ids[1] == 1)  # [batch, seq_len]

        # Extract per-sample
        vectors_list = []
        sent_counts = []
        for i in range(batch_size):
            mask_i = anchor_mask[i]  # [seq_len]
            vecs = hidden_states[i][mask_i]  # [K_i, d]
            vectors_list.append(vecs)
            sent_counts.append(vecs.size(0))

        # Pad to max_K
        max_K = max(sent_counts) if sent_counts else 1
        padded = torch.zeros(batch_size, max_K, d_model, device=hidden_states.device)
        sent_mask = torch.zeros(batch_size, max_K, dtype=torch.bool, device=hidden_states.device)

        for i, vecs in enumerate(vectors_list):
            K = vecs.size(0)
            if K > 0:
                padded[i, :K] = vecs
                sent_mask[i, :K] = True

        return padded, sent_mask, sent_counts

    def compute_marc_mask(self, sent_vectors, sent_mask, label_indices=None):
        """MaRC masking on [SENT] anchors.

        Adapted from RTP models.py:136-157.
        Produces per-sentence per-label continuous weights in [0, 1].

        When label_indices is provided (training), only computes mask for those
        labels to save memory. For full (3681 labels), this reduces the
        [batch, K, K, N] tensor from ~5GB to ~30MB.

        Args:
            sent_vectors: [batch, K, d_model]
            sent_mask: [batch, K] boolean
            label_indices: optional list of label indices to compute (for training).
                          If None, computes for all labels (inference).

        Returns:
            mask: [batch, K, N_sel] per-sentence per-label weights
            sigmas: [batch, K, N_sel]
            weights: [batch, K, N_sel]
        """
        batch_size, K, _ = sent_vectors.shape

        # Produce sigma and weight per [SENT] per label
        params = self.rationale_head(sent_vectors)  # [batch, K, 2*num_labels]
        all_sigmas = torch.exp(params[:, :, :self.num_labels]) + 1e-6  # [batch, K, num_labels]
        all_weights = params[:, :, self.num_labels:]  # [batch, K, num_labels]

        # Select only needed labels
        if label_indices is not None:
            sigmas = all_sigmas[:, :, label_indices]  # [batch, K, N_sel]
            weights = all_weights[:, :, label_indices]  # [batch, K, N_sel]
        else:
            sigmas = all_sigmas
            weights = all_weights

        N_sel = sigmas.size(2)

        # Distance matrix between [SENT] anchors (by position index)
        positions = torch.arange(K, device=sent_vectors.device).float()
        dist_sq = (positions.unsqueeze(1) - positions.unsqueeze(0)) ** 2  # [K, K]

        # Gaussian-weighted mask: [batch, K, K, N_sel] — now N_sel is small (~15 not 3681)
        dist_norm = dist_sq.unsqueeze(0).unsqueeze(-1) / sigmas.unsqueeze(1)  # [batch, K, K, N_sel]
        gaussian = torch.exp(-dist_norm)  # [batch, K, K, N_sel]
        weighted = gaussian * weights.unsqueeze(1)  # [batch, K, K, N_sel]
        mask = torch.sigmoid(weighted.sum(dim=2))  # [batch, K, N_sel]

        # Zero out padding positions
        mask = mask * sent_mask.unsqueeze(-1).float()

        return mask, sigmas, weights

    def frozen_soft_forward(self, sent_vectors, sent_mask, mask_weights):
        """Evaluate masked [SENT] vectors through frozen Label Attention.

        Uses continuous mask weights (preserves gradient for rationale_head).
        The frozen label_attn parameters provide a stable evaluation target,
        while gradients flow back through mask_weights to rationale_head.

        Args:
            sent_vectors: [batch, K, d] from live encoder (detached)
            sent_mask: [batch, K] boolean
            mask_weights: [batch, K] continuous weights in [0,1] (HAS gradient)

        Returns:
            logits: [batch, num_labels]
        """
        # Soft-mask the sentence vectors (gradient flows through mask_weights)
        # Detach sent_vectors so gradients only flow through mask_weights
        weighted_vecs = sent_vectors.detach() * mask_weights.unsqueeze(-1)  # [batch, K, d]

        # Use frozen label attention (no grad for its parameters)
        # but mask_weights gradient flows through weighted_vecs
        logits, _ = self.frozen_label_attn(weighted_vecs, sent_mask)

        return logits

    def forward(self, input_ids, keep_ids, hash_ids, position_ids,
                labels=None, **kwargs):
        """Full forward pass.

        Args:
            labels: [batch, num_labels] multi-hot. If provided (training),
                    MaRC mask is only computed for GT codes to save memory.
                    If None (inference), computed for all codes.

        Returns:
            dict with: logits, mask, sent_vectors, sent_mask, sigmas, weights,
                       attn_weights, label_indices
        """
        # 1. HDT encoder
        encoder_output = self.encoder(
            input_ids=input_ids,
            keep_ids=keep_ids,
            hash_ids=hash_ids,
            position_ids=position_ids,
        )
        hidden_states = encoder_output.last_hidden_state  # [batch, seq_len, d]

        # 2. Extract [SENT] anchors
        sent_vectors, sent_mask, sent_counts = self.extract_sent_anchors(
            hidden_states, keep_ids
        )

        # 3. Label Attention → classification (Teacher)
        logits, attn_weights = self.label_attn(sent_vectors, sent_mask)

        # 4. MaRC mask for evidence
        # Training: only compute for GT codes (saves memory for full code list)
        # Inference: compute for all codes
        label_indices = None
        if labels is not None:
            # Collect all active label indices across the batch
            label_indices = labels.sum(dim=0).nonzero(as_tuple=True)[0]  # unique GT codes in batch
            if len(label_indices) == 0:
                # Dummy index to prevent full-label OOM (extremely rare all-negative batch)
                label_indices = torch.tensor([0], dtype=torch.long, device=labels.device)

        mask, sigmas, weights = self.compute_marc_mask(
            sent_vectors, sent_mask, label_indices=label_indices
        )

        return {
            "logits": logits,          # [batch, num_labels]
            "mask": mask,              # [batch, K, N_sel] (N_sel = GT codes or all)
            "sent_vectors": sent_vectors,  # [batch, K, d]
            "sent_mask": sent_mask,    # [batch, K]
            "sent_counts": sent_counts,
            "sigmas": sigmas,          # [batch, K, N_sel]
            "weights": weights,        # [batch, K, N_sel]
            "attn_weights": attn_weights,  # [batch, num_labels, K]
            "label_indices": label_indices,  # which labels mask was computed for
        }

    def compute_training_loss(self, output, labels, epoch, **kwargs):
        """Three-player game loss with soft masking (gradient-preserving).

        Adapted from RTP models.py:77-133.
        Uses continuous MaRC mask weights (not binarized) to maintain
        gradient flow to rationale_head.

        Args:
            output: dict from forward()
            labels: [batch, num_labels] multi-hot
            epoch: current epoch number
        """
        logits = output["logits"]  # [batch, N]

        # === Teacher: full context classification ===
        loss_clf = self.clf_weight * F.binary_cross_entropy_with_logits(logits, labels)

        if epoch < self.n_warmup_epochs:
            return {"loss": loss_clf, "loss_clf": loss_clf.item()}

        total_loss = loss_clf
        mask = output["mask"]  # [batch, K, N_sel] - continuous, has gradient
        sent_vectors = output["sent_vectors"]  # [batch, K, d]
        sent_mask = output["sent_mask"]  # [batch, K]
        label_indices = output["label_indices"]  # which labels mask was computed for
        batch_size = logits.size(0)

        # Build mapping: global label idx → mask column idx
        if label_indices is not None:
            idx_map = {int(li): i for i, li in enumerate(label_indices)}
        else:
            idx_map = None  # mask has all labels

        loss_pos = torch.tensor(0.0, device=logits.device)
        loss_comp = torch.tensor(0.0, device=logits.device)
        n_active = 0

        for b in range(batch_size):
            active_labels = labels[b].nonzero(as_tuple=True)[0]
            if len(active_labels) == 0:
                continue

            K = sent_mask[b].sum().int().item()
            if K == 0:
                continue

            for label_idx in active_labels:
                label_idx_int = int(label_idx)
                # Map global label index to mask column index
                if idx_map is not None:
                    if label_idx_int not in idx_map:
                        continue
                    mask_col = idx_map[label_idx_int]
                else:
                    mask_col = label_idx_int

                m = mask[b, :, mask_col]  # [max_K] continuous weights, HAS gradient

                # === Student: soft-masked [SENT] must predict correctly ===
                pos_logits = self.frozen_soft_forward(
                    sent_vectors[b:b+1], sent_mask[b:b+1], m.unsqueeze(0),
                )
                pos_prob = torch.sigmoid(pos_logits[0, label_idx]) * 0.9999 + 0.00005
                loss_pos = loss_pos + self.pos_weight * (-torch.log(pos_prob))

                # === Complement: (1-mask) weighted [SENT] must NOT predict ===
                comp_logits = self.frozen_soft_forward(
                    sent_vectors[b:b+1], sent_mask[b:b+1], (1 - m).unsqueeze(0),
                )
                comp_prob = torch.sigmoid(comp_logits[0, label_idx])
                loss_comp = loss_comp + self.comp_weight * F.relu(comp_prob - 0.4)

                n_active += 1

        if n_active > 0:
            total_loss = total_loss + (loss_pos + loss_comp) / n_active

        # === Regularization ===
        reg_loss = self.compute_regularization_loss(output, labels)
        total_loss = total_loss + self.reg_weight * reg_loss

        return {
            "loss": total_loss,
            "loss_clf": loss_clf.item(),
            "loss_pos": loss_pos.item() / max(n_active, 1),
            "loss_comp": loss_comp.item() / max(n_active, 1),
            "loss_reg": reg_loss.item(),
        }

    def compute_regularization_loss(self, output, labels):
        """Regularization adapted from RTP models.py:169-188.

        Note: weights/sigmas may have N_sel columns (GT codes only),
        not num_labels columns. All indexing uses N_sel dimensions directly.
        """
        weights = output["weights"]  # [batch, K, N_sel]
        sigmas = output["sigmas"]    # [batch, K, N_sel]
        sent_mask = output["sent_mask"]  # [batch, K]

        batch_size = weights.size(0)
        total_reg = torch.tensor(0.0, device=weights.device)

        for b in range(batch_size):
            K = sent_mask[b].sum().int().item()
            if K <= 1:
                continue

            w = weights[b, :K]  # [K, N_sel]
            s = sigmas[b, :K]   # [K, N_sel]

            # All columns in w are already GT-only (filtered in compute_marc_mask)
            # So regularize all of them, no need to index by active labels
            # L2 sparsity
            total_reg = total_reg + 0.2 * w.pow(2).mean()

            # L1 sparsity
            total_reg = total_reg + 0.001 * w.abs().mean()

            # Sigma anchor around 3
            total_reg = total_reg + 0.02 * (s - 3).pow(2).mean()

            # Total Variation (contiguity)
            total_reg = total_reg + 0.05 * (w[1:] - w[:-1]).pow(2).mean()

        return total_reg / batch_size

    def parameters_updated(self):
        """Update frozen LAAT copy after optimizer step.

        Only LAAT is deepcopied (small). Encoder is NOT copied —
        Student/Complement use cached sent_vectors via soft masking.
        """
        self.frozen_label_attn = copy.deepcopy(self.label_attn)
        for param in self.frozen_label_attn.parameters():
            param.requires_grad = False
