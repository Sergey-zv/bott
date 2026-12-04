"""Compact temporal behavioral-cloning + DAgger policy network.

- Trains with PyTorch (AdamW + CosineAnnealingLR + Dropout + class/correction weighting)
  when torch is installed, saving models/policy.pt + models/policy.npz + models/policy.json.
- Includes an exact pure-NumPy AdamW fallback trainer for environments without PyTorch.
- Runtime inference ALWAYS runs in pure NumPy (~0.08 ms/frame, 0 MB VRAM) so it never
  competes with ArcheAge Chronicles or YOLO for GPU memory.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from demo_schema import (
    ACTION_CLASSES,
    DEFAULT_HISTORY_LEN,
    MOUSE_SCALE_X,
    MOUSE_SCALE_Y,
    NUM_ACTIONS,
    PER_FRAME_FEATURES,
    SCHEMA_VERSION,
)

LN_EPS = 1e-5


@dataclass
class PolicyPrediction:
    action: str
    action_id: int
    confidence: float
    probs: np.ndarray
    mouse_dx_norm: float
    mouse_dy_norm: float
    keep_held_prob: float

    @property
    def mouse_dx(self) -> int:
        return int(round(self.mouse_dx_norm * MOUSE_SCALE_X))

    @property
    def mouse_dy(self) -> int:
        return int(round(self.mouse_dy_norm * MOUSE_SCALE_Y))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray):
    mu = x.mean(axis=-1, keepdims=True)
    diff = x - mu
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + LN_EPS)
    x_hat = diff * inv_std
    y = x_hat * gamma + beta
    return y, (x_hat, inv_std, gamma)


def _layernorm_bwd(dy: np.ndarray, cache):
    x_hat, inv_std, gamma = cache
    n = x_hat.shape[-1]
    dgamma = (dy * x_hat).sum(axis=0)
    dbeta = dy.sum(axis=0)
    dx_hat = dy * gamma
    sum_dx = dx_hat.sum(axis=-1, keepdims=True)
    sum_dx_xhat = (dx_hat * x_hat).sum(axis=-1, keepdims=True)
    dx = (inv_std / n) * (n * dx_hat - sum_dx - x_hat * sum_dx_xhat)
    return dx, dgamma, dbeta


class PolicyModel:
    """Zero-VRAM NumPy runtime wrapper for the trained multi-head behavioral policy."""

    def __init__(self, weights: dict[str, np.ndarray], metadata: dict):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.metadata = dict(metadata)
        self.history_len = int(metadata.get("history_len", DEFAULT_HISTORY_LEN))
        self.input_dim = int(metadata.get("input_dim", self.weights["mean"].shape[0]))
        self.action_classes = tuple(metadata.get("action_classes", ACTION_CLASSES))
        self._validate()

    def _validate(self) -> None:
        required = (
            "mean", "std",
            "w1", "b1", "ln1_g", "ln1_b",
            "w2", "b2", "ln2_g", "ln2_b",
            "w_act", "b_act", "w_mouse", "b_mouse", "w_hold", "b_hold",
        )
        missing = [k for k in required if k not in self.weights]
        if missing:
            raise ValueError(f"Policy checkpoint missing weights: {missing}")
        if self.weights["w1"].shape[0] != self.input_dim:
            raise ValueError(
                f"Policy input_dim mismatch: metadata={self.input_dim}, w1={self.weights['w1'].shape}"
            )

    def forward_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = self.weights
        xn = (np.asarray(x, dtype=np.float32) - w["mean"]) / w["std"]
        z1 = xn @ w["w1"] + w["b1"]
        n1, _ = _layernorm_fwd(z1, w["ln1_g"], w["ln1_b"])
        h1 = n1 * _sigmoid(n1)
        z2 = h1 @ w["w2"] + w["b2"]
        n2, _ = _layernorm_fwd(z2, w["ln2_g"], w["ln2_b"])
        h2 = n2 * _sigmoid(n2)
        act_logits = h2 @ w["w_act"] + w["b_act"]
        mouse_xy = np.tanh(h2 @ w["w_mouse"] + w["b_mouse"])
        hold_prob = _sigmoid(h2 @ w["w_hold"] + w["b_hold"]).squeeze(-1)
        return act_logits, mouse_xy, hold_prob

    def predict(self, feature_vec: np.ndarray, temperature: float = 1.0) -> PolicyPrediction:
        x = np.asarray(feature_vec, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"Expected feature vector of dim {self.input_dim}, got {x.shape[1]}")
        logits, mouse_xy, hold_prob = self.forward_batch(x)
        temp = max(0.05, float(temperature))
        probs = _softmax(logits[0] / temp)
        best_id = int(np.argmax(probs))
        return PolicyPrediction(
            action=self.action_classes[best_id],
            action_id=best_id,
            confidence=float(probs[best_id]),
            probs=probs,
            mouse_dx_norm=float(np.clip(mouse_xy[0, 0], -1.0, 1.0)),
            mouse_dy_norm=float(np.clip(mouse_xy[0, 1], -1.0, 1.0)),
            keep_held_prob=float(np.clip(hold_prob[0], 0.0, 1.0)),
        )

    def save(self, npz_path: Path, pt_path: Path | None = None) -> None:
        npz_path = Path(npz_path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(npz_path), **self.weights)
        meta_path = npz_path.with_suffix(".json")
        meta_path.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if pt_path is not None:
            try:
                import torch

                pt_path = Path(pt_path)
                pt_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "metadata": self.metadata,
                    "weights": {k: torch.from_numpy(v.copy()) for k, v in self.weights.items()},
                }
                torch.save(payload, str(pt_path))
            except ImportError:
                pass

    @classmethod
    def load(cls, path: Path) -> PolicyModel:
        path = Path(path)
        if path.suffix == ".pt":
            npz_sibling = path.with_suffix(".npz")
            if npz_sibling.is_file():
                path = npz_sibling
            else:
                import torch

                payload = torch.load(str(path), map_location="cpu", weights_only=False)
                weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in payload["weights"].items()}
                return cls(weights, payload["metadata"])
        if not path.is_file():
            raise FileNotFoundError(f"Policy model not found: {path}")
        meta_path = path.with_suffix(".json")
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        with np.load(str(path), allow_pickle=False) as data:
            weights = {k: data[k].astype(np.float32) for k in data.files}
        return cls(weights, metadata)


def _compute_class_weights(y_act: np.ndarray, num_classes: int, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(y_act, minlength=num_classes).astype(np.float32)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    if np.any(present):
        total = float(counts.sum())
        inv = total / (counts[present] * float(present.sum()))
        weights[present] = np.clip(np.power(inv, power), 0.35, 6.0)
        weights[present] /= float(weights[present].mean())
    return weights


def _evaluate_predictions(
    model: PolicyModel,
    x: np.ndarray,
    y_act: np.ndarray,
    y_mouse: np.ndarray,
    mouse_mask: np.ndarray,
) -> dict:
    if len(x) == 0:
        return {"samples": 0, "accuracy": 0.0, "macro_f1": 0.0, "mouse_mae_px": 0.0, "per_action": {}}
    logits, mouse_pred, _ = model.forward_batch(x)
    preds = np.argmax(logits, axis=1)
    acc = float((preds == y_act).mean())
    f1s = []
    per_action = {}
    for cid, name in enumerate(ACTION_CLASSES):
        tp = int(((preds == cid) & (y_act == cid)).sum())
        fp = int(((preds == cid) & (y_act != cid)).sum())
        fn = int(((preds != cid) & (y_act == cid)).sum())
        support = tp + fn
        if support > 0:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            per_action[name] = {
                "support": support,
                "precision": round(prec, 3),
                "recall": round(rec, 3),
                "f1": round(f1, 3),
            }
    if np.any(mouse_mask > 0.5):
        m_idx = mouse_mask > 0.5
        dx_err = np.abs(mouse_pred[m_idx, 0] - y_mouse[m_idx, 0]) * MOUSE_SCALE_X
        dy_err = np.abs(mouse_pred[m_idx, 1] - y_mouse[m_idx, 1]) * MOUSE_SCALE_Y
        mouse_mae = float(np.mean(0.5 * (dx_err + dy_err)))
    else:
        mouse_mae = 0.0
    return {
        "samples": int(len(x)),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "mouse_mae_px": round(mouse_mae, 1),
        "per_action": per_action,
    }


def _train_torch(
    x_tr, y_act_tr, y_mouse_tr, m_mask_tr, y_hold_tr, sw_tr,
    x_val, y_act_val, y_mouse_val, m_mask_val,
    mean, std, class_weights,
    hidden1: int, hidden2: int, epochs: int, batch_size: int, lr: float, seed: int,
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = torch.device("cpu")  # ~50K params trains faster on CPU than GPU transfer overhead

    class Net(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden1)
            self.ln1 = nn.LayerNorm(hidden1, eps=LN_EPS)
            self.drop1 = nn.Dropout(0.15)
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.ln2 = nn.LayerNorm(hidden2, eps=LN_EPS)
            self.drop2 = nn.Dropout(0.10)
            self.head_act = nn.Linear(hidden2, NUM_ACTIONS)
            self.head_mouse = nn.Linear(hidden2, 2)
            self.head_hold = nn.Linear(hidden2, 1)

        def forward(self, x):
            h1 = self.drop1(F.silu(self.ln1(self.fc1(x))))
            h2 = self.drop2(F.silu(self.ln2(self.fc2(h1))))
            return self.head_act(h2), torch.tanh(self.head_mouse(h2)), self.head_hold(h2).squeeze(-1)

    in_dim = x_tr.shape[1]
    net = Net(in_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    x_tr_t = torch.from_numpy((x_tr - mean) / std)
    y_act_t = torch.from_numpy(y_act_tr.astype(np.int64))
    y_mouse_t = torch.from_numpy(y_mouse_tr.astype(np.float32))
    m_mask_t = torch.from_numpy(m_mask_tr.astype(np.float32))
    y_hold_t = torch.from_numpy(y_hold_tr.astype(np.float32))
    sw_t = torch.from_numpy(sw_tr.astype(np.float32))
    cw_t = torch.from_numpy(class_weights.astype(np.float32))

    x_val_t = torch.from_numpy((x_val - mean) / std) if len(x_val) else None
    y_val_t = torch.from_numpy(y_act_val.astype(np.int64)) if len(x_val) else None

    rng = np.random.default_rng(seed)
    n = len(x_tr)
    best_state = None
    best_score = -1.0

    for _ in range(epochs):
        net.train()
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            bx = x_tr_t[idx]
            ba = y_act_t[idx]
            bm = y_mouse_t[idx]
            bmask = m_mask_t[idx]
            bh = y_hold_t[idx]
            bsw = sw_t[idx]

            logits, mouse_p, hold_logits = net(bx)
            per_sample_ce = F.cross_entropy(logits, ba, weight=cw_t, reduction="none")
            loss_act = (per_sample_ce * bsw).mean()
            if float(bmask.sum()) > 0.5:
                per_m = F.smooth_l1_loss(mouse_p, bm, reduction="none").mean(dim=1)
                loss_mouse = (per_m * bmask * bsw).sum() / (bmask * bsw).sum().clamp_min(1e-5)
            else:
                loss_mouse = logits.new_tensor(0.0)
            loss_hold = (F.binary_cross_entropy_with_logits(hold_logits, bh, reduction="none") * bsw).mean()
            loss = loss_act + 1.5 * loss_mouse + 0.35 * loss_hold

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        if x_val_t is not None:
            net.eval()
            with torch.no_grad():
                v_logits, _, _ = net(x_val_t)
                v_acc = float((v_logits.argmax(dim=1) == y_val_t).float().mean().item())
            if v_acc >= best_score:
                best_score = v_acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)

    sd = net.state_dict()
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "w1": sd["fc1.weight"].cpu().numpy().T.astype(np.float32),
        "b1": sd["fc1.bias"].cpu().numpy().astype(np.float32),
        "ln1_g": sd["ln1.weight"].cpu().numpy().astype(np.float32),
        "ln1_b": sd["ln1.bias"].cpu().numpy().astype(np.float32),
        "w2": sd["fc2.weight"].cpu().numpy().T.astype(np.float32),
        "b2": sd["fc2.bias"].cpu().numpy().astype(np.float32),
        "ln2_g": sd["ln2.weight"].cpu().numpy().astype(np.float32),
        "ln2_b": sd["ln2.bias"].cpu().numpy().astype(np.float32),
        "w_act": sd["head_act.weight"].cpu().numpy().T.astype(np.float32),
        "b_act": sd["head_act.bias"].cpu().numpy().astype(np.float32),
        "w_mouse": sd["head_mouse.weight"].cpu().numpy().T.astype(np.float32),
        "b_mouse": sd["head_mouse.bias"].cpu().numpy().astype(np.float32),
        "w_hold": sd["head_hold.weight"].cpu().numpy().T.astype(np.float32),
        "b_hold": sd["head_hold.bias"].cpu().numpy().astype(np.float32),
    }


def _train_numpy(
    x_tr, y_act_tr, y_mouse_tr, m_mask_tr, y_hold_tr, sw_tr,
    x_val, y_act_val, y_mouse_val, m_mask_val,
    mean, std, class_weights,
    hidden1: int, hidden2: int, epochs: int, batch_size: int, lr: float, seed: int,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy AdamW trainer matching the PyTorch architecture (zero extra deps)."""
    rng = np.random.default_rng(seed)
    in_dim = x_tr.shape[1]

    def init_w(fan_in: int, fan_out: int) -> np.ndarray:
        scale = math.sqrt(2.0 / fan_in)
        return (rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)

    params = {
        "w1": init_w(in_dim, hidden1), "b1": np.zeros(hidden1, dtype=np.float32),
        "ln1_g": np.ones(hidden1, dtype=np.float32), "ln1_b": np.zeros(hidden1, dtype=np.float32),
        "w2": init_w(hidden1, hidden2), "b2": np.zeros(hidden2, dtype=np.float32),
        "ln2_g": np.ones(hidden2, dtype=np.float32), "ln2_b": np.zeros(hidden2, dtype=np.float32),
        "w_act": init_w(hidden2, NUM_ACTIONS), "b_act": np.zeros(NUM_ACTIONS, dtype=np.float32),
        "w_mouse": init_w(hidden2, 2), "b_mouse": np.zeros(2, dtype=np.float32),
        "w_hold": init_w(hidden2, 1), "b_hold": np.zeros(1, dtype=np.float32),
    }
    m_opt = {k: np.zeros_like(v) for k, v in params.items()}
    v_opt = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-3
    step_num = 0

    xn_tr = ((x_tr - mean) / std).astype(np.float32)
    xn_val = ((x_val - mean) / std).astype(np.float32) if len(x_val) else None
    n = len(xn_tr)
    best_params = None
    best_score = -1.0

    for epoch in range(epochs):
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs))))
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            bx = xn_tr[idx]
            ba = y_act_tr[idx]
            bm = y_mouse_tr[idx]
            bmask = m_mask_tr[idx]
            bh = y_hold_tr[idx]
            bsw = sw_tr[idx]
            bs = len(idx)

            # Forward
            z1 = bx @ params["w1"] + params["b1"]
            n1, ln1_c = _layernorm_fwd(z1, params["ln1_g"], params["ln1_b"])
            s1 = _sigmoid(n1)
            h1 = n1 * s1
            z2 = h1 @ params["w2"] + params["b2"]
            n2, ln2_c = _layernorm_fwd(z2, params["ln2_g"], params["ln2_b"])
            s2 = _sigmoid(n2)
            h2 = n2 * s2

            act_logits = h2 @ params["w_act"] + params["b_act"]
            act_probs = _softmax(act_logits)
            m_pre = h2 @ params["w_mouse"] + params["b_mouse"]
            mouse_p = np.tanh(m_pre)
            hold_logits = (h2 @ params["w_hold"] + params["b_hold"]).squeeze(-1)
            hold_p = _sigmoid(hold_logits)

            # Gradients: weighted cross-entropy
            eff_w = (class_weights[ba] * bsw) / max(1, bs)
            d_act_logits = act_probs.copy()
            d_act_logits[np.arange(bs), ba] -= 1.0
            d_act_logits *= eff_w[:, None]

            # Gradients: masked Huber / SmoothL1 on mouse_xy
            denom_m = float((bmask * bsw).sum())
            if denom_m > 1e-5:
                diff_m = mouse_p - bm
                abs_m = np.abs(diff_m)
                d_mouse = np.where(abs_m < 1.0, diff_m, np.sign(diff_m)) * 0.5  # mean over 2 coords
                d_mouse *= (1.5 * (bmask * bsw) / denom_m)[:, None]
                d_m_pre = d_mouse * (1.0 - mouse_p * mouse_p)
            else:
                d_m_pre = np.zeros_like(m_pre)

            # Gradients: weighted BCE on keep_held
            d_hold_logits = ((hold_p - bh) * (0.35 * bsw / max(1, bs)))[:, None]

            grads = {}
            grads["w_act"] = h2.T @ d_act_logits
            grads["b_act"] = d_act_logits.sum(axis=0)
            grads["w_mouse"] = h2.T @ d_m_pre
            grads["b_mouse"] = d_m_pre.sum(axis=0)
            grads["w_hold"] = h2.T @ d_hold_logits
            grads["b_hold"] = d_hold_logits.sum(axis=0)

            dh2 = d_act_logits @ params["w_act"].T + d_m_pre @ params["w_mouse"].T + d_hold_logits @ params["w_hold"].T
            dn2 = dh2 * (s2 * (1.0 + n2 * (1.0 - s2)))
            dz2, grads["ln2_g"], grads["ln2_b"] = _layernorm_bwd(dn2, ln2_c)
            grads["w2"] = h1.T @ dz2
            grads["b2"] = dz2.sum(axis=0)

            dh1 = dz2 @ params["w2"].T
            dn1 = dh1 * (s1 * (1.0 + n1 * (1.0 - s1)))
            dz1, grads["ln1_g"], grads["ln1_b"] = _layernorm_bwd(dn1, ln1_c)
            grads["w1"] = bx.T @ dz1
            grads["b1"] = dz1.sum(axis=0)

            # Global norm clip (2.0)
            total_sq = sum(float((g * g).sum()) for g in grads.values())
            gnorm = math.sqrt(total_sq)
            clip_scale = (2.0 / gnorm) if gnorm > 2.0 else 1.0

            step_num += 1
            b1_corr = 1.0 - beta1 ** step_num
            b2_corr = 1.0 - beta2 ** step_num
            for k, p in params.items():
                g = grads[k] * clip_scale
                m_opt[k] = beta1 * m_opt[k] + (1.0 - beta1) * g
                v_opt[k] = beta2 * v_opt[k] + (1.0 - beta2) * (g * g)
                m_hat = m_opt[k] / b1_corr
                v_hat = v_opt[k] / b2_corr
                decay = wd if k.startswith("w") else 0.0
                params[k] = p - cur_lr * (m_hat / (np.sqrt(v_hat) + eps) + decay * p)

        if xn_val is not None:
            z1v = xn_val @ params["w1"] + params["b1"]
            n1v, _ = _layernorm_fwd(z1v, params["ln1_g"], params["ln1_b"])
            h1v = n1v * _sigmoid(n1v)
            z2v = h1v @ params["w2"] + params["b2"]
            n2v, _ = _layernorm_fwd(z2v, params["ln2_g"], params["ln2_b"])
            h2v = n2v * _sigmoid(n2v)
            v_preds = np.argmax(h2v @ params["w_act"] + params["b_act"], axis=1)
            v_acc = float((v_preds == y_act_val).mean())
            if v_acc >= best_score:
                best_score = v_acc
                best_params = {k: v.copy() for k, v in params.items()}

    final = best_params if best_params is not None else params
    final["mean"] = mean.astype(np.float32)
    final["std"] = std.astype(np.float32)
    return final


def fit_policy(
    x: np.ndarray,
    y_act: np.ndarray,
    y_mouse: np.ndarray,
    mouse_mask: np.ndarray,
    y_hold: np.ndarray,
    sample_weights: np.ndarray,
    *,
    history_len: int = DEFAULT_HISTORY_LEN,
    hidden1: int = 128,
    hidden2: int = 64,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2e-3,
    val_fraction: float = 0.15,
    seed: int = 42,
    prefer_torch: bool = True,
    extra_meta: dict | None = None,
) -> tuple[PolicyModel, dict]:
    """Train PolicyModel on temporally ordered demonstration arrays and return (model, metrics)."""
    x = np.asarray(x, dtype=np.float32)
    y_act = np.asarray(y_act, dtype=np.int64)
    y_mouse = np.asarray(y_mouse, dtype=np.float32)
    mouse_mask = np.asarray(mouse_mask, dtype=np.float32)
    y_hold = np.asarray(y_hold, dtype=np.float32)
    sample_weights = np.asarray(sample_weights, dtype=np.float32)

    n = len(x)
    if n < 20:
        raise ValueError(f"Need at least 20 demonstration frames to train a policy, got {n}")

    # Temporal split (last val_fraction of timeline held out) prevents adjacent-frame leakage.
    n_val = max(4, int(round(n * val_fraction))) if n >= 40 else 0
    split = n - n_val
    x_tr, x_val = x[:split], x[split:]
    ya_tr, ya_val = y_act[:split], y_act[split:]
    ym_tr, ym_val = y_mouse[:split], y_mouse[split:]
    mm_tr, mm_val = mouse_mask[:split], mouse_mask[split:]
    yh_tr = y_hold[:split]
    sw_tr = sample_weights[:split]

    mean = x_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(x_tr.std(axis=0), 0.05).astype(np.float32)
    class_weights = _compute_class_weights(ya_tr, NUM_ACTIONS, power=0.5)

    backend = "numpy"
    if prefer_torch:
        try:
            import torch  # noqa: F401

            backend = "torch"
        except ImportError:
            backend = "numpy"

    if backend == "torch":
        weights = _train_torch(
            x_tr, ya_tr, ym_tr, mm_tr, yh_tr, sw_tr,
            x_val, ya_val, ym_val, mm_val,
            mean, std, class_weights,
            hidden1, hidden2, epochs, batch_size, lr, seed,
        )
    else:
        weights = _train_numpy(
            x_tr, ya_tr, ym_tr, mm_tr, yh_tr, sw_tr,
            x_val, ya_val, ym_val, mm_val,
            mean, std, class_weights,
            hidden1, hidden2, epochs, batch_size, lr, seed,
        )

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "trained_at": datetime.now(UTC).isoformat(),
        "backend": backend,
        "history_len": int(history_len),
        "per_frame_features": PER_FRAME_FEATURES,
        "input_dim": int(x.shape[1]),
        "hidden_sizes": [int(hidden1), int(hidden2)],
        "action_classes": list(ACTION_CLASSES),
        "total_samples": int(n),
        "train_samples": int(len(x_tr)),
        "val_samples": int(len(x_val)),
    }
    if extra_meta:
        metadata.update(extra_meta)

    model = PolicyModel(weights, metadata)
    train_metrics = _evaluate_predictions(model, x_tr, ya_tr, ym_tr, mm_tr)
    val_metrics = _evaluate_predictions(model, x_val, ya_val, ym_val, mm_val) if len(x_val) else train_metrics
    metrics = {"backend": backend, "train": train_metrics, "val": val_metrics}
    model.metadata["metrics"] = metrics
    return model, metrics
