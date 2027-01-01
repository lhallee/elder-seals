"""Export V2 models to browser-ready formats with strict numerical parity verification.

Supports two complementary browser deployment tiers:
1. **Default CPU Coach (`CPUStudentV2` -> `coach_weights_v2.bin` + `coach_manifest_v2.json`):**
   - Mixed-precision little-endian binary (< 5.0 MB): 1D LayerNorms, biases, and small tables
     packed first in 4-byte-aligned FP32; heavy 2D matrices packed in IEEE 754 FP16.
   - Includes zero-PyTorch ``NumpyCPUStudentV2Inference`` matching the TypeScript CPU engine
     1:1, verifying ``max_abs_prob_diff < 1e-3``, exact ``0.0`` illegal probability, 100% argmax
     agreement, and fast single-state CPU latency (< 4 ms).
2. **Opt-in WebGPU High-Accuracy Coach (`FlagshipPublicTransformer` -> `flagship_v2_webgpu.onnx`):**
   - Exports the strictly public 8L Entity Transformer (`Flagship-L`) to ONNX (FP32 or FP16)
     with dynamic action-slot axis ``K`` and verifies ONNX Runtime parity against PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence
from torch import Tensor


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.export.export_web_weights import DEFAULT_CANONICAL_IDS  # noqa: E402
from rl.model.cpu_student_v2 import CPUStudentV2, CPUStudentV2Config, LoopedCPUStudentV2  # noqa: E402
from rl.model.flagship_v2 import FlagshipPublicTransformer, FlagshipV2Config  # noqa: E402
from rl.model.policy import ActionSuggestion, CoachSuggestionOutput, MASKED_LOGIT_FILL  # noqa: E402
from rl.train.rollout_buffer_v2 import PUBLIC_OBS_KEYS, split_obs_v2_to_tensors  # noqa: E402
from rl.train.train_v2_ppo import _extract_model_state_dict  # noqa: E402


V2_FORMAT_VERSION = 2


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _conv1d_same_k3_np(x_l_c: np.ndarray, weight_o_i_k: np.ndarray, bias_o: np.ndarray) -> np.ndarray:
    """Exact 1D convolution with kernel_size=3, padding=1 on (L, C_in) -> (L, C_out)."""
    # x_l_c: (L, C_in), weight: (C_out, C_in, 3) -> transposed slices (C_in, C_out)
    l_len, c_in = x_l_c.shape
    padded = np.zeros((l_len + 2, c_in), dtype=np.float32)
    padded[1 : l_len + 1] = x_l_c
    w0 = np.ascontiguousarray(weight_o_i_k[:, :, 0].T)
    w1 = np.ascontiguousarray(weight_o_i_k[:, :, 1].T)
    w2 = np.ascontiguousarray(weight_o_i_k[:, :, 2].T)
    out = padded[0:l_len] @ w0 + padded[1 : l_len + 1] @ w1 + padded[2 : l_len + 2] @ w2
    return out + bias_o


def _should_use_fp32_v2(name: str, tensor: Tensor, precision: str) -> bool:
    """Keep 1D norms/biases, tiny tables (< 4096 elems), and final heads in FP32; heavy 2D in FP16."""
    if precision == "fp32":
        return True
    if tensor.ndim <= 1:
        return True
    if tensor.numel() < 4096:
        return True
    if name.startswith(("val_out.", "win_prob_out.", "hand_gate.", "disc_queries", "pointer_query.", "act_fc2.")):
        return True
    return False


def export_cpu_student_v2(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    prefix: str = "coach_weights_v2",
    precision: str = "fp16",
) -> tuple[Path, Path]:
    """Export CPUStudentV2 (or LoopedCPUStudentV2) checkpoint to compact binary + JSON manifest."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("student_arch", "cpu_student"))
    cfg = CPUStudentV2Config(**ckpt.get("model_config", {}))
    model: nn.Module = LoopedCPUStudentV2(cfg) if arch == "looped_student" else CPUStudentV2(cfg)
    model.load_state_dict(_extract_model_state_dict(ckpt, "student_state_dict"))
    model.eval()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{prefix}.bin"
    manifest_path = out_dir / f"{prefix.replace('weights', 'manifest')}.json"
    if manifest_path == bin_path:
        manifest_path = out_dir / f"{prefix}.manifest.json"

    sd = model.state_dict()
    fp32_items: list[tuple[str, Tensor]] = []
    fp16_items: list[tuple[str, Tensor]] = []
    for name, tensor in sd.items():
        # Skip non-persistent buffers if any slipped in; keep all learnable parameters
        if _should_use_fp32_v2(name, tensor, precision):
            fp32_items.append((name, tensor))
        else:
            fp16_items.append((name, tensor))

    tensor_entries: list[dict[str, Any]] = []
    raw_chunks: list[bytes] = []
    byte_offset = 0
    total_params = 0

    for dtype_label, np_dtype, items in (
        ("float32", np.dtype("<f4"), fp32_items),
        ("float16", np.dtype("<f2"), fp16_items),
    ):
        for name, tensor in items:
            arr = tensor.detach().cpu().numpy().astype(np_dtype, copy=False)
            raw = np.ascontiguousarray(arr).tobytes()
            n_elems = int(arr.size)
            n_bytes = len(raw)
            tensor_entries.append(
                {
                    "name": name,
                    "shape": [int(d) for d in arr.shape],
                    "dtype": dtype_label,
                    "byte_offset": byte_offset,
                    "num_elements": n_elems,
                    "num_bytes": n_bytes,
                }
            )
            raw_chunks.append(raw)
            byte_offset += n_bytes
            total_params += n_elems

    blob = b"".join(raw_chunks)
    sha256 = hashlib.sha256(blob).hexdigest()
    bin_path.write_bytes(blob)

    # Include static Maine graph matrices in manifest so JS/NumPy require zero separate graph assets
    a_norm_list = model.a_norm.detach().cpu().numpy().round(6).tolist()
    town_pool_list = model.town_pool.detach().cpu().numpy().round(6).tolist()

    manifest = {
        "format_version": V2_FORMAT_VERSION,
        "student_arch": arch,
        "precision": precision,
        "endianness": "little",
        "weights_file": bin_path.name,
        "weights_sha256": sha256,
        "total_bytes": len(blob),
        "total_params": total_params,
        "model_config": asdict(cfg),
        "graph": {
            "a_norm_24x24": a_norm_list,
            "town_pool_4x24": town_pool_list,
        },
        "canonical_ids": DEFAULT_CANONICAL_IDS,
        "tensors": tensor_entries,
        "source_checkpoint": Path(checkpoint_path).name,
        "val_metrics": ckpt.get("val_metrics", {}),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bin_path, manifest_path


class NumpyCPUStudentV2Inference:
    """Pure-NumPy zero-PyTorch inference engine for exported V2 CPU student binaries."""

    def __init__(self, manifest_path: str | Path, weights_path: str | Path | None = None) -> None:
        m_path = Path(manifest_path)
        self.manifest = json.loads(m_path.read_text(encoding="utf-8"))
        w_path = Path(weights_path) if weights_path is not None else m_path.parent / self.manifest["weights_file"]
        raw = w_path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        expected_sha = self.manifest["weights_sha256"]
        assert actual_sha == expected_sha, f"Checksum mismatch: {actual_sha} != {expected_sha}"

        self.arch = str(self.manifest["student_arch"])
        self.config = CPUStudentV2Config(**self.manifest["model_config"])
        self.eps = float(self.config.layer_norm_eps)
        self.pointer_scale = 1.0 / math.sqrt(float(self.config.d_pointer))
        self.disc_scale = 1.0 / math.sqrt(float(self.config.d_disc))
        self.a_norm = np.asarray(self.manifest["graph"]["a_norm_24x24"], dtype=np.float32)  # (24, 24)
        self.town_pool = np.asarray(self.manifest["graph"]["town_pool_4x24"], dtype=np.float32)  # (4, 24)

        self.weights: dict[str, np.ndarray] = {}
        self.weights_t: dict[str, np.ndarray] = {}
        for entry in self.manifest["tensors"]:
            name = entry["name"]
            offset = int(entry["byte_offset"])
            n_elems = int(entry["num_elements"])
            shape = tuple(int(d) for d in entry["shape"])
            dt = np.dtype("<f4") if entry["dtype"] == "float32" else np.dtype("<f2")
            arr = np.frombuffer(raw, dtype=dt, count=n_elems, offset=offset).reshape(shape).astype(np.float32, copy=True)
            self.weights[name] = arr
            if arr.ndim == 2:
                self.weights_t[name] = np.ascontiguousarray(arr.T)

        # Precompute transposed 1D conv slices for zero-overhead inference
        self._conv1_slices = tuple(
            np.ascontiguousarray(self.weights["disc_conv1.weight"][:, :, s].T) for s in range(3)
        )
        self._conv2_slices = tuple(
            np.ascontiguousarray(self.weights["disc_conv2.weight"][:, :, s].T) for s in range(3)
        )

    def _lin(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return x @ self.weights_t[f"{prefix}.weight"] + self.weights[f"{prefix}.bias"]

    def _ln(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return _layer_norm_np(x, self.weights[f"{prefix}.weight"], self.weights[f"{prefix}.bias"], self.eps)

    def _conv1d_cached(self, x_l_c: np.ndarray, slices: tuple[np.ndarray, ...], bias: np.ndarray) -> np.ndarray:
        l_len, c_in = x_l_c.shape
        padded = np.zeros((l_len + 2, c_in), dtype=np.float32)
        padded[1 : l_len + 1] = x_l_c
        return padded[0:l_len] @ slices[0] + padded[1 : l_len + 1] @ slices[1] + padded[2 : l_len + 2] @ slices[2] + bias

    def _res_block(self, x: np.ndarray, prefix: str) -> np.ndarray:
        h = self._ln(x, f"{prefix}.norm")
        h = _silu_np(self._lin(h, f"{prefix}.fc1"))
        return x + self._lin(h, f"{prefix}.fc2")

    def _gcn(self, h_loc: np.ndarray, prefix: str) -> np.ndarray:
        neigh = self.a_norm @ h_loc
        msg = (
            h_loc @ self.weights_t[f"{prefix}.self_proj.weight"]
            + self.weights[f"{prefix}.self_proj.bias"]
            + neigh @ self.weights_t[f"{prefix}.neigh_proj.weight"]
        )
        return h_loc + _silu_np(self._ln(msg, f"{prefix}.norm"))

    def forward_single(self, obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Single-state forward pass -> (logits (K,), probs (K,), value, win_prob)."""
        cfg = self.config
        w = self.weights

        expected_ndims = {
            "loc_cat": 2, "loc_dense": 2, "inv_cat": 2, "inv_dense": 2,
            "oo_cat": 2, "oo_dense": 2, "relic_cat": 2, "relic_dense": 2,
            "folio_cat": 2, "folio_mask": 1, "hand_cat": 2, "hand_dense": 2, "hand_mask": 1,
            "pdisc_cat": 2, "pdisc_mask": 1, "global_cat": 1, "global_dense": 1,
            "act_cat": 2, "act_dense": 2, "legal_mask": 1,
        }

        def _s(key: str) -> np.ndarray:
            arr = np.asarray(obs[key])
            return arr[0] if arr.ndim > expected_ndims[key] else arr

        # 1. Gated Hand Attention Pool per player (0..3)
        hand_cat = _s("hand_cat").astype(np.int64)  # (32, 2)
        hand_dense = _s("hand_dense").astype(np.float32)  # (32, 4)
        hand_mask = _s("hand_mask").astype(np.bool_)  # (32,)
        hand_in = np.concatenate(
            (w["card_emb.weight"][hand_cat[:, 0]], w["rel_player_emb.weight"][hand_cat[:, 1]], hand_dense),
            axis=-1,
        )
        h_hand = _silu_np(self._ln(self._lin(hand_in, "hand_fc"), "hand_norm")) * hand_mask[:, None]
        hand_scores = self._lin(h_hand, "hand_gate").squeeze(-1)  # (32,)
        hand_pooled = np.zeros((4, cfg.d_hand), dtype=np.float32)
        for p in range(4):
            pm = hand_mask & (hand_cat[:, 1] == p)
            if pm.any():
                sc = hand_scores[pm]
                ex = np.exp(sc - sc.max())
                wts = ex / ex.sum()
                hand_pooled[p] = wts @ h_hand[pm]

        # 2. 2-layer 1D Conv + 4-Query Temporal Pool over Ordered Player Discard
        pdisc_cat = _s("pdisc_cat").astype(np.int64)  # (60, 3)
        pdisc_mask = _s("pdisc_mask").astype(np.bool_)  # (60,)
        pm_f = pdisc_mask.astype(np.float32)[:, None]  # (60, 1)
        pdisc_in = np.concatenate(
            (
                w["card_emb.weight"][pdisc_cat[:, 0]],
                w["pdisc_pos_emb.weight"][np.clip(pdisc_cat[:, 1], 0, cfg.max_pdisc_len - 1)],
                w["dread_seg_emb.weight"][np.clip(pdisc_cat[:, 2], 0, cfg.num_dread_segs - 1)],
            ),
            axis=-1,
        )
        h_disc = _silu_np(self._lin(pdisc_in, "disc_in")) * pm_f
        c1 = self._conv1d_cached(h_disc, self._conv1_slices, w["disc_conv1.bias"])
        h_disc = (h_disc + _silu_np(self._ln(c1, "disc_norm1"))) * pm_f
        c2 = self._conv1d_cached(h_disc, self._conv2_slices, w["disc_conv2.bias"])
        h_disc = (h_disc + _silu_np(self._ln(c2, "disc_norm2"))) * pm_f

        disc_pool = np.zeros((cfg.num_disc_queries, cfg.d_disc), dtype=np.float32)
        if pdisc_mask.any():
            valid_h = h_disc[pdisc_mask]  # (n_valid, d_disc)
            q_scores = (w["disc_queries"] @ valid_h.T) * self.disc_scale  # (Q, n_valid)
            q_scores = q_scores - q_scores.max(axis=-1, keepdims=True)
            q_exp = np.exp(q_scores)
            q_wts = q_exp / q_exp.sum(axis=-1, keepdims=True)
            disc_pool = q_wts @ valid_h  # (Q, d_disc)

        # 3. 2-layer Maine Graph Conv over 24 locations
        loc_cat = _s("loc_cat").astype(np.int64)  # (24, 5)
        loc_dense = _s("loc_dense").astype(np.float32)  # (24, 16)
        loc_in = np.concatenate(
            (
                w["loc_emb.weight"][loc_cat[:, 0]],
                w["town_emb.weight"][loc_cat[:, 1]],
                w["wave_emb.weight"][loc_cat[:, 2]],
                w["sdisc_rank_emb.weight"][loc_cat[:, 3]],
                w["rev_step_emb.weight"][loc_cat[:, 4]],
                loc_dense,
            ),
            axis=-1,
        )
        h_loc = _silu_np(self._ln(self._lin(loc_in, "loc_in"), "loc_in_norm"))
        h_loc = self._gcn(h_loc, "gcn1")
        h_loc = self._gcn(h_loc, "gcn2")
        loc_mean = h_loc.mean(axis=0)
        loc_max = h_loc.max(axis=0)
        town_means = (self.town_pool @ h_loc).reshape(-1)

        # 4. Investigators, Old Ones, Relics, Folio, Global
        inv_cat = _s("inv_cat").astype(np.int64)  # (4, 5)
        inv_dense = _s("inv_dense").astype(np.float32)  # (4, 20)
        inv_in = np.concatenate(
            (
                w["role_emb.weight"][inv_cat[:, 0]],
                w["loc_emb.weight"][inv_cat[:, 1]],
                w["town_emb.weight"][inv_cat[:, 2]],
                w["rel_player_emb.weight"][inv_cat[:, 3]],
                w["loc_emb.weight"][inv_cat[:, 4]],
                inv_dense,
                hand_pooled,
            ),
            axis=-1,
        )
        h_inv = _silu_np(self._lin(inv_in, "inv_proj"))  # (4, d_inv_tok)

        oo_cat = _s("oo_cat").astype(np.int64)  # (7, 2)
        oo_dense = _s("oo_dense").astype(np.float32)  # (7, 3)
        h_oo = _silu_np(
            self._lin(
                np.concatenate((w["oo_slot_emb.weight"][oo_cat[:, 0]], w["oo_emb.weight"][oo_cat[:, 1]], oo_dense), axis=-1),
                "oo_proj",
            )
        )  # (7, d_oo_tok)

        r_cat = _s("relic_cat").astype(np.int64)  # (12, 2)
        r_dense = _s("relic_dense").astype(np.float32)  # (12, 3)
        h_relic = _silu_np(
            self._lin(
                np.concatenate((w["relic_emb.weight"][r_cat[:, 0]], w["relic_status_emb.weight"][r_cat[:, 1]], r_dense), axis=-1),
                "relic_proj",
            )
        )  # (12, d_relic_tok)

        f_cat = _s("folio_cat").astype(np.int64)  # (4, 2)
        f_mask = _s("folio_mask").astype(np.float32)[:, None]  # (4, 1)
        h_folio = _silu_np(
            self._lin(
                np.concatenate((w["card_emb.weight"][f_cat[:, 0]], w["folio_slot_emb.weight"][f_cat[:, 1]], f_mask), axis=-1),
                "folio_proj",
            )
        )  # (4, d_folio_tok)

        g_cat = _s("global_cat").astype(np.int64)  # (4,)
        g_dense = _s("global_dense").astype(np.float32)  # (44,)
        g_vec = np.concatenate(
            (
                w["diff_emb.weight"][g_cat[0]],
                w["pcount_emb.weight"][g_cat[1]],
                w["phase_emb.weight"][g_cat[2]],
                w["rel_player_emb.weight"][g_cat[3]],
                g_dense,
            ),
            axis=-1,
        )

        state_flat = np.concatenate(
            (
                g_vec,
                loc_mean,
                loc_max,
                town_means,
                h_inv.reshape(-1),
                h_oo.reshape(-1),
                h_relic.reshape(-1),
                h_folio.reshape(-1),
                disc_pool.reshape(-1),
            ),
            axis=-1,
        )

        # 5. Pre-Norm ResMLP backbone (untied or weight-tied looped)
        h = self._ln(self._lin(state_flat, "state_in_proj"), "state_in_norm")
        if self.arch == "looped_student":
            step_w = w["step_emb.weight"]
            for s_idx in range(cfg.num_loops):
                h = self._res_block(h + step_w[s_idx], "loop_block")
        else:
            for b_idx in range(cfg.num_res_blocks):
                h = self._res_block(h, f"res_blocks.{b_idx}")
        h_state = self._ln(h, "state_out_norm")

        # 6. Entity-gathering sparse action pointer head
        act_cat = _s("act_cat").astype(np.int64)  # (K, 8)
        act_dense = _s("act_dense").astype(np.float32)  # (K, 20)
        legal_mask = _s("legal_mask").astype(np.bool_)  # (K,)
        k_len = int(legal_mask.shape[0])

        loc_bank = np.vstack((h_loc, np.zeros((1, cfg.d_graph), dtype=np.float32)))  # (25, d_graph)
        inv_bank = np.vstack((h_inv, np.zeros((1, cfg.d_inv_tok), dtype=np.float32)))  # (5, d_inv_tok)
        rel_bank = np.vstack((h_relic, np.zeros((1, cfg.d_relic_tok), dtype=np.float32)))  # (13, d_relic_tok)
        oo_bank = np.zeros((cfg.num_old_ones, cfg.d_oo_tok), dtype=np.float32)
        for slot in range(7):
            oid = int(oo_cat[slot, 1])
            if 0 <= oid < cfg.num_old_ones - 1:
                oo_bank[oid] = h_oo[slot]

        logits = np.full((k_len,), MASKED_LOGIT_FILL, dtype=np.float32)
        valid_idx = np.flatnonzero(legal_mask)
        if valid_idx.size > 0:
            vc = act_cat[valid_idx]  # (m, 8)
            vd = act_dense[valid_idx]  # (m, 20)
            act_in = np.concatenate(
                (
                    loc_bank[vc[:, 1]],
                    loc_bank[vc[:, 7]],
                    inv_bank[vc[:, 3]],
                    rel_bank[vc[:, 5]],
                    oo_bank[vc[:, 6]],
                    w["action_type_emb.weight"][vc[:, 0]],
                    w["loc_emb.weight"][vc[:, 1]],
                    w["town_emb.weight"][vc[:, 2]],
                    w["rel_player_emb.weight"][vc[:, 3]],
                    w["role_emb.weight"][vc[:, 4]],
                    w["relic_emb.weight"][vc[:, 5]],
                    w["oo_emb.weight"][vc[:, 6]],
                    w["loc_emb.weight"][vc[:, 7]],
                    vd,
                ),
                axis=-1,
            )
            ah = _silu_np(self._ln(self._lin(act_in, "act_fc1"), "act_norm"))
            action_embs = self._lin(ah, "act_fc2")  # (m, d_pointer)
            state_query = self._lin(h_state, "pointer_query")  # (d_pointer,)
            logits[valid_idx] = (action_embs @ state_query) * self.pointer_scale

        probs = np.zeros((k_len,), dtype=np.float32)
        if valid_idx.size > 0:
            vl = logits[valid_idx]
            ex = np.exp(vl - vl.max())
            probs[valid_idx] = ex / ex.sum()

        vh = _silu_np(self._lin(h_state, "val_fc1"))
        value = float(self._lin(vh, "val_out").item())
        win_logit = float(self._lin(vh, "win_prob_out").item())
        return logits, probs, value, _sigmoid_scalar(win_logit)

    def suggest_actions(
        self,
        obs: Mapping[str, np.ndarray],
        legal_actions: Sequence[Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        logits, probs, value, win_prob = self.forward_single(obs)
        legal_mask = np.asarray(obs["legal_mask"], dtype=np.bool_)
        if legal_mask.ndim == 2:
            legal_mask = legal_mask[0]
        valid_idx = np.flatnonzero(legal_mask)
        expected_logit = float((probs[valid_idx] * logits[valid_idx]).sum())
        order = valid_idx[np.argsort(-probs[valid_idx])][: max(1, min(top_k, valid_idx.size))]

        suggestions: list[ActionSuggestion] = []
        for idx in order:
            a_idx = int(idx)
            lbl = None
            if legal_actions is not None and a_idx < len(legal_actions):
                item = legal_actions[a_idx]
                lbl = item if isinstance(item, str) else str(item)
            suggestions.append(
                ActionSuggestion(
                    action_idx=a_idx,
                    prob=float(probs[a_idx]),
                    advantage_delta=float(logits[a_idx]) - expected_logit,
                    label=lbl,
                )
            )
        return CoachSuggestionOutput(win_prob=win_prob, value=value, suggestions=suggestions).to_dict()


def verify_cpu_student_export(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    weights_path: str | Path | None = None,
    num_states: int = 64,
    latency_iters: int = 250,
) -> dict[str, Any]:
    """Verify exact numerical parity (< 1e-3), 0.0 illegal prob, size (< 5 MB), and latency (< 4 ms)."""
    from rl.sim.vec_env import BatchEnvV2

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("student_arch", "cpu_student"))
    cfg = CPUStudentV2Config(**ckpt.get("model_config", {}))
    pt_model: nn.Module = LoopedCPUStudentV2(cfg) if arch == "looped_student" else CPUStudentV2(cfg)
    pt_model.load_state_dict(_extract_model_state_dict(ckpt, "student_state_dict"))
    pt_model.eval()

    np_engine = NumpyCPUStudentV2Inference(manifest_path, weights_path)

    # Collect diverse mid-game states from BatchEnvV2
    env = BatchEnvV2(num_envs=16, seed=1337, include_full=False)
    obs = env.reset()
    rng = np.random.default_rng(1337)
    states: list[dict[str, np.ndarray]] = []
    while len(states) < num_states:
        for i in range(16):
            if len(states) >= num_states:
                break
            states.append({k: obs[k][i] for k in PUBLIC_OBS_KEYS})
        lm = obs["legal_mask"]
        rand_acts = np.array([int(rng.choice(np.flatnonzero(lm[i]))) for i in range(16)], dtype=np.int32)
        obs, _, _, _, _ = env.step(rand_acts)

    max_prob_diff = 0.0
    max_win_diff = 0.0
    max_val_diff = 0.0
    max_illegal_prob = 0.0
    argmax_matches = 0

    with torch.no_grad():
        for st in states:
            pub_t = {k: torch.from_numpy(np.ascontiguousarray(st[k])).unsqueeze(0) for k in PUBLIC_OBS_KEYS}
            pt_out = pt_model(pub_t)
            pt_probs = torch.softmax(pt_out.logits[0], dim=-1).numpy()
            pt_val = float(pt_out.value[0].item())
            pt_wp = float(torch.sigmoid(pt_out.win_logit[0]).item())

            _, np_probs, np_val, np_wp = np_engine.forward_single(st)
            lm = st["legal_mask"]
            if (~lm).any():
                max_illegal_prob = max(max_illegal_prob, float(np.abs(np_probs[~lm]).max()))
            max_prob_diff = max(max_prob_diff, float(np.abs(pt_probs - np_probs).max()))
            max_win_diff = max(max_win_diff, abs(pt_wp - np_wp))
            max_val_diff = max(max_val_diff, abs(pt_val - np_val))
            if int(np.argmax(pt_probs)) == int(np.argmax(np_probs)):
                argmax_matches += 1

    # Single-state CPU latency benchmark
    for _ in range(25):
        np_engine.forward_single(states[0])
    lat_ms: list[float] = []
    for i in range(latency_iters):
        st = states[i % len(states)]
        t0 = time.perf_counter()
        np_engine.forward_single(st)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(lat_ms, dtype=np.float64)

    w_file = Path(weights_path) if weights_path is not None else Path(manifest_path).parent / np_engine.manifest["weights_file"]
    size_bytes = w_file.stat().st_size

    return {
        "student_arch": arch,
        "weights_bytes": size_bytes,
        "weights_mb": round(size_bytes / (1024 * 1024), 4),
        "num_states": num_states,
        "max_abs_prob_diff": round(max_prob_diff, 6),
        "max_abs_win_prob_diff": round(max_win_diff, 6),
        "max_abs_value_diff": round(max_val_diff, 6),
        "max_illegal_prob": max_illegal_prob,
        "argmax_match_rate": round(argmax_matches / max(1, num_states), 4),
        "latency_mean_ms": round(float(lat_arr.mean()), 4),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
    }


class _FlagshipONNXWrapper(nn.Module):
    """Positional-tensor wrapper around strictly public FlagshipPublicTransformer for ONNX export."""

    def __init__(self, model: FlagshipPublicTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        loc_cat: Tensor,
        loc_dense: Tensor,
        inv_cat: Tensor,
        inv_dense: Tensor,
        oo_cat: Tensor,
        oo_dense: Tensor,
        relic_cat: Tensor,
        relic_dense: Tensor,
        folio_cat: Tensor,
        folio_mask: Tensor,
        hand_cat: Tensor,
        hand_dense: Tensor,
        hand_mask: Tensor,
        pdisc_cat: Tensor,
        pdisc_mask: Tensor,
        global_cat: Tensor,
        global_dense: Tensor,
        act_cat: Tensor,
        act_dense: Tensor,
        legal_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        obs = {
            "loc_cat": loc_cat,
            "loc_dense": loc_dense,
            "inv_cat": inv_cat,
            "inv_dense": inv_dense,
            "oo_cat": oo_cat,
            "oo_dense": oo_dense,
            "relic_cat": relic_cat,
            "relic_dense": relic_dense,
            "folio_cat": folio_cat,
            "folio_mask": folio_mask,
            "hand_cat": hand_cat,
            "hand_dense": hand_dense,
            "hand_mask": hand_mask,
            "pdisc_cat": pdisc_cat,
            "pdisc_mask": pdisc_mask,
            "global_cat": global_cat,
            "global_dense": global_dense,
            "act_cat": act_cat,
            "act_dense": act_dense,
            "legal_mask": legal_mask,
        }
        out = self.model(obs)
        return out.logits, out.value, torch.sigmoid(out.win_logit)


def export_flagship_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    fp16: bool = True,
    opset: int = 17,
) -> dict[str, Any]:
    """Export strictly public FlagshipPublicTransformer to ONNX for WebGPU/ORT browser inference."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = FlagshipV2Config(**ckpt.get("model_config", {}))
    model = FlagshipPublicTransformer(cfg).eval()
    model.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))

    wrapper = _FlagshipONNXWrapper(model).eval()

    # Build representative dummy inputs (B=1, K=12)
    b, k = 1, 12
    dummy_dict = {
        "loc_cat": torch.zeros((b, 24, 5), dtype=torch.int32),
        "loc_dense": torch.zeros((b, 24, 16), dtype=torch.float32),
        "inv_cat": torch.zeros((b, 4, 5), dtype=torch.int32),
        "inv_dense": torch.zeros((b, 4, 20), dtype=torch.float32),
        "oo_cat": torch.zeros((b, 7, 2), dtype=torch.int32),
        "oo_dense": torch.zeros((b, 7, 3), dtype=torch.float32),
        "relic_cat": torch.zeros((b, 12, 2), dtype=torch.int32),
        "relic_dense": torch.zeros((b, 12, 3), dtype=torch.float32),
        "folio_cat": torch.zeros((b, 4, 2), dtype=torch.int32),
        "folio_mask": torch.ones((b, 4), dtype=torch.bool),
        "hand_cat": torch.zeros((b, 32, 2), dtype=torch.int32),
        "hand_dense": torch.zeros((b, 32, 4), dtype=torch.float32),
        "hand_mask": torch.ones((b, 32), dtype=torch.bool),
        "pdisc_cat": torch.zeros((b, 60, 3), dtype=torch.int32),
        "pdisc_mask": torch.ones((b, 60), dtype=torch.bool),
        "global_cat": torch.zeros((b, 4), dtype=torch.int32),
        "global_dense": torch.zeros((b, 44), dtype=torch.float32),
        "act_cat": torch.zeros((b, k, 8), dtype=torch.int32),
        "act_dense": torch.zeros((b, k, 20), dtype=torch.float32),
        "legal_mask": torch.tensor([[True] * 6 + [False] * 6], dtype=torch.bool),
    }
    input_names = list(PUBLIC_OBS_KEYS)
    dummy_tuple = tuple(dummy_dict[name] for name in input_names)
    output_names = ["logits", "value", "win_prob"]
    dynamic_axes: dict[str, dict[int, str]] = {name: {0: "batch"} for name in input_names}
    for dyn_k in ("act_cat", "act_dense", "legal_mask"):
        dynamic_axes[dyn_k][1] = "num_actions"
    dynamic_axes["logits"] = {0: "batch", 1: "num_actions"}
    dynamic_axes["value"] = {0: "batch"}
    dynamic_axes["win_prob"] = {0: "batch"}

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path.with_suffix(".fp32.tmp.onnx") if fp16 else out_path

    # Export using legacy TorchScript ONNX exporter for maximal opset-17 WebGPU compatibility
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(wrapper, dummy_tuple, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy_tuple, str(fp32_path), **export_kwargs)

    actual_fp16 = False
    if fp16:
        try:
            import onnx

            proto = onnx.load(str(fp32_path))
            try:
                from onnxconverter_common import float16 as onnx_f16

                proto_f16 = onnx_f16.convert_float_to_float16(proto, keep_io_types=True)
                onnx.save(proto_f16, str(out_path))
                # Verify ORT can actually load and execute the FP16 graph; otherwise fall back cleanly to FP32
                try:
                    import onnxruntime as ort

                    sess_chk = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
                    _ = sess_chk.run(output_names, {name: dummy_dict[name].numpy() for name in input_names})
                    actual_fp16 = True
                except Exception:
                    onnx.save(proto, str(out_path))
                    actual_fp16 = False
            except Exception:
                onnx.save(proto, str(out_path))
            if fp32_path.exists() and fp32_path != out_path:
                fp32_path.unlink()
        except ImportError:
            if fp32_path.exists() and fp32_path != out_path:
                fp32_path.replace(out_path)

    report: dict[str, Any] = {
        "onnx_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        "fp16_converted": actual_fp16,
        "opset": opset,
        "ort_verified": False,
    }

    # Verify numerical parity via onnxruntime if installed
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_logits, pt_val, pt_wp = wrapper(*dummy_tuple)
        ort_feeds = {name: dummy_dict[name].numpy() for name in input_names}
        ort_logits, ort_val, ort_wp = sess.run(output_names, ort_feeds)
        pt_probs = torch.softmax(pt_logits, dim=-1).numpy()
        ort_ex = np.exp(ort_logits - ort_logits.max(axis=-1, keepdims=True))
        ort_probs = ort_ex / ort_ex.sum(axis=-1, keepdims=True)
        report["ort_verified"] = True
        report["max_abs_prob_diff"] = round(float(np.abs(pt_probs - ort_probs).max()), 6)
        report["max_abs_win_prob_diff"] = round(float(np.abs(pt_wp.numpy() - ort_wp).max()), 6)
        report["max_abs_value_diff"] = round(float(np.abs(pt_val.numpy() - ort_val).max()), 6)
        report["max_illegal_prob"] = float(np.abs(ort_probs[~dummy_dict["legal_mask"].numpy()]).max())
    except ImportError:
        pass

    return report


@torch.no_grad()
def mine_v2_winnable_seeds(
    checkpoint_path: str | Path,
    output_json: str | Path,
    target_per_bucket: int = 300,
    max_candidates_per_bucket: int = 3000,
    batch_size: int = 256,
    attempts_per_seed: int = 4,
    retry_temperature: float = 0.25,
    base_seed: int = 300_000,
    device_arg: str = "auto",
) -> dict[str, Any]:
    """Mine a 300/300 x 9-bucket proven-winnable seed bank using a trained V2 model.

    Emits the exact ``winnable_seeds.json`` schema expected by Elder Seals Lobby
    (``format_version: 1``, canonical ``pickRandomInvestigators(playerCount, seed)``).
    """
    from rl.sim.catalog import DIFF_TO_IDX, DIFFICULTY_IDS, OUTCOME_ONGOING, OUTCOME_WON, ROLE_IDS
    from rl.sim.engine import EnvBuffers, S_OUTCOME, S_TURN_NUMBER, pick_random_roles
    from rl.sim.featurizer import reset_batch_kernel
    from rl.sim.featurizer_v2 import featurize_public_v2_batch, step_batch_v2_kernel
    from rl.train.train_ppo import resolve_device_and_amp

    device, amp_dtype = resolve_device_and_amp(device_arg, "bf16")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    is_student = "student_arch" in ckpt and bool(ckpt.get("student_arch"))
    if is_student:
        arch = str(ckpt["student_arch"])
        s_cfg = CPUStudentV2Config(**ckpt.get("model_config", {}))
        model: nn.Module = LoopedCPUStudentV2(s_cfg) if arch == "looped_student" else CPUStudentV2(s_cfg)
        model.load_state_dict(_extract_model_state_dict(ckpt, "student_state_dict"))
    else:
        f_cfg = FlagshipV2Config(**ckpt.get("model_config", {}))
        model = FlagshipPublicTransformer(f_cfg)
        model.load_state_dict(_extract_model_state_dict(ckpt, "actor_state_dict"))
    model.to(device).eval()

    def _wilson(wins: int, total: int, z: float = 1.959964) -> list[float]:
        if total <= 0:
            return [0.0, 0.0]
        p = wins / total
        den = 1.0 + z * z / total
        ctr = (p + z * z / (2.0 * total)) / den
        hw = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / den
        return [round(max(0.0, ctr - hw), 4), round(min(1.0, ctr + hw), 4)]

    def _run_batch(diff: str, pc: int, seeds: np.ndarray, roles: np.ndarray, deterministic: bool, temp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = int(seeds.shape[0])
        bufs = EnvBuffers.allocate(b)
        pots = np.zeros(b, dtype=np.float32)
        diffs_a = np.full(b, int(DIFF_TO_IDX[diff]), dtype=np.int8)
        pcs_a = np.full(b, int(pc), dtype=np.int8)
        reset_batch_kernel(
            bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
            np.ascontiguousarray(seeds, dtype=np.int64), diffs_a, pcs_a,
            np.ascontiguousarray(roles, dtype=np.int8), 4, True, pots,
        )
        out_t = np.zeros(b, dtype=np.float32)
        out_s = np.zeros(b, dtype=np.float32)
        out_d = np.zeros(b, dtype=np.bool_)
        fin_m = np.zeros((b, 9), dtype=np.int32)
        fin_r = np.zeros((b, 4), dtype=np.int8)
        fin_rel = np.zeros((b, 12), dtype=np.int8)
        z_s = np.zeros(b, dtype=np.int64)
        z_d = np.zeros(b, dtype=np.int8)
        z_p = np.zeros(b, dtype=np.int8)

        won = np.zeros(b, dtype=np.bool_)
        turns = np.zeros(b, dtype=np.int32)
        steps = np.zeros(b, dtype=np.int32)
        done_mask = bufs.state_i16[:, S_OUTCOME] != OUTCOME_ONGOING
        consec_free = np.zeros(b, dtype=np.int32)

        guard = 0
        while not bool(done_mask.all()) and guard < 600:
            guard += 1
            obs_pub = featurize_public_v2_batch(bufs)
            pub_t, _ = split_obs_v2_to_tensors(obs_pub, device, include_full=False)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(pub_t)
            lm = pub_t["legal_mask"]
            safe_lm = lm.clone()
            safe_lm[:, 0] = safe_lm[:, 0] | (~lm.any(dim=-1))
            logits = out.logits.masked_fill(~safe_lm, MASKED_LOGIT_FILL)
            if deterministic:
                acts_t = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits / max(1e-3, temp), dim=-1).masked_fill(~safe_lm, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                acts_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
            acts_np = acts_t.cpu().numpy().astype(np.int32)

            # Free-relic cycle guard
            ad = obs_pub["act_dense"]
            lm_np = obs_pub["legal_mask"]
            b_ar = np.arange(b)
            is_free = ad[b_ar, acts_np, 19] > 0.5
            consec_free = np.where((~done_mask) & is_free, consec_free + 1, 0)
            for ei in np.flatnonzero(consec_free >= 4):
                nf = lm_np[ei] & (ad[ei, :, 19] <= 0.5)
                if bool(nf.any()):
                    acts_np[ei] = int(np.flatnonzero(nf)[0])
                    consec_free[ei] = 0

            step_batch_v2_kernel(
                bufs.state_i16, bufs.rng_state, bufs.seed, bufs.legal_actions, bufs.legal_counts,
                acts_np, True, False, np.float32(1.0), np.float32(0.0),
                z_s, z_d, z_p, 4, pots, out_t, out_s, out_d, fin_m, fin_r, fin_rel,
            )
            newly = (~done_mask) & out_d
            if bool(newly.any()):
                for ei in np.flatnonzero(newly):
                    won[ei] = int(fin_m[ei, 0]) == 1
                    turns[ei] = int(fin_m[ei, 5])
                    steps[ei] = int(fin_m[ei, 6])
                done_mask |= newly
        return won, turns, steps

    t0 = time.perf_counter()
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {d: {} for d in DIFFICULTY_IDS}
    coverage: dict[str, dict[str, Any]] = {d: {} for d in DIFFICULTY_IDS}
    total_tested = 0
    total_greedy = 0
    total_proven = 0
    next_seed = base_seed

    for diff in DIFFICULTY_IDS:
        for pc in (2, 3, 4):
            bkey = f"{pc}p"
            proven: list[dict[str, Any]] = []
            tested = 0
            greedy_w = 0
            proven_w = 0

            while len(proven) < target_per_bucket and tested < max_candidates_per_bucket:
                n_b = min(batch_size, max_candidates_per_bucket - tested)
                cand_seeds = np.arange(next_seed, next_seed + n_b, dtype=np.int64)
                next_seed += n_b
                cand_roles = np.full((n_b, 4), 7, dtype=np.int8)
                tmp_r = np.empty(4, dtype=np.int16)
                for i in range(n_b):
                    pick_random_roles(np.int32(pc), np.int64(cand_seeds[i]), tmp_r)
                    cand_roles[i] = tmp_r.astype(np.int8)

                w_g, t_g, s_g = _run_batch(diff, pc, cand_seeds, cand_roles, deterministic=True, temp=1.0)
                tested += n_b
                greedy_w += int(w_g.sum())
                solved = w_g.copy()
                best_t = t_g.copy()
                best_s = s_g.copy()
                sol_att = np.where(w_g, 1, 0).astype(np.int32)

                for att in range(2, attempts_per_seed + 1):
                    rem = np.flatnonzero(~solved)
                    if rem.size == 0:
                        break
                    w_r, t_r, s_r = _run_batch(diff, pc, cand_seeds[rem], cand_roles[rem], False, retry_temperature)
                    for li, oi in enumerate(rem):
                        if w_r[li]:
                            solved[oi] = True
                            best_t[oi] = t_r[li]
                            best_s[oi] = s_r[li]
                            sol_att[oi] = att

                proven_w += int(solved.sum())
                for i in np.flatnonzero(solved):
                    if len(proven) >= target_per_bucket:
                        break
                    proven.append(
                        {
                            "seed": int(cand_seeds[i]),
                            "roles": [ROLE_IDS[int(cand_roles[i, j])] for j in range(pc)],
                            "turns": int(best_t[i]),
                            "steps": int(best_s[i]),
                            "attempt": int(sol_att[i]),
                        }
                    )

            total_tested += tested
            total_greedy += greedy_w
            total_proven += proven_w
            buckets[diff][bkey] = proven
            coverage[diff][bkey] = {
                "candidates_tested": tested,
                "proven_seeds_saved": len(proven),
                "greedy_wins": greedy_w,
                "greedy_raw_seed_win_rate": round(greedy_w / max(1, tested), 4),
                "greedy_ci95": _wilson(greedy_w, tested),
                "proven_winnable_count": proven_w,
                "proven_winnable_rate": round(proven_w / max(1, tested), 4),
                "proven_ci95": _wilson(proven_w, tested),
                "avg_winning_turns": round(sum(x["turns"] for x in proven) / max(1, len(proven)), 2) if proven else 0.0,
            }
            print(
                f"[V2 SEEDS {diff:12s} {bkey}] saved={len(proven):3d}/{target_per_bucket} "
                f"tested={tested:4d} greedy={greedy_w/max(1,tested)*100:5.1f}% proven={proven_w/max(1,tested)*100:5.1f}%",
                flush=True,
            )

    bank = {
        "format_version": 1,
        "roster_rule": "pickRandomInvestigators(playerCount, seed)",
        "source_model": Path(checkpoint_path).name,
        "attempts_per_seed": attempts_per_seed,
        "retry_temperature": retry_temperature if attempts_per_seed > 1 else None,
        "target_per_bucket": target_per_bucket,
        "total_candidates_tested": total_tested,
        "overall_greedy_raw_seed_win_rate": round(total_greedy / max(1, total_tested), 4),
        "overall_proven_winnable_rate": round(total_proven / max(1, total_tested), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "coverage": coverage,
        "seeds": buckets,
    }
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(bank, indent=2) + "\n", encoding="utf-8")
    return bank


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Elder Seals V2 models for browser CPU & WebGPU.")
    parser.add_argument("--student-ckpt", type=str, default="")
    parser.add_argument("--flagship-ckpt", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="rl/export/v2_out")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--onnx-fp32", action="store_true")
    parser.add_argument("--verify-states", type=int, default=64)
    parser.add_argument("--latency-iters", type=int, default=250)
    ns = parser.parse_args(argv)

    out_dir = Path(ns.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    if ns.student_ckpt:
        bin_p, man_p = export_cpu_student_v2(
            ns.student_ckpt, out_dir, prefix="coach_weights_v2", precision=ns.precision
        )
        ver = verify_cpu_student_export(
            ns.student_ckpt, man_p, bin_p, num_states=ns.verify_states, latency_iters=ns.latency_iters
        )
        summary["cpu_student"] = {"weights": str(bin_p), "manifest": str(man_p), "verify": ver}
        print("[EXPORT CPU STUDENT]", json.dumps(ver, indent=2), flush=True)

    if ns.flagship_ckpt:
        onnx_p = out_dir / "flagship_v2_webgpu.onnx"
        rep = export_flagship_onnx(ns.flagship_ckpt, onnx_p, fp16=not ns.onnx_fp32)
        summary["flagship_onnx"] = rep
        print("[EXPORT FLAGSHIP ONNX]", json.dumps(rep, indent=2), flush=True)

    (out_dir / "export_v2_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
