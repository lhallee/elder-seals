"""Export trained PyTorch ElderSealsPolicy checkpoints to compact FP16 web weights.

Produces two browser-ready files:
- ``elder_seals_policy.fp16.bin``: contiguous little-endian IEEE 754 float16 weights (< 3 MB).
- ``elder_seals_policy.manifest.json``: model config, featurizer contract, canonical IDs,
  SHA-256 checksum, and byte offsets for every parameter tensor.

Also provides ``NumpyPolicyInference`` (zero-PyTorch reference implementation matching
the future TypeScript browser AI Coach 1:1) plus numerical parity (< 1e-3 max abs diff)
and single-state latency (< 2 ms) verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

# Single-state CPU inference is memory/dispatch bound; avoid 32-thread OpenBLAS spin-up overhead.
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.model.policy import (  # noqa: E402
    ElderSealsPolicy,
    LOC_TO_TOWN_MAP,
    MASKED_LOGIT_FILL,
    PolicyConfig,
    masked_categorical_stats,
)


FORMAT_VERSION = 1

DEFAULT_CANONICAL_IDS: dict[str, list[str]] = {
    "roles": [
        "investigator",
        "physician",
        "chauffeur",
        "slayer",
        "illusionist",
        "esotericist",
        "correspondent",
    ],
    "towns": ["portland", "bangor", "eastport", "bar_harbor"],
    "locations": [
        "union_station",
        "observatory_hill",
        "old_port_precinct",
        "portland_head_light",
        "custom_house_lodge",
        "munjoy_wharf",
        "kenduskeag_cafe",
        "sawmill_ruins",
        "cedar_chapel",
        "penobscot_inn",
        "timber_homestead",
        "caribou_bog",
        "quoddy_shipyard",
        "passamaquoddy_infirmary",
        "sardine_cannery",
        "old_sow_promenade",
        "tidewater_curios",
        "tidal_wharves",
        "acadia_pines",
        "jordan_pond_lodge",
        "harbor_fish_market",
        "thunder_hole_wharf",
        "criterion_theater",
        "bass_harbor_light",
    ],
    "old_ones": [
        "cthulhu",
        "azathoth",
        "atlach_nacha",
        "dagon",
        "hastur",
        "ithaqua",
        "nyarlathotep",
        "shub_niggurath",
        "shudde_mell",
        "tsathoggua",
        "yig",
        "yog_sothoth",
    ],
    "relics": [
        "beacon_lamp",
        "scrimshaw_idol",
        "granite_fetish",
        "bowdoin_folio",
        "granite_ward_stone",
        "mariners_sandglass",
        "fresnel_lens",
        "sigil_of_leng",
        "silver_harbor_key",
        "fog_bell_chime",
        "caulked_iron_box",
        "binnacle_mirror",
    ],
    "difficulties": ["introductory", "standard", "expert"],
    "player_counts": ["2", "3", "4"],
    "phase_prompts": [
        "actions",
        "draw",
        "summon",
        "game_over",
        "hand_limit_discard",
        "shoggoth_tie_break",
        "insane_seal_sanctuary",
        "atlach_nacha_choice",
        "shudde_mell_loss",
        "tsathoggua_discard",
        "bowdoin_folio_order",
        "between_dread_rising",
        "insane_illusionist_must_play_relic",
    ],
    "action_types": [
        "walk",
        "take_bus",
        "correspondent_bus_hop",
        "use_gate",
        "defeat_cultist",
        "defeat_shoggoth",
        "give_clue",
        "take_clue",
        "give_relic",
        "take_relic",
        "seal_gate",
        "esotericist_move_cultist",
        "esotericist_move_shoggoth",
        "esotericist_insane_move_cultists",
        "correspondent_insane_recover_clue",
        "play_relic",
        "end_actions",
        "advance_draw",
        "continue_after_dread_rising",
        "advance_summon",
        "resolve_hand_limit_discard",
        "resolve_shoggoth_tie_break",
        "resolve_insane_sanctuary",
        "resolve_atlach_nacha",
        "resolve_shudde_mell",
        "resolve_tsathoggua",
        "resolve_folio_order",
    ],
}


@dataclass(frozen=True)
class ExportReport:
    """Summary of exported artifact sizes, parity error, and CPU latency."""

    weights_path: str
    manifest_path: str
    total_params: int
    binary_bytes: int
    binary_mb: float
    sha256: str
    max_abs_prob_diff: float
    max_abs_win_prob_diff: float
    max_abs_value_diff: float
    max_illegal_prob: float
    argmax_match_rate: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    passed_size_gate: bool
    passed_parity_gate: bool
    passed_latency_gate: bool


def _silu_np(x: np.ndarray) -> np.ndarray:
    # x: (...) float32
    return x / (1.0 + np.exp(-x))


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    # x: (..., d) float32; weight: (d,); bias: (d,)
    mean = x.mean(axis=-1, keepdims=True)  # (..., 1)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)  # (..., 1)
    normed = (x - mean) / np.sqrt(var + eps)  # (..., d)
    return normed * weight + bias  # (..., d)


def _linear_np(x: np.ndarray, weight_t: np.ndarray, bias: np.ndarray) -> np.ndarray:
    # x: (..., d_in); weight_t: (d_in, d_out) contiguous; bias: (d_out,)
    return x @ weight_t + bias  # (..., d_out)


class NumpyPolicyInference:
    """Pure-NumPy FP16-loaded reference engine mirroring future browser TS inference 1:1."""

    def __init__(self, manifest_path: str | Path, weights_path: str | Path | None = None) -> None:
        m_path = Path(manifest_path)
        self.manifest: dict[str, Any] = json.loads(m_path.read_text(encoding="utf-8"))
        self.config = PolicyConfig.from_dict(self.manifest["config"])
        self.loc_to_town = np.asarray(self.manifest["loc_to_town"], dtype=np.int32)  # (25,)
        self.pointer_scale: float = 1.0 / math.sqrt(self.config.d_pointer)

        w_path = Path(weights_path) if weights_path is not None else m_path.parent / self.manifest["weights_file"]
        raw_bytes = w_path.read_bytes()
        expected_sha = self.manifest.get("sha256")
        if expected_sha:
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            assert actual_sha == expected_sha, f"Weight checksum mismatch: {actual_sha} != {expected_sha}"

        # Decode packed weights once on load into float32 arrays (identical to browser Float32Array decode).
        self.weights: dict[str, np.ndarray] = {}
        for entry in self.manifest["tensors"]:
            start = int(entry["byte_offset"])
            length = int(entry["byte_length"])
            shape = tuple(int(dim) for dim in entry["shape"])
            dtype_str = str(entry.get("dtype", "float16"))
            if dtype_str == "float32":
                arr = np.frombuffer(raw_bytes, dtype="<f4", count=length // 4, offset=start).reshape(shape)
                self.weights[entry["name"]] = arr.astype(np.float32, copy=True)
            elif dtype_str == "float16":
                arr = np.frombuffer(raw_bytes, dtype="<f2", count=length // 2, offset=start).reshape(shape)
                self.weights[entry["name"]] = arr.astype(np.float32, copy=True)
            else:
                raise ValueError(f"Unsupported tensor dtype in manifest: {dtype_str!r}")

        # Pre-bind hot tensor references for minimal Python dispatch overhead.
        w = self.weights
        self._role_emb = w["role_emb.weight"]  # (8, d_role)
        self._loc_emb = w["loc_emb.weight"]  # (25, d_loc)
        self._town_emb = w["town_emb.weight"]  # (5, d_town)
        self._old_one_emb = w["old_one_emb.weight"]  # (13, d_old)
        self._relic_emb = w["relic_emb.weight"]  # (13, d_relic)
        self._relic_table_active = self._relic_emb[: self.config.player_relic_mask_len]  # (12, d_relic)
        self._diff_emb = w["difficulty_emb.weight"]  # (3, d_meta)
        self._pcount_emb = w["player_count_emb.weight"]  # (3, d_meta)
        self._phase_emb = w["phase_emb.weight"]  # (16, d_phase)
        self._action_type_emb = w["action_type_emb.weight"]  # (28, d_act_type)
        self._rel_player_emb = w["rel_player_emb.weight"]  # (5, d_relp)

        # Pre-transpose linear weight matrices into contiguous (d_in, d_out) layout once on load.
        self._state_in_w_t = np.ascontiguousarray(w["state_in_proj.weight"].T)
        self._state_in_b = w["state_in_proj.bias"]
        self._state_in_nw = w["state_in_norm.weight"]
        self._state_in_nb = w["state_in_norm.bias"]
        self._state_out_nw = w["state_out_norm.weight"]
        self._state_out_nb = w["state_out_norm.bias"]
        self._value_fc1_w_t = np.ascontiguousarray(w["value_fc1.weight"].T)
        self._value_fc1_b = w["value_fc1.bias"]
        self._value_out_w_t = np.ascontiguousarray(w["value_out.weight"].T)
        self._value_out_b = w["value_out.bias"]
        self._win_prob_w_t = np.ascontiguousarray(w["win_prob_out.weight"].T)
        self._win_prob_b = w["win_prob_out.bias"]
        self._action_fc1_w_t = np.ascontiguousarray(w["action_fc1.weight"].T)
        self._action_fc1_b = w["action_fc1.bias"]
        self._action_nw = w["action_norm.weight"]
        self._action_nb = w["action_norm.bias"]
        self._action_fc2_w_t = np.ascontiguousarray(w["action_fc2.weight"].T)
        self._action_fc2_b = w["action_fc2.bias"]
        self._pointer_q_w_t = np.ascontiguousarray(w["pointer_query.weight"].T)
        self._pointer_q_b = w["pointer_query.bias"]

        self._res_params: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx in range(self.config.num_res_blocks):
            prefix = f"res_blocks.{idx}"
            self._res_params.append(
                (
                    w[f"{prefix}.norm.weight"],
                    w[f"{prefix}.norm.bias"],
                    np.ascontiguousarray(w[f"{prefix}.fc1.weight"].T),
                    w[f"{prefix}.fc1.bias"],
                    np.ascontiguousarray(w[f"{prefix}.fc2.weight"].T),
                    w[f"{prefix}.fc2.bias"],
                )
            )

    def forward_single(
        self,
        state_cat: np.ndarray,
        state_dense: np.ndarray,
        action_cat: np.ndarray,
        action_dense: np.ndarray,
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Single-state forward pass returning (logits, probs, value, win_prob)."""
        # state_cat: (18,) int; state_dense: (d_s,) float32
        # action_cat: (k, 7) int; action_dense: (k, d_a) float32; legal_mask: (k,) bool
        cfg = self.config
        w = self.weights
        eps = cfg.layer_norm_eps

        sc = np.asarray(state_cat, dtype=np.int32)  # (18,)
        sd = np.asarray(state_dense, dtype=np.float32)  # (d_s,)
        ac = np.asarray(action_cat, dtype=np.int32)  # (k, 7)
        ad = np.asarray(action_dense, dtype=np.float32)  # (k, d_a)
        mask = np.asarray(legal_mask, dtype=np.bool_)  # (k,)
        k = mask.shape[0]

        role_ids = sc[0:4]  # (4,)
        loc_ids = sc[4:8]  # (4,)
        town_ids = self.loc_to_town[loc_ids]  # (4,)
        old_one_ids = sc[8:15]  # (7,)

        e_roles = self._role_emb[role_ids].reshape(-1)  # (4*d_role,)
        e_locs = self._loc_emb[loc_ids].reshape(-1)  # (4*d_loc,)
        e_towns = self._town_emb[town_ids].reshape(-1)  # (4*d_town,)
        e_old_ones = self._old_one_emb[old_one_ids].reshape(-1)  # (7*d_old,)

        p_start = cfg.player_block_offset
        p_end = p_start + 4 * cfg.player_block_stride
        player_block = sd[p_start:p_end].reshape(4, cfg.player_block_stride)  # (4, 22)
        r_start = cfg.player_relic_mask_local_offset
        r_end = r_start + cfg.player_relic_mask_len
        relic_masks = player_block[:, r_start:r_end]  # (4, 12)
        e_held_relics = (relic_masks @ self._relic_table_active).reshape(-1)  # (4*d_relic,)

        e_diff = self._diff_emb[sc[15]]  # (d_meta,)
        e_pcount = self._pcount_emb[sc[16]]  # (d_meta,)
        e_phase = self._phase_emb[sc[17]]  # (d_phase,)

        state_in = np.concatenate(
            (e_roles, e_locs, e_towns, e_old_ones, e_held_relics, e_diff, e_pcount, e_phase, sd),
            axis=0,
        )  # (state_input_dim,)

        h = _linear_np(state_in, self._state_in_w_t, self._state_in_b)  # (d_model,)
        h = _layer_norm_np(h, self._state_in_nw, self._state_in_nb, eps)  # (d_model,)
        for nw, nb, w1_t, b1, w2_t, b2 in self._res_params:
            r = _layer_norm_np(h, nw, nb, eps)  # (d_model,)
            r = _silu_np(_linear_np(r, w1_t, b1))  # (d_ff,)
            h = h + _linear_np(r, w2_t, b2)  # (d_model,)
        h_state = _layer_norm_np(h, self._state_out_nw, self._state_out_nb, eps)  # (d_model,)

        v_hidden = _silu_np(_linear_np(h_state, self._value_fc1_w_t, self._value_fc1_b))  # (d_val,)
        value = float(_linear_np(v_hidden, self._value_out_w_t, self._value_out_b)[0])
        win_logit = float(_linear_np(v_hidden, self._win_prob_w_t, self._win_prob_b)[0])
        win_prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, win_logit))))

        # Sparse valid-action scoring
        valid_idx = np.flatnonzero(mask)  # (m,)
        assert valid_idx.size > 0, "State must have at least one legal action"
        vc = ac[valid_idx]  # (m, 7)
        vd = ad[valid_idx]  # (m, d_a)

        role_ext = np.array([role_ids[0], role_ids[1], role_ids[2], role_ids[3], cfg.num_roles - 1], dtype=np.int32)
        target_role_ids = role_ext[vc[:, 3]]  # (m,)

        action_in = np.concatenate(
            (
                self._action_type_emb[vc[:, 0]],  # (m, d_act_type)
                self._loc_emb[vc[:, 1]],  # (m, d_loc)
                self._town_emb[vc[:, 2]],  # (m, d_town)
                self._rel_player_emb[vc[:, 3]],  # (m, d_relp)
                self._role_emb[target_role_ids],  # (m, d_role)
                self._relic_emb[vc[:, 4]],  # (m, d_relic)
                self._old_one_emb[vc[:, 5]],  # (m, d_old)
                self._loc_emb[vc[:, 6]],  # (m, d_loc)
                vd,  # (m, d_a)
            ),
            axis=-1,
        )  # (m, action_input_dim)

        ah = _linear_np(action_in, self._action_fc1_w_t, self._action_fc1_b)  # (m, d_model)
        ah = _silu_np(_layer_norm_np(ah, self._action_nw, self._action_nb, eps))  # (m, d_model)
        action_embs = _linear_np(ah, self._action_fc2_w_t, self._action_fc2_b)  # (m, d_pointer)

        state_query = _linear_np(h_state, self._pointer_q_w_t, self._pointer_q_b)  # (d_pointer,)
        valid_logits = (action_embs @ state_query) * self.pointer_scale  # (m,)

        logits = np.full((k,), MASKED_LOGIT_FILL, dtype=np.float32)  # (k,)
        logits[valid_idx] = valid_logits

        # Numerically stable masked softmax strictly over valid indices
        shifted = valid_logits - np.max(valid_logits)  # (m,)
        exps = np.exp(shifted)  # (m,)
        valid_probs = exps / np.sum(exps)  # (m,)
        probs = np.zeros((k,), dtype=np.float32)  # (k,)
        probs[valid_idx] = valid_probs
        return logits, probs, value, win_prob

    def suggest_actions(
        self,
        obs: Mapping[str, np.ndarray],
        legal_actions: Sequence[Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Drop-in pure-NumPy AI Coach API matching ElderSealsPolicy.suggest_actions."""
        state_cat = np.asarray(obs["state_cat"])
        state_dense = np.asarray(obs["state_dense"])
        action_cat = np.asarray(obs["action_cat"])
        action_dense = np.asarray(obs["action_dense"])
        legal_mask = np.asarray(obs["legal_mask"], dtype=np.bool_)

        if state_cat.ndim == 2:
            state_cat = state_cat[0]
            state_dense = state_dense[0]
            action_cat = action_cat[0]
            action_dense = action_dense[0]
            legal_mask = legal_mask[0]

        logits, probs, value, win_prob = self.forward_single(
            state_cat,
            state_dense,
            action_cat,
            action_dense,
            legal_mask,
        )
        valid_idx = np.flatnonzero(legal_mask)
        expected_logit = float(np.sum(probs[valid_idx] * logits[valid_idx]))
        order = valid_idx[np.argsort(-probs[valid_idx])]
        k_take = min(max(1, top_k), int(order.size))

        suggestions: list[dict[str, Any]] = []
        for action_idx_raw in order[:k_take]:
            action_idx = int(action_idx_raw)
            entry: dict[str, Any] = {
                "action_idx": action_idx,
                "prob": float(probs[action_idx]),
                "advantage_delta": float(logits[action_idx]) - expected_logit,
            }
            if legal_actions is not None and action_idx < len(legal_actions):
                item = legal_actions[action_idx]
                entry["label"] = item if isinstance(item, str) else str(item)
            suggestions.append(entry)

        return {
            "win_prob": win_prob,
            "value": value,
            "suggestions": suggestions,
        }


def load_policy_from_checkpoint(checkpoint_path: str | Path | None) -> tuple[ElderSealsPolicy, dict[str, Any]]:
    """Load an ElderSealsPolicy from a checkpoint file (or build a fresh one if None)."""
    if checkpoint_path is None:
        policy = ElderSealsPolicy(PolicyConfig()).eval()
        return policy, {}

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = PolicyConfig.from_dict(ckpt["policy_config"])
    policy = ElderSealsPolicy(cfg)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    meta = {
        "global_step": int(ckpt.get("global_step", 0)),
        "update": int(ckpt.get("update", 0)),
        "val_metrics": ckpt.get("val_metrics", {}),
    }
    return policy, meta


def export_checkpoint_to_web(
    checkpoint_path: str | Path | None,
    output_dir: str | Path,
    basename: str = "elder_seals_policy",
) -> tuple[Path, Path, ElderSealsPolicy]:
    """Serialize model parameters to FP16 little-endian binary + JSON manifest."""
    policy, meta = load_policy_from_checkpoint(checkpoint_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / f"{basename}.fp16.bin"
    manifest_path = out_dir / f"{basename}.manifest.json"

    # Pack 1D vectors plus final pointer head matrices (pointer_query.weight, action_fc2.weight)
    # first as 4-byte-aligned little-endian float32 to preserve sharp-logit accuracy (< 1e-3)
    # on converged 200M-step checkpoints, followed by all remaining 2D matrices as little-endian
    # float16 (~95% of parameters, total binary ~2.79 MB < 3.0 MB).
    chunks: list[bytes] = []
    tensor_entries: list[dict[str, Any]] = []
    offset = 0
    total_params = 0

    fp32_extra_names = {
        "role_emb.weight",
        "loc_emb.weight",
        "town_emb.weight",
        "old_one_emb.weight",
        "relic_emb.weight",
        "difficulty_emb.weight",
        "player_count_emb.weight",
        "phase_emb.weight",
        "action_type_emb.weight",
        "rel_player_emb.weight",
        "action_fc1.weight",
        "action_fc2.weight",
        "pointer_query.weight",
    }
    state_items = list(policy.state_dict().items())
    ordered_items = [
        item for item in state_items if item[1].ndim == 1 or item[0] in fp32_extra_names
    ] + [
        item for item in state_items if item[1].ndim != 1 and item[0] not in fp32_extra_names
    ]

    for name, param in ordered_items:
        arr_cpu = param.detach().cpu().contiguous().numpy()
        if param.ndim == 1 or name in fp32_extra_names:
            arr_packed = arr_cpu.astype("<f4", copy=False)
            dtype_label = "float32"
        else:
            arr_packed = arr_cpu.astype("<f2", copy=False)
            dtype_label = "float16"
        raw = arr_packed.tobytes(order="C")
        tensor_entries.append(
            {
                "name": name,
                "shape": list(arr_packed.shape),
                "dtype": dtype_label,
                "byte_offset": offset,
                "byte_length": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
        total_params += int(arr_packed.size)

    blob = b"".join(chunks)
    sha256 = hashlib.sha256(blob).hexdigest()
    weights_path.write_bytes(blob)

    manifest = {
        "format_version": FORMAT_VERSION,
        "architecture": "ElderSealsResMLPPointerPolicy",
        "weights_file": weights_path.name,
        "dtype": "mixed_fp16_2d_fp32_1d",
        "endianness": "little",
        "total_params": total_params,
        "binary_bytes": len(blob),
        "sha256": sha256,
        "masked_logit_fill": MASKED_LOGIT_FILL,
        "loc_to_town": list(LOC_TO_TOWN_MAP),
        "config": policy.config.to_dict(),
        "canonical_ids": DEFAULT_CANONICAL_IDS,
        "training_meta": meta,
        "tensors": tensor_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return weights_path, manifest_path, policy


def _generate_synthetic_states(
    cfg: PolicyConfig,
    num_states: int = 64,
    seed: int = 12345,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    k_choices = (1, 4, 12, 24, 48, 96, 128)
    samples: list[dict[str, np.ndarray]] = []

    for idx in range(num_states):
        pcount_id = int(rng.integers(0, 3))
        n_players = pcount_id + 2
        roles = list(rng.choice(7, size=n_players, replace=False))
        while len(roles) < 4:
            roles.append(7)
        locs = [int(rng.integers(0, 24)) for _ in range(n_players)]
        while len(locs) < 4:
            locs.append(24)
        n_revealed = int(rng.integers(0, 7))
        old_ones = [int(rng.integers(0, 12)) for _ in range(n_revealed)] + [12] * (7 - n_revealed)

        state_cat = np.array(
            roles + locs + old_ones + [int(rng.integers(0, 3)), pcount_id, int(rng.integers(0, 13))],
            dtype=np.int32,
        )  # (18,)
        state_dense = rng.uniform(0.0, 1.0, size=(cfg.state_dense_dim,)).astype(np.float32)  # (344,)

        k_total = k_choices[idx % len(k_choices)]
        n_legal = int(rng.integers(1, k_total + 1))
        legal_mask = np.zeros((k_total,), dtype=np.bool_)  # (k,)
        legal_mask[:n_legal] = True

        action_cat = np.zeros((k_total, cfg.action_cat_dim), dtype=np.int32)  # (k, 7)
        action_cat[:, 0] = rng.integers(0, cfg.num_action_types - 1, size=k_total)
        action_cat[:, 1] = rng.integers(0, cfg.num_locations, size=k_total)
        action_cat[:, 2] = rng.integers(0, cfg.num_towns, size=k_total)
        action_cat[:, 3] = rng.integers(0, cfg.num_rel_players, size=k_total)
        action_cat[:, 4] = rng.integers(0, cfg.num_relics, size=k_total)
        action_cat[:, 5] = rng.integers(0, cfg.num_old_ones, size=k_total)
        action_cat[:, 6] = rng.integers(0, cfg.num_locations, size=k_total)
        action_dense = rng.uniform(-0.5, 1.5, size=(k_total, cfg.action_dense_dim)).astype(np.float32)

        samples.append(
            {
                "state_cat": state_cat,
                "state_dense": state_dense,
                "action_cat": action_cat,
                "action_dense": action_dense,
                "legal_mask": legal_mask,
            }
        )
    return samples


def verify_and_benchmark(
    policy: ElderSealsPolicy,
    weights_path: Path,
    manifest_path: Path,
    num_parity_states: int = 64,
    num_bench_iters: int = 1000,
    bench_k: int = 24,
) -> ExportReport:
    """Verify FP16 NumPy vs FP32 PyTorch agreement (< 1e-3), size (< 3 MB), and latency (< 2 ms)."""
    policy_cpu = policy.cpu().eval()
    np_engine = NumpyPolicyInference(manifest_path=manifest_path, weights_path=weights_path)
    samples = _generate_synthetic_states(policy_cpu.config, num_states=num_parity_states)

    max_prob_diff = 0.0
    max_wp_diff = 0.0
    max_val_diff = 0.0
    max_illegal_prob = 0.0
    argmax_matches = 0

    with torch.no_grad():
        for obs in samples:
            out_t = policy_cpu(
                torch.from_numpy(obs["state_cat"]).unsqueeze(0),
                torch.from_numpy(obs["state_dense"]).unsqueeze(0),
                torch.from_numpy(obs["action_cat"]).unsqueeze(0),
                torch.from_numpy(obs["action_dense"]).unsqueeze(0),
                torch.from_numpy(obs["legal_mask"]).unsqueeze(0),
            )
            _, probs_t, _ = masked_categorical_stats(out_t.logits, torch.from_numpy(obs["legal_mask"]).unsqueeze(0))
            t_probs = probs_t[0].numpy()  # (k,)
            t_val = float(out_t.value[0].item())
            t_wp = float(torch.sigmoid(out_t.win_logit[0]).item())

            _, np_probs, np_val, np_wp = np_engine.forward_single(
                obs["state_cat"],
                obs["state_dense"],
                obs["action_cat"],
                obs["action_dense"],
                obs["legal_mask"],
            )

            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(t_probs - np_probs))))
            max_wp_diff = max(max_wp_diff, abs(t_wp - np_wp))
            max_val_diff = max(max_val_diff, abs(t_val - np_val))

            illegal = ~obs["legal_mask"]
            if bool(illegal.any()):
                max_illegal_prob = max(
                    max_illegal_prob,
                    float(np.max(np.abs(t_probs[illegal]))),
                    float(np.max(np.abs(np_probs[illegal]))),
                )

            if int(np.argmax(t_probs)) == int(np.argmax(np_probs)):
                argmax_matches += 1

    # Also verify suggest_actions API parity on sample 0
    s_torch = policy_cpu.suggest_actions(samples[0], top_k=3)
    s_numpy = np_engine.suggest_actions(samples[0], top_k=3)
    assert abs(s_torch["win_prob"] - s_numpy["win_prob"]) < 1e-3, "suggest_actions win_prob drift"
    assert len(s_torch["suggestions"]) == len(s_numpy["suggestions"])

    # Latency benchmark on representative single state (K=bench_k legal actions)
    rng = np.random.default_rng(777)
    bench_obs = _generate_synthetic_states(policy_cpu.config, num_states=1, seed=777)[0]
    bench_obs["action_cat"] = rng.integers(0, 4, size=(bench_k, policy_cpu.config.action_cat_dim), dtype=np.int32)
    bench_obs["action_dense"] = rng.uniform(0.0, 1.0, size=(bench_k, policy_cpu.config.action_dense_dim)).astype(np.float32)
    bench_obs["legal_mask"] = np.ones((bench_k,), dtype=np.bool_)

    # Warmup
    for _ in range(50):
        np_engine.forward_single(
            bench_obs["state_cat"],
            bench_obs["state_dense"],
            bench_obs["action_cat"],
            bench_obs["action_dense"],
            bench_obs["legal_mask"],
        )

    times_ms = np.empty((num_bench_iters,), dtype=np.float64)
    for i in range(num_bench_iters):
        t0 = time.perf_counter()
        np_engine.forward_single(
            bench_obs["state_cat"],
            bench_obs["state_dense"],
            bench_obs["action_cat"],
            bench_obs["action_dense"],
            bench_obs["legal_mask"],
        )
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    binary_bytes = weights_path.stat().st_size
    binary_mb = binary_bytes / (1024.0 * 1024.0)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    report = ExportReport(
        weights_path=str(weights_path),
        manifest_path=str(manifest_path),
        total_params=int(manifest_data["total_params"]),
        binary_bytes=binary_bytes,
        binary_mb=round(binary_mb, 3),
        sha256=str(manifest_data["sha256"]),
        max_abs_prob_diff=max_prob_diff,
        max_abs_win_prob_diff=max_wp_diff,
        max_abs_value_diff=max_val_diff,
        max_illegal_prob=max_illegal_prob,
        argmax_match_rate=argmax_matches / max(1, num_parity_states),
        latency_mean_ms=round(float(np.mean(times_ms)), 4),
        latency_p50_ms=round(float(np.percentile(times_ms, 50)), 4),
        latency_p95_ms=round(float(np.percentile(times_ms, 95)), 4),
        latency_p99_ms=round(float(np.percentile(times_ms, 99)), 4),
        passed_size_gate=binary_bytes < 3 * 1024 * 1024,
        passed_parity_gate=(max_prob_diff < 1e-3 and max_wp_diff < 1e-3 and max_illegal_prob == 0.0),
        passed_latency_gate=float(np.mean(times_ms)) < 2.0,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Elder Seals policy to compact FP16 web weights.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to PyTorch .pt checkpoint (omit with --smoke-test to export an initialized model).",
    )
    parser.add_argument("--output-dir", default="rl/checkpoints/web_export")
    parser.add_argument("--basename", default="elder_seals_policy")
    parser.add_argument("--smoke-test", action="store_true", help="Allow exporting a fresh initialized model.")
    parser.add_argument("--parity-states", type=int, default=64)
    parser.add_argument("--bench-iters", type=int, default=1000)
    parser.add_argument("--bench-k", type=int, default=24)
    args = parser.parse_args(argv)

    if args.checkpoint is None and not args.smoke_test:
        parser.error("Specify --checkpoint <path.pt> or pass --smoke-test.")

    weights_path, manifest_path, policy = export_checkpoint_to_web(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        basename=args.basename,
    )
    report = verify_and_benchmark(
        policy=policy,
        weights_path=weights_path,
        manifest_path=manifest_path,
        num_parity_states=args.parity_states,
        num_bench_iters=args.bench_iters,
        bench_k=args.bench_k,
    )
    report_path = Path(args.output_dir) / f"{args.basename}.verify.json"
    report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(json.dumps(asdict(report), indent=2))

    assert report.passed_size_gate, f"FP16 binary exceeds 3 MB: {report.binary_mb:.3f} MB"
    assert report.passed_parity_gate, (
        f"Parity failed: prob_diff={report.max_abs_prob_diff:.2e}, "
        f"win_prob_diff={report.max_abs_win_prob_diff:.2e}, illegal={report.max_illegal_prob}"
    )
    assert report.passed_latency_gate, f"Latency exceeds 2.0 ms: mean={report.latency_mean_ms:.3f} ms"


if __name__ == "__main__":
    main()
