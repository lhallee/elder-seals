"""Unit tests for ElderSealsPolicy, RolloutBuffer, PPO schedules, eval, and FP16 web export."""

from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.eval.evaluate import _analyze_strategy_discoveries, select_lookahead_action, wilson_ci  # noqa: E402
from rl.export.export_web_weights import (  # noqa: E402
    NumpyPolicyInference,
    export_checkpoint_to_web,
    verify_and_benchmark,
)
from rl.model.policy import ElderSealsPolicy, PolicyConfig, masked_categorical_stats  # noqa: E402
from rl.train.rollout_buffer import RolloutBuffer  # noqa: E402
from rl.train.train_ppo import (  # noqa: E402
    PPOConfig,
    PRESET_OVERRIDES,
    cosine_schedule,
    get_curriculum_stages,
    save_checkpoint,
    select_curriculum_stage,
    shaping_schedule,
)


def _make_obs(b: int, k: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sc = np.zeros((b, 18), dtype=np.int32)
    sc[:, 0:4] = rng.integers(0, 8, size=(b, 4))
    sc[:, 4:8] = rng.integers(0, 25, size=(b, 4))
    sc[:, 8:15] = rng.integers(0, 13, size=(b, 7))
    sc[:, 15:17] = rng.integers(0, 3, size=(b, 2))
    sc[:, 17] = rng.integers(0, 16, size=(b,))

    sd = rng.uniform(0.0, 1.0, size=(b, 344)).astype(np.float32)
    ac = np.zeros((b, k, 7), dtype=np.int32)
    ac[:, :, 0] = rng.integers(0, 27, size=(b, k))
    ac[:, :, 1] = rng.integers(0, 25, size=(b, k))
    ac[:, :, 2] = rng.integers(0, 5, size=(b, k))
    ac[:, :, 3] = rng.integers(0, 5, size=(b, k))
    ac[:, :, 4] = rng.integers(0, 13, size=(b, k))
    ac[:, :, 5] = rng.integers(0, 13, size=(b, k))
    ac[:, :, 6] = rng.integers(0, 25, size=(b, k))
    ad = rng.uniform(-1.0, 1.0, size=(b, k, 18)).astype(np.float32)

    counts = rng.integers(1, k + 1, size=b)
    lm = np.arange(k)[None, :] < counts[:, None]
    return {
        "state_cat": sc,
        "state_dense": sd,
        "action_cat": ac,
        "action_dense": ad,
        "legal_mask": lm,
    }


def test_policy_masking_and_gradients() -> None:
    cfg = PolicyConfig()
    policy = ElderSealsPolicy(cfg)
    assert 1_000_000 <= policy.parameter_count() <= 1_500_000

    # Verify extreme illegal logits still yield exact 0.0 probability and finite entropy.
    raw_logits = torch.tensor([[1.0, 2.0, 1e6, -1e6], [0.5, 1e8, 1e8, 1e8]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]], dtype=torch.bool)
    log_p, probs, ent = masked_categorical_stats(raw_logits, mask)
    assert float(probs[~mask].abs().max().item()) == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.isfinite(ent).all() and float(ent[1].item()) == 0.0
    assert torch.isfinite(log_p[mask]).all()

    # Verify gradients reach every shared embedding table and head.
    obs = _make_obs(b=16, k=12, seed=1)
    out = policy(
        torch.from_numpy(obs["state_cat"]),
        torch.from_numpy(obs["state_dense"]),
        torch.from_numpy(obs["action_cat"]),
        torch.from_numpy(obs["action_dense"]),
        torch.from_numpy(obs["legal_mask"]),
    )
    loss = out.logits[torch.from_numpy(obs["legal_mask"])].sum() + out.value.sum() + out.win_logit.sum()
    loss.backward()
    for name, param in policy.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    # Verify suggest_actions single-state API returns valid ranked legal moves.
    single_obs = {k: v[0] for k, v in obs.items()}
    labels = [f"Move {i}" for i in range(12)]
    coach = policy.suggest_actions(single_obs, legal_actions=labels, top_k=3)
    assert 0.0 <= coach["win_prob"] <= 1.0
    assert 1 <= len(coach["suggestions"]) <= 3
    for s in coach["suggestions"]:
        assert bool(single_obs["legal_mask"][s["action_idx"]])
        assert 0.0 <= s["prob"] <= 1.0
        assert s["label"] == labels[s["action_idx"]]


def test_rollout_buffer_gae_and_csr() -> None:
    # Exact analytical GAE check over 2 envs x 4 steps with an episode boundary at step 1 in env 0.
    buf = RolloutBuffer(rollout_steps=4, num_envs=2)
    buf.reset()
    vals = np.array([[0.2, 0.5], [0.4, 0.6], [0.1, 0.7], [0.3, 0.8]], dtype=np.float32)
    term_r = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, -1.0]], dtype=np.float32)
    shape_d = np.array([[0.1, 0.0], [0.0, 0.2], [0.05, 0.0], [0.0, 0.0]], dtype=np.float32)
    dones = np.array([[False, False], [True, False], [False, False], [False, True]], dtype=np.bool_)

    # Test non-contiguous legal mask on step 0 to verify compact action remapping.
    for t in range(4):
        obs = _make_obs(b=2, k=5 + t, seed=10 + t)
        if t == 0:
            obs["legal_mask"] = np.array(
                [[False, True, False, True, False], [True, False, True, False, False]],
                dtype=np.bool_,
            )
            chosen = np.array([3, 2], dtype=np.int64)  # 2nd legal slot in both envs -> compact index 1
        else:
            chosen = np.array([0, 0], dtype=np.int64)
        buf.add(obs, chosen, np.zeros(2, np.float32), vals[t], term_r[t], shape_d[t], dones[t])

    assert int(buf.actions[0, 0]) == 1 and int(buf.actions[0, 1]) == 1

    last_val = np.array([0.5, 0.9], dtype=np.float32)
    gamma, lam, w_shape = 0.99, 0.95, 0.5
    buf.tactical_shaping.fill(0.0)
    buf.compute_returns_and_advantages(
        last_val,
        gamma=gamma,
        gae_lambda=lam,
        shaping_weight=w_shape,
        step_penalty=0.0,
        free_trade_penalty=0.0,
    )

    # Env 0: steps 0..1 form a completed winning episode (done at t=1); R_win = 1.0, terminal shaping = 0.0.
    r0_0 = 0.0 + w_shape * shape_d[0, 0]
    r0_1 = 1.0
    adv0_1 = r0_1 - vals[1, 0]
    adv0_0 = (r0_0 + gamma * vals[1, 0] - vals[0, 0]) + gamma * lam * adv0_1
    assert abs(float(buf.advantages[1, 0]) - adv0_1) < 1e-5
    assert abs(float(buf.advantages[0, 0]) - adv0_0) < 1e-5

    # Win mask: env 0 steps 0,1 = True (target 1.0), steps 2,3 = False; env 1 all 4 steps = True (target 0.0).
    assert list(buf.win_mask[:, 0]) == [True, True, False, False]
    assert list(buf.win_targets[:2, 0]) == [1.0, 1.0]
    assert list(buf.win_mask[:, 1]) == [True, True, True, True]
    assert list(buf.win_targets[:, 1]) == [0.0, 0.0, 0.0, 0.0]

    # CSR gather roundtrip
    dd = buf.to_device_tensors(torch.device("cpu"))
    mb = RolloutBuffer.gather_minibatch(dd, torch.tensor([0, 3, 7], dtype=torch.long))
    assert mb.legal_mask.shape[0] == 3
    assert bool(mb.legal_mask[torch.arange(3), mb.actions].all().item())


def test_schedules_checkpoint_and_export() -> None:
    cfg = PPOConfig(shaping_start=1.0, shaping_end=0.0, shaping_hold_frac=0.2, shaping_zero_frac=0.8)
    assert shaping_schedule(cfg, 0.0) == 1.0
    assert shaping_schedule(cfg, 0.2) == 1.0
    assert abs(shaping_schedule(cfg, 0.5) - 0.5) < 1e-6
    assert shaping_schedule(cfg, 0.8) == 0.0
    assert shaping_schedule(cfg, 1.0) == 0.0
    assert abs(cosine_schedule(1.0, 0.0, 0.5) - 0.5) < 1e-6

    stages = get_curriculum_stages("intro_to_mixed")
    assert select_curriculum_stage(stages, 0.0).name == "intro_4g"
    assert select_curriculum_stage(stages, 0.3).name == "intro_std"
    assert select_curriculum_stage(stages, 0.6).name == "all_mixed"
    assert set(PRESET_OVERRIDES.keys()) >= {"local_pilot", "lambda_h100", "lambda_gh200"}

    # Checkpoint save -> export FP16 -> verify parity, size, latency
    policy = ElderSealsPolicy(PolicyConfig())
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ckpt_path = tmp_dir / "test.pt"
        save_checkpoint(ckpt_path, policy, opt, cfg, global_step=100, update=1, best_val_score=0.5)
        w_path, m_path, loaded = export_checkpoint_to_web(ckpt_path, tmp_dir / "web")
        report = verify_and_benchmark(loaded, w_path, m_path, num_parity_states=12, num_bench_iters=30)
        assert report.passed_size_gate, f"size {report.binary_mb} MB"
        assert report.passed_parity_gate, f"parity {report.max_abs_prob_diff}"
        if "--bench" in sys.argv:
            assert report.passed_latency_gate, f"latency {report.latency_mean_ms} ms"
        np_inf = NumpyPolicyInference(m_path, w_path)
        obs = _make_obs(1, 10, seed=99)
        single = {k: v[0] for k, v in obs.items()}
        c_np = np_inf.suggest_actions(single, top_k=3)
        c_pt = loaded.suggest_actions(single, top_k=3)
        assert abs(c_np["win_prob"] - c_pt["win_prob"]) < 1e-3
        assert [s["action_idx"] for s in c_np["suggestions"]] == [s["action_idx"] for s in c_pt["suggestions"]]


def test_eval_utilities() -> None:
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
    lo2, hi2 = wilson_ci(75, 100)
    assert 0.65 < lo2 < 0.66 and 0.82 < hi2 < 0.83

    eps = [
        {"won": True, "player_count": 4, "role_ids": (0, 1, 2, 3), "relics_played": (1,), "first_action_type": 0},
        {"won": False, "player_count": 4, "role_ids": (0, 1, 2, 3), "relics_played": (), "first_action_type": 2},
        {"won": True, "player_count": 4, "role_ids": (0, 1, 2, 3), "relics_played": (1, 5), "first_action_type": 0},
    ]
    disc = _analyze_strategy_discoveries(eps, min_roster_games=3)
    assert len(disc["top_4p_rosters"]) == 1
    assert disc["relic_value_ranking"][0]["win_rate_when_played"] == 1.0


def main() -> None:
    test_policy_masking_and_gradients()
    test_rollout_buffer_gae_and_csr()
    test_schedules_checkpoint_and_export()
    test_eval_utilities()
    print("ALL RL COMPONENT UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
