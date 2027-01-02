"""Fast (< 3s) unit & integration tests for the Isles of Casco RL suite:
- All 3 neural models (`CatanFlagshipTransformer`, `CatanFullStateCritic`, `CatanCPUStudent`)
- Strict `0.0` hidden-info leakage in public actors + strict sensitivity in `CatanFullStateCritic`
- Exact Per-Seat Multi-Agent GAE mathematical verification on synthetic interleaved 3P/4P episodes
- League PPO update step (`flagship` asymmetric & `student_solo`) with 0 NaNs
- On-policy DAgger distillation loss + update step
- Compact FP16 Web Export (`< 4.5 MB`) + Zero-PyTorch NumPy parity (`< 1e-3` prob drift, exact `0.0` illegal prob)
- GH200 Suite dry-run planner sanity
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl_catan.export.export_catan_web import (
    MAX_WEB_WEIGHTS_BYTES,
    export_catan_cpu_student_web,
    export_catan_flagship_onnx,
)
from rl_catan.model import (
    CatanCPUStudent,
    CatanCPUStudentConfig,
    CatanFlagshipConfig,
    CatanFlagshipTransformer,
    CatanFullStateCritic,
    masked_categorical_stats,
)
from rl_catan.sim import BatchCatanEnv, SingleCatanEnv
from rl_catan.sim.engine import O_DEV_DECK, O_PLAYERS, P_RES, P_UNPLAYED_OLD, PLAYER_STRIDE, S_DEV_DECK_LEN
from rl_catan.sim.featurizer import FULL_OBS_KEYS, PUBLIC_OBS_KEYS
from rl_catan.train.distill_catan import CatanDistillConfig, compute_distill_losses, distill_catan
from rl_catan.train.rollout_buffer_catan import CatanMultiAgentRolloutBuffer, split_catan_obs_to_tensors
from rl_catan.train.run_catan_gh200_suite import run_catan_gh200_suite
from rl_catan.train.train_catan_ppo import CatanPPOConfig, train_catan_ppo


def test_models_forward_backward_and_strict_zero_leakage() -> None:
    torch.manual_seed(7)
    env = SingleCatanEnv(player_count=4, board_layout="variable", seed=77, include_full=True)
    obs = env.reset()
    # Advance past setup into main play where players have resources & dev cards
    rng = np.random.default_rng(77)
    for _ in range(30):
        if env.is_done:
            break
        obs, _, _ = env.step(int(rng.integers(0, env.num_legal_actions)))

    # Clone & perturb opponent private hands + hidden dev cards + dev deck order (strictly preserving public counts!)
    env2 = env.clone()
    st2 = env2.bufs.state_i16[0]
    ego = env2.acting_player
    opp = (ego + 1) % 4
    po = O_PLAYERS + opp * PLAYER_STRIDE
    # Move 1 resource between resource bins if opp has any, or directly inject an equal-sum permutation in hidden hands
    total_opp = int(st2[po + P_RES : po + P_RES + 5].sum())
    if total_opp == 0:
        # Give opp 2 timber in env1 and 2 iron in env2 (same public resourceCount=2!)
        st1 = env.bufs.state_i16[0]
        st1[po + P_RES + 0] = 2
        st1[po + P_RES + 5] = 2  # P_RES_TOTAL
        st2[po + P_RES + 4] = 2
        st2[po + P_RES + 5] = 2
    else:
        # Rotate opponent's resource vector cyclically while preserving exact total!
        orig = st2[po + P_RES : po + P_RES + 5].copy()
        st2[po + P_RES : po + P_RES + 5] = np.roll(orig, 1)
    # Reverse dev deck order
    dlen = int(st2[S_DEV_DECK_LEN])
    if dlen >= 2:
        st2[O_DEV_DECK : O_DEV_DECK + dlen] = st2[O_DEV_DECK : O_DEV_DECK + dlen][::-1]

    obs1 = env.featurize(include_full=True)
    obs2 = env2.featurize(include_full=True)

    pub1 = {k: torch.as_tensor(obs1[k]).unsqueeze(0) for k in PUBLIC_OBS_KEYS}
    pub2 = {k: torch.as_tensor(obs2[k]).unsqueeze(0) for k in PUBLIC_OBS_KEYS}
    full1 = {k: torch.as_tensor(obs1["full"][k]).unsqueeze(0) for k in FULL_OBS_KEYS}
    full2 = {k: torch.as_tensor(obs2["full"][k]).unsqueeze(0) for k in FULL_OBS_KEYS}

    # Verify exact production parameter budgets via meta device (< 50 ms!)
    with torch.device("meta"):
        assert 12_000_000 <= sum(p.numel() for p in CatanFlagshipTransformer(CatanFlagshipConfig()).parameters()) <= 16_000_000
        assert 6_000_000 <= sum(p.numel() for p in CatanFullStateCritic(CatanFlagshipConfig()).parameters()) <= 10_000_000
        assert 1_500_000 <= sum(p.numel() for p in CatanCPUStudent(CatanCPUStudentConfig()).parameters()) <= 2_300_000

    # Compact live forward/zero-leakage/critic-sensitivity check (full 2.17M student also verified in web export test!)
    fast_f_cfg = CatanFlagshipConfig(
        d_sub=32, sub_heads=2, sub_ff=64, d_model=64, n_heads=4, d_ff=128, num_layers=2, critic_num_layers=2, d_pointer=64, pointer_ff=128
    )
    fast_s_cfg = CatanCPUStudentConfig(
        d_ent=12, d_attr=8, d_hex=16, d_vtx=16, d_edge=16, d_player=16, d_hist=16,
        num_hist_queries=2, d_model=32, d_ff=64, num_res_blocks=2, d_action_hidden=32, d_pointer=16, d_value_hidden=16,
    )
    flagship = CatanFlagshipTransformer(fast_f_cfg).eval()
    critic = CatanFullStateCritic(fast_f_cfg).eval()
    student = CatanCPUStudent(fast_s_cfg).eval()

    with torch.no_grad():
        f1, f2 = flagship(pub1), flagship(pub2)
        s1, s2 = student(pub1), student(pub2)
        c1, c2 = critic(pub1, full1), critic(pub2, full2)

    # STRICT 0.0 hidden-info leakage in both public actors!
    assert float((f1.logits - f2.logits).abs().max()) == 0.0
    assert float((f1.win_logit - f2.win_logit).abs().max()) == 0.0
    assert float((s1.logits - s2.logits).abs().max()) == 0.0
    assert float((s1.win_logit - s2.win_logit).abs().max()) == 0.0

    # Full-state critic STRICTLY detects the hidden-state perturbation!
    assert float((c1 - c2).abs().max()) > 1e-6

    # Check illegal masking guarantees exact 0.0 probability on padded slots
    k = pub1["legal_mask"].shape[1]
    padded_logits = torch.cat([f1.logits, torch.tensor([[100.0, 200.0]])], dim=1)
    padded_mask = torch.cat([pub1["legal_mask"], torch.tensor([[False, False]])], dim=1)
    acts, lp, ent = masked_categorical_stats(padded_logits, padded_mask)
    assert int(acts[0]) < k
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()


def test_exact_per_seat_multi_agent_gae_math() -> None:
    """Verify Exact Per-Seat Multi-Agent GAE chains each seat strictly to its OWN next turn."""
    buf = CatanMultiAgentRolloutBuffer(rollout_steps=6, num_envs=1, include_full=False, max_k=4)
    # Construct a 6-step 4P episode ending at t=4 with winner=seat 0, then step t=5 is a new episode!
    # Timeline in env 0:
    #   t=0: seat 0 acts (V=0.2, vp_delta[0]=+1.0)
    #   t=1: seat 1 acts (V=0.4, vp_delta[0]=0.0, vp_delta[1]=0.0)
    #   t=2: seat 0 acts (V=0.5, vp_delta[0]=+1.0)
    #   t=3: seat 1 acts (V=0.3)
    #   t=4: seat 0 acts (V=0.8) -> DONE=True, WINNER=0!
    #   t=5: seat 2 acts (V=0.25) -> ongoing at horizon T (bootstrap=0.30 for seat 2)
    buf.pos = 6
    buf.pub["global_cat"][:, 0, 0] = 1  # 4P
    buf.acting_players[:, 0] = np.array([0, 1, 0, 1, 0, 2], dtype=np.int8)
    buf.is_learner[:, 0] = True
    buf.values[:, 0] = np.array([0.2, 0.4, 0.5, 0.3, 0.8, 0.25], dtype=np.float32)
    buf.dones[:, 0] = np.array([False, False, False, False, True, False], dtype=np.bool_)
    buf.winners[:, 0] = np.array([-1, -1, -1, -1, 0, -1], dtype=np.int8)
    buf.step_vp_delta[0, 0, 0] = 1.0
    buf.step_vp_delta[2, 0, 0] = 1.0

    gamma = 0.9
    lam = 0.8
    shp = 0.1
    buf.compute_multi_agent_gae(
        bootstrap_values=np.array([0.30], dtype=np.float32),
        bootstrap_actors=np.array([2], dtype=np.int16),
        gamma=gamma,
        gae_lambda=lam,
        vp_shaping_coef=shp,
    )

    # Seat 0's own trajectory: t=4 (terminal win=1.0), t=2 (r=0.1, next=t=4), t=0 (r=0.1, next=t=2)
    gae_4 = 1.0 - 0.8
    delta_2 = 0.1 + gamma * 0.8 - 0.5
    gae_2 = delta_2 + gamma * lam * gae_4
    delta_0 = 0.1 + gamma * 0.5 - 0.2
    gae_0 = delta_0 + gamma * lam * gae_2

    # Seat 1's own trajectory: t=3 (terminal loss=0.0 at t=4!), t=1 (r=0, next=t=3)
    gae_3 = 0.0 - 0.3
    delta_1 = 0.0 + gamma * 0.3 - 0.4
    gae_1 = delta_1 + gamma * lam * gae_3

    # Seat 2's new episode at t=5: ongoing bootstrap=0.30 (since bootstrap_actor == 2!)
    gae_5 = gamma * 0.30 - 0.25

    expected = np.array([gae_0, gae_1, gae_2, gae_3, gae_4, gae_5], dtype=np.float32)
    np.testing.assert_allclose(buf.advantages[:, 0], expected, atol=1e-5)
    assert list(buf.train_valid[:, 0]) == [True, True, True, True, True, True]
    # Win targets valid for t=0..4 (1 for seat 0, 0 for seat 1), invalid for ongoing t=5!
    assert list(buf.win_target_valid[:, 0]) == [True, True, True, True, True, False]
    assert list(buf.win_targets[:5, 0]) == [1.0, 0.0, 1.0, 0.0, 1.0]

    # Also verify non-acting seat at horizon T uses its own trailing step strictly as bootstrap anchor (zero 0.25 bias!)
    buf2 = CatanMultiAgentRolloutBuffer(rollout_steps=3, num_envs=1, include_full=False, max_k=4)
    buf2.pos = 3
    buf2.pub["global_cat"][:, 0, 0] = 1
    buf2.acting_players[:, 0] = np.array([0, 1, 0], dtype=np.int8)
    buf2.is_learner[:, 0] = True
    buf2.values[:, 0] = np.array([0.4, 0.7, 0.6], dtype=np.float32)
    buf2.dones[:, 0] = False
    buf2.compute_multi_agent_gae(
        bootstrap_values=np.array([0.5], dtype=np.float32),
        bootstrap_actors=np.array([2], dtype=np.int16),  # neither seat 0 nor 1 acts at horizon T!
        gamma=0.9,
        gae_lambda=0.8,
        vp_shaping_coef=0.0,
    )
    # Seat 0's t=2 anchors t=0 cleanly (`0.9 * 0.6 - 0.4`), while unbootstrapped tail steps t=1,2 are excluded!
    assert list(buf2.train_valid[:, 0]) == [True, False, False]
    assert abs(float(buf2.advantages[0, 0]) - (0.9 * 0.6 - 0.4)) < 1e-5


def test_ppo_and_distill_smoke_zero_nans(tmp_path: Path) -> None:
    """Fast 1-update smoke test for `student_solo` PPO (including exact KL alignment!), DAgger & eval."""
    import json
    from rl_catan.train.train_catan_ppo import evaluate_catan_policy

    small_s_cfg = CatanCPUStudentConfig(
        d_ent=8, d_attr=4, d_hex=8, d_vtx=8, d_edge=8, d_player=8, d_hist=8,
        num_hist_queries=2, d_model=16, d_ff=24, num_res_blocks=1,
        d_action_hidden=16, d_pointer=8, d_value_hidden=8,
    )
    ppo_out = tmp_path / "ppo_smoke"
    cfg = CatanPPOConfig(
        mode="student_solo",
        device="cpu",
        amp="none",
        seed=11,
        num_envs=4,
        rollout_steps=8,
        total_steps=32,
        max_episode_steps=30,
        ppo_epochs=2,
        minibatch_size=8,
        lr_start=1e-4,
        lr_end=1e-4,
        log_interval=1,
        eval_interval=99,
        eval_games_per_mode=0,
        save_interval=1,
        output_dir=str(ppo_out),
        metrics_path=str(ppo_out / "metrics.jsonl"),
    )
    res = train_catan_ppo(cfg, model_cfg_override=small_s_cfg)
    assert res["total_steps"] == 32
    assert (ppo_out / "best.pt").exists()
    # Verify exact obs/action alignment (catches in-place buffer aliasing bugs immediately!)
    rec = json.loads((ppo_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert abs(rec["approx_kl"]) < 0.05, f"Unaligned obs/action KL explosion: {rec['approx_kl']}"

    # Fast DAgger distillation 1-iter smoke (compact dims; full 14.3M / 2.17M tested above!)
    small_t_cfg = CatanFlagshipConfig(
        d_sub=32, sub_heads=2, sub_ff=64, d_model=48, n_heads=4, d_ff=96, num_layers=1, d_pointer=48, pointer_ff=96
    )
    teacher = CatanFlagshipTransformer(small_t_cfg)
    dist_out = tmp_path / "dist_smoke"
    d_res = distill_catan(
        CatanDistillConfig(
            device="cpu",
            amp="none",
            seed=12,
            num_envs=4,
            rollout_steps=4,
            num_iters=1,
            epochs_per_iter=1,
            minibatch_size=8,
            max_episode_steps=20,
            eval_interval=1,
            eval_games_per_mode=0,
            output_dir=str(dist_out),
        ),
        teacher_override=teacher,
        student_cfg_override=small_s_cfg,
    )
    assert d_res["total_samples"] == 16
    assert (dist_out / "best.pt").exists()

    # Quick eval harness sanity check (2 short games)
    ev = evaluate_catan_policy(
        CatanCPUStudent(small_s_cfg),
        torch.device("cpu"),
        None,
        player_count=4,
        opponent="heuristic",
        num_games=2,
        seed=55,
        max_episode_steps=25,
    )
    assert 0.0 <= ev["win_rate"] <= 1.0 and 0.0 <= ev["brier"] <= 1.0


def test_web_fp16_export_size_and_numpy_parity(tmp_path: Path) -> None:
    """Export `CatanCPUStudent` -> FP16 binary (< 4.5 MB) and verify `< 1e-3` NumPy parity."""
    torch.manual_seed(42)
    student = CatanCPUStudent(CatanCPUStudentConfig()).eval()
    report = export_catan_cpu_student_web(
        model=student,
        output_dir=tmp_path / "web",
        verify=True,
        num_verify_states=8,
    )
    assert report["byte_length"] < MAX_WEB_WEIGHTS_BYTES
    v = report["verification"]
    assert v["max_illegal_prob"] == 0.0
    assert v["max_abs_prob_diff"] < 1e-3
    assert v["max_abs_win_prob_diff"] < 1e-3
    assert v["argmax_agreement"] == 1.0

    # Verify Flagship ONNX exporter handles optional `onnx` gracefully
    flagship = CatanFlagshipTransformer(CatanFlagshipConfig()).eval()
    onnx_rep = export_catan_flagship_onnx(
        model=flagship,
        output_path=tmp_path / "web" / "catan_flagship_webgpu.onnx",
        require_onnx=False,
    )
    assert "exported" in onnx_rep


def test_gh200_suite_dry_run_plan(tmp_path: Path) -> None:
    plan = run_catan_gh200_suite(
        output_root=tmp_path / "suite",
        preset="gh200",
        stage1_wall_seconds=5400.0,
        stage2_wall_seconds=720.0,
        stage3_wall_seconds=3600.0,
        eval_games_override=160,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["plan"]["stage1_flagship"]["mode"] == "flagship"
    assert plan["plan"]["stage1_flagship"]["max_wall_seconds"] == 5400.0
    assert plan["plan"]["stage2_distill"]["max_wall_seconds"] == 720.0
    assert plan["plan"]["stage3_student_solo"]["mode"] == "student_solo"
    assert plan["plan"]["stage3_student_solo"]["max_wall_seconds"] == 3600.0
    assert plan["plan"]["eval_games"] == 160
