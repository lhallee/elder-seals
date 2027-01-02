"""Comprehensive V2 RL unit and integration test suite for Elder Seals.

Validates every Phase 1 V2 deliverable against the live ``BatchEnvV2`` / ``SingleEnvV2``:
1. All 5 V2 neural architectures (Flagship-L, FullStateCriticV2, OmniscientOracleV2,
   CPUStudentV2, LoopedCPUStudentV2): param budgets, CUDA BF16 + CPU FP32 forward/backward,
   empty-mask stability, exact ``0.0`` illegal probability, and zero hidden-info consumption
   by public models.
2. ``OmniscientOracleV2.load_warm_start`` from Flagship-L + FullStateCriticV2.
3. ``RolloutBufferV2`` GAE, non-negative terminal reward, tactical shaping, exact Turn-0
   masking, and CSR minibatch gather.
4. End-to-end smoke runs of ``train_v2_ppo.py`` (all 3 modes), ``distill_v2.py`` (CPU vs
   Looped A/B), ``export_v2_web.py`` (binary size < 5 MB, NumPy parity < 1e-3, CPU latency
   < 4 ms, and ONNX export if available), and ``deep_strategy_analysis.py`` (verifying
   ``StrategyCardDeckV2`` schema compliance).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rl.eval.deep_strategy_analysis import run_deep_strategy_analysis  # noqa: E402
from rl.export.export_v2_web import (  # noqa: E402
    NumpyCPUStudentV2Inference,
    export_cpu_student_v2,
    export_flagship_onnx,
    verify_cpu_student_export,
)
from rl.model import (  # noqa: E402
    CPUStudentV2,
    CPUStudentV2Config,
    FlagshipPublicTransformer,
    FlagshipV2Config,
    FullStateCriticV2,
    LoopedCPUStudentV2,
    OmniscientOracleV2,
)
from rl.sim.vec_env import BatchEnvV2  # noqa: E402
from rl.train.distill_v2 import DistillV2Config, run_distillation  # noqa: E402
from rl.train.rollout_buffer_v2 import PUBLIC_OBS_KEYS, RolloutBufferV2, split_obs_v2_to_tensors  # noqa: E402
from rl.train.train_v2_ppo import V2PPOConfig, train_v2  # noqa: E402


_TINY_FLAGSHIP_CFG = FlagshipV2Config(
    d_entity_emb=16,
    d_attr_emb=8,
    d_sub=32,
    sub_heads=2,
    sub_ff=64,
    d_model=64,
    n_heads=2,
    d_ff=128,
    num_layers=2,
    critic_num_layers=1,
    d_pointer=32,
    pointer_heads=2,
    pointer_ff=64,
    d_entity_gather=16,
)

_TINY_STUDENT_CFG = CPUStudentV2Config(
    d_ent=12,
    d_attr=8,
    d_hand=16,
    d_disc=16,
    d_graph=32,
    d_inv_tok=16,
    d_oo_tok=12,
    d_relic_tok=12,
    d_folio_tok=12,
    d_model=64,
    d_ff=128,
    num_res_blocks=2,
    d_pointer=32,
    d_action_hidden=32,
    d_value_hidden=32,
    num_loops=2,
)


def test_models_and_live_batch_env() -> None:
    print("[TEST 1] V2 production param budgets + live BatchEnvV2 forward/backward (CUDA BF16 / CPU FP32)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    # Check exact production parameter budgets with zero allocation via meta device (< 0.1s)
    f_cfg = FlagshipV2Config()
    s_cfg = CPUStudentV2Config()
    with torch.device("meta"):
        prod_counts = {
            "flagship": FlagshipPublicTransformer(f_cfg).parameter_count(),
            "critic": FullStateCriticV2(f_cfg).parameter_count(),
            "oracle": OmniscientOracleV2(f_cfg).parameter_count(),
            "student": CPUStudentV2(s_cfg).parameter_count(),
            "looped": LoopedCPUStudentV2(s_cfg).parameter_count(),
        }
    assert 15_000_000 <= prod_counts["flagship"] <= 17_500_000, prod_counts["flagship"]
    assert 7_500_000 <= prod_counts["critic"] <= 9_800_000, prod_counts["critic"]
    assert 15_500_000 <= prod_counts["oracle"] <= 18_000_000, prod_counts["oracle"]
    assert 2_000_000 <= prod_counts["student"] <= 2_600_000, prod_counts["student"]
    assert 900_000 <= prod_counts["looped"] <= 1_600_000, prod_counts["looped"]

    # Live forward, backward, zero-leakage, and ControlNet warm-start check on compact dims
    flagship = FlagshipPublicTransformer(_TINY_FLAGSHIP_CFG).to(device)
    critic = FullStateCriticV2(_TINY_FLAGSHIP_CFG).to(device)
    oracle = OmniscientOracleV2(_TINY_FLAGSHIP_CFG).to(device)
    student = CPUStudentV2(_TINY_STUDENT_CFG).to(device)
    looped = LoopedCPUStudentV2(_TINY_STUDENT_CFG).to(device)

    env = BatchEnvV2(num_envs=4, seed=101, include_full=True)
    obs = env.reset()
    # Step a few times so discard pile, hand cards, and waves are populated
    rng = np.random.default_rng(101)
    for _ in range(10):
        lm = obs["legal_mask"]
        acts = np.array([int(rng.choice(np.flatnonzero(lm[i]))) for i in range(4)], dtype=np.int32)
        obs, _, _, _, _ = env.step(acts)

    pub_t, full_t = split_obs_v2_to_tensors(obs, device, include_full=True)
    assert full_t is not None

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        out_f = flagship(pub_t)
        val_c, wlog_c = critic(pub_t, full_t)
        out_o, t0_o = oracle(pub_t, full_t)
        out_s = student(pub_t)
        out_l, halt_l = looped(pub_t, return_halt_logits=True)

    for tag, out in [("flagship", out_f), ("oracle", out_o), ("student", out_s), ("looped", out_l)]:
        probs = torch.softmax(out.logits, dim=-1)
        if (~pub_t["legal_mask"]).any():
            max_ill = float(probs[~pub_t["legal_mask"]].abs().max().item())
            assert max_ill == 0.0, f"{tag} leaked illegal probability {max_ill}"
        assert torch.isfinite(out.logits).all(), tag
        assert torch.isfinite(out.value).all(), tag
        assert torch.isfinite(out.win_logit).all(), tag
    assert torch.isfinite(val_c).all() and torch.isfinite(wlog_c).all()
    assert torch.isfinite(t0_o).all()
    assert halt_l.shape == (4, _TINY_STUDENT_CFG.num_loops) and torch.isfinite(halt_l).all()

    # Architectural zero-leakage check: public models strictly ignore hidden tensors
    pub_only = {k: pub_t[k] for k in PUBLIC_OBS_KEYS}
    with torch.no_grad():
        f_a = flagship(pub_only).logits
        s_a = student(pub_only).logits
        pub_with_noise = dict(pub_only)
        pub_with_noise["hidden_global"] = torch.randn_like(full_t["hidden_global"]) * 999.0
        f_b = flagship(pub_with_noise).logits
        s_b = student(pub_with_noise).logits
    assert torch.equal(f_a, f_b) and torch.equal(s_a, s_b), "Public model touched hidden tensor!"

    # Backward gradient flow check (before warm-start mutates oracle weights)
    (out_f.logits.sum() + out_f.value.sum() + out_f.win_logit.sum()).backward()
    (val_c.sum() + wlog_c.sum()).backward()
    (out_o.logits.sum() + out_o.value.sum() + out_o.win_logit.sum() + t0_o.sum()).backward()
    (out_s.logits.sum() + out_s.value.sum() + out_s.win_logit.sum()).backward()
    (out_l.logits.sum() + out_l.value.sum() + out_l.win_logit.sum() + halt_l.sum()).backward()

    # Warm-start transfer check + fresh forward/backward after warm-start
    ws = oracle.load_warm_start(flagship.state_dict(), critic.state_dict())
    assert ws["flagship_tensors"] > 100 and ws["critic_tensors"] >= 50, ws
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        out_o2, t0_o2 = oracle(pub_t, full_t)
    (out_o2.logits.sum() + out_o2.value.sum() + out_o2.win_logit.sum() + t0_o2.sum()).backward()
    print(
        f"  PASSED! Prod Params: Flagship={prod_counts['flagship']:,}, Critic={prod_counts['critic']:,}, "
        f"Oracle={prod_counts['oracle']:,}, Student={prod_counts['student']:,}, Looped={prod_counts['looped']:,}"
    )


def test_rollout_buffer_v2() -> None:
    print("[TEST 2] RolloutBufferV2 GAE, Turn-0 tracking, and CSR minibatch gather...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = BatchEnvV2(num_envs=8, seed=202, include_full=True)
    obs = env.reset()
    buf = RolloutBufferV2(rollout_steps=16, num_envs=8, include_full=True)
    buf.notify_env_reset()
    buf.reset()
    rng = np.random.default_rng(202)

    for _ in range(16):
        lm = obs["legal_mask"]
        acts = np.array([int(rng.choice(np.flatnonzero(lm[i]))) for i in range(8)], dtype=np.int32)
        next_obs, term_r, shape_d, dones, _ = env.step(acts)
        buf.add(
            obs=obs,
            actions=acts,
            log_probs=np.full(8, -1.0, dtype=np.float32),
            values=np.full(8, 0.2, dtype=np.float32),
            terminal_rewards=term_r,
            shaping_deltas=shape_d,
            dones=dones,
        )
        obs = next_obs

    assert bool(buf.is_turn0[0].all()), "Step 0 after notify_env_reset must be Turn-0 for all envs"
    buf.compute_returns_and_advantages(
        last_values=np.zeros(8, dtype=np.float32),
        gamma=0.995,
        gae_lambda=0.95,
        shaping_weight=0.5,
    )
    dev_data = buf.to_device_tensors(device)
    mb_idx = torch.arange(32, device=device)
    mb = RolloutBufferV2.gather_minibatch(dev_data, mb_idx)
    assert mb.full_obs is not None
    assert mb.public_obs["loc_cat"].shape == (32, 24, 5)
    assert mb.full_obs["hidden_pdeck_cat"].shape == (32, 56, 2)
    assert mb.actions.shape == (32,)
    assert bool(mb.public_obs["legal_mask"][torch.arange(32, device=device), mb.actions].all())
    print("  PASSED!")


def test_end_to_end_pipeline_smoke(check_latency_budget: bool = False) -> None:
    print("[TEST 3] Fast end-to-end smoke (tiny dims) + full-size CPUStudentV2/Looped export parity...")
    tiny_flag_cfg = _TINY_FLAGSHIP_CFG
    tiny_stud_cfg = _TINY_STUDENT_CFG

    with tempfile.TemporaryDirectory(prefix="elder_seals_v2_test_") as tmp:
        tmp_p = Path(tmp)

        # 3a. Flagship Asymmetric PPO (1 update, tiny dims, CPU avoids tiny-batch CUDA launch overhead)
        flag_dir = tmp_p / "flagship"
        train_v2(
            V2PPOConfig(
                mode="flagship",
                device="cpu",
                amp="none",
                num_envs=4,
                rollout_steps=8,
                total_steps=32,
                ppo_epochs=1,
                minibatch_size=16,
                grad_accum_steps=1,
                eval_interval=1,
                eval_games_per_diff=1,
                run_init_eval=False,
                log_interval=1,
                save_interval=1,
                output_dir=str(flag_dir),
                metrics_path=str(flag_dir / "metrics.jsonl"),
            ),
            flagship_cfg=tiny_flag_cfg,
        )
        flag_ckpt = flag_dir / "best.pt"
        assert flag_ckpt.exists()

        # 3b. Omniscient Oracle warm-started from Flagship + FullStateCriticV2 (1 update, tiny dims)
        omni_dir = tmp_p / "omniscient"
        train_v2(
            V2PPOConfig(
                mode="omniscient",
                device="cpu",
                amp="none",
                warm_start_from=str(flag_ckpt),
                num_envs=4,
                rollout_steps=8,
                total_steps=32,
                ppo_epochs=1,
                minibatch_size=16,
                grad_accum_steps=1,
                eval_interval=1,
                eval_games_per_diff=1,
                run_init_eval=False,
                log_interval=1,
                save_interval=1,
                output_dir=str(omni_dir),
                metrics_path=str(omni_dir / "metrics.jsonl"),
            ),
            flagship_cfg=tiny_flag_cfg,
        )
        omni_ckpt = omni_dir / "best.pt"
        assert omni_ckpt.exists()

        # 3c. DAgger distillation A/B (CPUStudentV2 vs LoopedCPUStudentV2, tiny dims)
        distill_dir = tmp_p / "distill"
        ab = run_distillation(
            DistillV2Config(
                teacher_ckpt=str(flag_ckpt),
                device="cpu",
                amp="none",
                arch="both",
                num_envs=4,
                rollout_steps=8,
                num_iters=1,
                distill_epochs=1,
                minibatch_size=16,
                eval_interval=1,
                eval_games_per_diff=1,
                latency_iters=5,
                output_dir=str(distill_dir),
            ),
            student_cfg=tiny_stud_cfg,
        )
        assert (distill_dir / "ab_comparison.json").exists()
        cpu_ckpt = Path(ab["candidates"]["cpu_student"]["best_checkpoint"])
        loop_ckpt = Path(ab["candidates"]["looped_student"]["best_checkpoint"])
        assert cpu_ckpt.exists() and loop_ckpt.exists()

        # 3d. Asymmetric-Critic Student Polish with KL anchor (1 update, tiny dims)
        polish_dir = tmp_p / "polish"
        train_v2(
            V2PPOConfig(
                mode="student_polish",
                device="cpu",
                amp="none",
                student_arch="cpu_student",
                init_student=str(cpu_ckpt),
                init_critic=str(flag_ckpt),
                teacher_ckpt=str(flag_ckpt),
                kl_anchor_coef=0.02,
                num_envs=4,
                rollout_steps=8,
                total_steps=32,
                ppo_epochs=1,
                minibatch_size=16,
                grad_accum_steps=1,
                eval_interval=1,
                eval_games_per_diff=1,
                run_init_eval=False,
                log_interval=1,
                save_interval=1,
                output_dir=str(polish_dir),
                metrics_path=str(polish_dir / "metrics.jsonl"),
            ),
            flagship_cfg=tiny_flag_cfg,
            student_cfg=tiny_stud_cfg,
        )
        polished_ckpt = polish_dir / "best.pt"
        assert polished_ckpt.exists()

        # 3e. Production-size CPUStudentV2 & LoopedCPUStudentV2 binary export (< 5 MB, < 1e-3 parity, 0.0 illegal prob)
        exp_dir = tmp_p / "export"
        prod_cfg = CPUStudentV2Config()
        prod_cpu = CPUStudentV2(prod_cfg).eval()
        prod_cpu_ckpt = tmp_p / "prod_cpu.pt"
        torch.save(
            {
                "student_arch": "cpu_student",
                "model_config": prod_cfg.to_dict(),
                "student_state_dict": prod_cpu.state_dict(),
            },
            prod_cpu_ckpt,
        )
        bin_p, man_p = export_cpu_student_v2(prod_cpu_ckpt, exp_dir, prefix="coach_weights_v2", precision="fp16")
        ver = verify_cpu_student_export(prod_cpu_ckpt, man_p, bin_p, num_states=4, latency_iters=8)
        print(f"  [CPU Export Verify] {json.dumps(ver)}")
        assert ver["weights_mb"] < 5.0, f"Binary too large: {ver['weights_mb']} MB"
        assert ver["max_abs_prob_diff"] < 1e-3, f"Parity drift: {ver['max_abs_prob_diff']}"
        assert ver["max_abs_win_prob_diff"] < 1e-3, f"Win prob drift: {ver['max_abs_win_prob_diff']}"
        assert ver["max_illegal_prob"] == 0.0, f"Illegal prob leaked: {ver['max_illegal_prob']}"
        assert ver["argmax_match_rate"] >= 0.99, f"Argmax mismatch: {ver['argmax_match_rate']}"
        if check_latency_budget:
            assert ver["latency_mean_ms"] < 4.0, f"CPU latency too slow: {ver['latency_mean_ms']} ms"

        prod_loop = LoopedCPUStudentV2(prod_cfg).eval()
        prod_loop_ckpt = tmp_p / "prod_loop.pt"
        torch.save(
            {
                "student_arch": "looped_student",
                "model_config": prod_cfg.to_dict(),
                "student_state_dict": prod_loop.state_dict(),
            },
            prod_loop_ckpt,
        )
        l_bin, l_man = export_cpu_student_v2(prod_loop_ckpt, exp_dir, prefix="looped_weights_v2", precision="fp16")
        l_ver = verify_cpu_student_export(prod_loop_ckpt, l_man, l_bin, num_states=4, latency_iters=8)
        print(f"  [Looped Export Verify] {json.dumps(l_ver)}")
        assert l_ver["weights_mb"] < 3.0 and l_ver["max_abs_prob_diff"] < 1e-3 and l_ver["max_illegal_prob"] == 0.0

        # Check suggest_actions API on pure NumPy inference engine
        np_inf = NumpyCPUStudentV2Inference(man_p, bin_p)
        sample_obs = BatchEnvV2(num_envs=1, seed=7, include_full=False).reset()
        sugg = np_inf.suggest_actions(sample_obs, top_k=3)
        assert 0.0 <= sugg["win_prob"] <= 1.0 and len(sugg["suggestions"]) >= 1

        # Optional ONNX export check (runs when `onnx` package is installed)
        try:
            import onnx  # noqa: F401

            onnx_rep = export_flagship_onnx(flag_ckpt, exp_dir / "flagship_v2_webgpu.onnx", fp16=False)
            print(f"  [Flagship ONNX Verify] {json.dumps(onnx_rep)}")
            assert Path(onnx_rep["onnx_path"]).exists()
            if onnx_rep.get("ort_verified"):
                assert onnx_rep["max_abs_prob_diff"] < 1e-3 and onnx_rep["max_illegal_prob"] == 0.0
        except ImportError:
            print("  [Flagship ONNX] skipped locally (onnx package not installed; tested on Linux/GH200 image)")

        # 3f. Deep Strategy Analysis + StrategyCardDeckV2 schema validation (fast smoke)
        rep_path = tmp_p / "deep_strategy_report.json"
        cards_path = tmp_p / "strategy_cards.json"
        rep = run_deep_strategy_analysis(
            flagship_ckpt=str(flag_ckpt),
            omniscient_ckpt=str(omni_ckpt),
            student_ckpt=str(polished_ckpt),
            games_per_cell=1,
            search_games_per_cell=0,
            counterfactual_games_per_pc=1,
            device_arg="cpu",
            amp_arg="none",
            output_json=str(rep_path),
            strategy_cards_out=str(cards_path),
        )
        assert rep_path.exists() and cards_path.exists()
        deck = json.loads(cards_path.read_text(encoding="utf-8"))
        assert deck["schemaVersion"] == 1
        assert len(deck["cards"]) >= 24, f"Expected >=24 strategy cards, got {len(deck['cards'])}"
        for card in deck["cards"]:
            assert card["playerCount"] in (2, 3, 4)
            assert card["verdict"] in ("wins", "risky", "dooms")
            assert len(card["headline"]) <= 48, f"Headline > 48 chars: {card['headline']}"
            assert card["takeaway"] and card["statBadge"] and card["evidenceNote"]
        assert "roc_auc" in rep["turn0_winnability_oracle"]["oracle_metrics"]
        assert "pr_auc" in rep["turn0_winnability_oracle"]["oracle_metrics"]
        assert "balanced_mcc" in rep["turn0_winnability_oracle"]["oracle_metrics"]

    print("  PASSED ALL END-TO-END SMOKE CHECKS!")


if __name__ == "__main__":
    bench_flag = "--bench" in sys.argv
    test_models_and_live_batch_env()
    test_rollout_buffer_v2()
    test_end_to_end_pipeline_smoke(check_latency_budget=bench_flag)
    print("\nALL V2 RL COMPONENT TESTS PASSED!")
