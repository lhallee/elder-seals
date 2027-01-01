"""High-throughput vectorized `BatchEnv` and cloneable `SingleEnv` wrappers
for the L1-cache-packed Numba Elder Seals simulator.
"""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from .catalog import (
    ACT_ADVANCE_DRAW,
    ACT_ADVANCE_SUMMON,
    ACT_CONTINUE_AFTER_DREAD_RISING,
    ACT_CORRESPONDENT_BUS_HOP,
    ACT_CORRESPONDENT_INSANE_RECOVER_CLUE,
    ACT_DEFEAT_CULTIST,
    ACT_DEFEAT_SHOGGOTH,
    ACT_END_ACTIONS,
    ACT_ESOTERICIST_INSANE_MOVE_CULTISTS,
    ACT_ESOTERICIST_MOVE_CULTIST,
    ACT_ESOTERICIST_MOVE_SHOGGOTH,
    ACT_GIVE_CLUE,
    ACT_GIVE_RELIC,
    ACT_PLAY_RELIC,
    ACT_RESOLVE_ATLACH_NACHA,
    ACT_RESOLVE_FOLIO_ORDER,
    ACT_RESOLVE_HAND_LIMIT_DISCARD,
    ACT_RESOLVE_INSANE_SANCTUARY,
    ACT_RESOLVE_SHOGGOTH_TIE_BREAK,
    ACT_RESOLVE_SHUDDE_MELL,
    ACT_RESOLVE_TSATHOGGUA,
    ACT_SEAL_GATE,
    ACT_TAKE_BUS,
    ACT_TAKE_CLUE,
    ACT_TAKE_RELIC,
    ACT_USE_GATE,
    ACT_WALK,
    DIFF_TO_IDX,
    DIFFICULTY_IDS,
    DREAD_CARD_BASE,
    LOCATION_IDS,
    LOCATION_NAMES,
    LOSS_REASONS,
    OLD_ONE_IDS,
    OLD_ONE_NAMES,
    OUTCOME_ONGOING,
    OUTCOME_WON,
    PROMPT_BETWEEN_SUMMONING,
    PROMPT_POST_SUMMONING,
    RELIC_CARD_BASE,
    RELIC_IDS,
    RELIC_NAMES,
    ROLE_IDS,
    ROLE_NAMES,
    ROLE_PAD,
    ROLE_TO_IDX,
    TOWN_IDS,
    TOWN_NAMES,
    card_uid,
)
from .engine import (
    EnvBuffers,
    I_LOC,
    I_ROLE,
    INV_STRIDE,
    MAX_LEGAL_ACTIONS,
    O_GATE_SEALED,
    O_INV,
    O_PROMPT,
    S_ACTIVE_PLAYER,
    S_LOSS_REASON,
    S_NUM_PLAYERS,
    S_OUTCOME,
    S_PROMPT_LEN,
    S_TURN_NUMBER,
)
from .featurizer import (
    ACTION_CAT_DIM,
    ACTION_DENSE_DIM,
    STATE_CAT_DIM,
    STATE_DENSE_DIM,
    compute_potential,
    encode_batch_kernel,
    featurize_legal_actions,
    featurize_state,
    reset_batch_kernel,
    step_batch_kernel,
)
from .featurizer_v2 import (
    ACT_CAT_V2_DIM,
    ACT_DENSE_V2_DIM,
    FOLIO_CAT_DIM,
    FOLIO_MAX_LEN,
    GLOBAL_CAT_DIM,
    GLOBAL_DENSE_DIM,
    HAND_CAT_DIM,
    HAND_DENSE_DIM,
    HAND_MAX_LEN,
    HIDDEN_GLOBAL_DIM,
    HIDDEN_PDECK_CAT_DIM,
    HIDDEN_PDECK_MAX_LEN,
    HIDDEN_RELIC_META_DIM,
    HIDDEN_SDECK_CAT_DIM,
    HIDDEN_SDECK_MAX_LEN,
    INV_CAT_DIM,
    INV_DENSE_DIM,
    LOC_CAT_DIM,
    LOC_DENSE_DIM,
    OO_CAT_DIM,
    OO_DENSE_DIM,
    PDISC_CAT_DIM,
    PDISC_MAX_LEN,
    RELIC_CAT_DIM,
    RELIC_DENSE_DIM,
    encode_full_v2_batch_kernel,
    encode_public_v2_batch_kernel,
    featurize_full_v2_single,
    featurize_public_v2_single,
    step_batch_v2_kernel,
)


def _normalize_difficulties(difficulties: Sequence[str | int]) -> np.ndarray:
    out = []
    for d in difficulties:
        if isinstance(d, str):
            out.append(DIFF_TO_IDX[d])
        else:
            val = int(d)
            if val not in (0, 1, 2):
                raise ValueError(f"Invalid difficulty index: {val}")
            out.append(val)
    if not out:
        raise ValueError("difficulties must be non-empty")
    return np.array(out, dtype=np.int8)


def _normalize_player_counts(player_counts: Sequence[int]) -> np.ndarray:
    out = [int(p) for p in player_counts]
    for p in out:
        if p not in (2, 3, 4):
            raise ValueError(f"Invalid player count: {p}")
    if not out:
        raise ValueError("player_counts must be non-empty")
    return np.array(out, dtype=np.int8)


def _card_label(cid: int) -> str:
    if 0 <= cid < RELIC_CARD_BASE:
        return f"{TOWN_NAMES[cid // 11]} Clue"
    if RELIC_CARD_BASE <= cid < DREAD_CARD_BASE:
        return RELIC_NAMES[cid - RELIC_CARD_BASE]
    return "Dread Rising"


def decode_action_label(bufs: EnvBuffers, env_idx: int, action_idx: int) -> str:
    st = bufs.state_i16[env_idx]
    row = bufs.legal_actions[env_idx, action_idx]
    t = int(row[0])
    a1, a2, a3, a4, a5, a6, a7, a8, a9 = (int(row[i]) for i in range(1, 10))
    np_cnt = int(st[S_NUM_PLAYERS])

    def _p_name(p: int) -> str:
        return ROLE_NAMES[int(st[O_INV + p * INV_STRIDE + I_ROLE])]

    if t == ACT_WALK:
        return f"Walk to {LOCATION_NAMES[a1]} (via {LOCATION_NAMES[a2]})" if a2 >= 0 else f"Walk to {LOCATION_NAMES[a1]}"
    if t == ACT_TAKE_BUS:
        return f"Bus to {LOCATION_NAMES[a1]} ({TOWN_NAMES[a2 // 11]} Clue)"
    if t == ACT_CORRESPONDENT_BUS_HOP:
        return f"Bus Hop to {LOCATION_NAMES[a1]}"
    if t == ACT_USE_GATE:
        return f"Traverse Gate to {LOCATION_NAMES[a1]}"
    if t == ACT_DEFEAT_CULTIST:
        return "Defeat Cultist"
    if t == ACT_DEFEAT_SHOGGOTH:
        return "Defeat Shoggoth"
    if t == ACT_GIVE_CLUE:
        return f"Give {TOWN_NAMES[a2 // 11]} Clue to {_p_name(a1)}"
    if t == ACT_TAKE_CLUE:
        return f"Take {TOWN_NAMES[a2 // 11]} Clue from {_p_name(a1)}"
    if t == ACT_GIVE_RELIC:
        return f"Give {RELIC_NAMES[a3 - RELIC_CARD_BASE]} to {_p_name(a2)}" + (" (Free)" if a4 else "")
    if t == ACT_TAKE_RELIC:
        return f"Take {RELIC_NAMES[a3 - RELIC_CARD_BASE]} from {_p_name(a2)}" + (" (Free)" if a4 else "")
    if t == ACT_SEAL_GATE:
        act_p = int(st[S_ACTIVE_PLAYER])
        town = int(st[O_INV + act_p * INV_STRIDE + I_LOC]) // 6
        return f"Seal {TOWN_NAMES[town]} Gate ({a1} Clues)"
    if t == ACT_ESOTERICIST_MOVE_CULTIST:
        return f"Shift Cultist: {LOCATION_NAMES[a1]} -> {LOCATION_NAMES[a2]}"
    if t == ACT_ESOTERICIST_MOVE_SHOGGOTH:
        return f"Shift Shoggoth: {LOCATION_NAMES[a1]} -> {LOCATION_NAMES[a2]}"
    if t == ACT_ESOTERICIST_INSANE_MOVE_CULTISTS:
        if a1 == 1:
            return f"Shift Cultist: {LOCATION_NAMES[a2]} -> {LOCATION_NAMES[a3]}"
        return f"Shift 2 Cultists: {LOCATION_NAMES[a2]}->{LOCATION_NAMES[a3]}, {LOCATION_NAMES[a4]}->{LOCATION_NAMES[a5]}"
    if t == ACT_CORRESPONDENT_INSANE_RECOVER_CLUE:
        return f"Reclaim {TOWN_NAMES[a1 // 11]} Clue (Free)"
    if t == ACT_PLAY_RELIC:
        rname = RELIC_NAMES[a3]
        if a3 == 0:
            if a4 == 0:
                return f"{rname}: Banish Shoggoth at {LOCATION_NAMES[a5]}"
            if a4 == 1:
                return f"{rname}: Purge {sum(1 for x in (a5, a6, a7, a8) if x >= 0)} Cultists"
            return f"{rname} (No-op)"
        if a3 == 1:
            return f"{rname} (+3 Actions)" if a4 == 0 else f"{rname} (No-op)"
        if a3 == 4:
            return f"{rname}: Ward {TOWN_NAMES[a5]}" if a4 == 0 else f"{rname} (No-op)"
        if a3 == 5:
            return f"{rname}: Recover {TOWN_NAMES[a5 // 11]} Clue" if a4 == 0 else f"{rname} (No-op)"
        if a3 == 7:
            return f"{rname}: Cancel {OLD_ONE_NAMES[a5]}" if a4 == 0 else f"{rname} (No-op)"
        if a3 == 8:
            return f"{rname}: Teleport to {LOCATION_NAMES[a5]}"
        if a3 == 9:
            return f"{rname}: All +1 Sanity" if a4 == 0 else f"{rname}: Restore {_p_name(a5)}"
        if a3 == 11:
            return f"{rname}: Swap {TOWN_NAMES[a5 // 11]} <-> {TOWN_NAMES[a7 // 11]} ({_p_name(a6)})" if a4 == 0 else f"{rname} (No-op)"
        return f"Play {rname}"
    if t == ACT_END_ACTIONS:
        return "End Actions"
    if t == ACT_ADVANCE_DRAW:
        return "Draw 2 Player Cards"
    if t == ACT_CONTINUE_AFTER_DREAD_RISING:
        return "Resolve Next Dread Rising"
    if t == ACT_ADVANCE_SUMMON:
        if st[S_PROMPT_LEN] > 0:
            pk = int(st[O_PROMPT])
            if pk == PROMPT_BETWEEN_SUMMONING:
                return "Continue Summoning"
            if pk == PROMPT_POST_SUMMONING:
                return "Finish Turn"
        return "Begin Summoning Phase"
    if t == ACT_RESOLVE_HAND_LIMIT_DISCARD:
        return f"Discard {_card_label(a2)}"
    if t == ACT_RESOLVE_SHOGGOTH_TIE_BREAK:
        return f"Move Shoggoth to {LOCATION_NAMES[a1]}"
    if t == ACT_RESOLVE_INSANE_SANCTUARY:
        return f"Recover at {LOCATION_NAMES[a2]}"
    if t == ACT_RESOLVE_ATLACH_NACHA:
        return f"{_p_name(a1)}: Lose 1 Sanity" if a2 == 0 else f"{_p_name(a1)}: Place 1 Cultist"
    if t == ACT_RESOLVE_SHUDDE_MELL:
        allocs = (a1, a2, a3, a4)
        parts = [f"{_p_name(p)} -{allocs[p]}" for p in range(np_cnt) if allocs[p] > 0]
        return f"Shudde M'ell Sanity Loss: {', '.join(parts)}"
    if t == ACT_RESOLVE_TSATHOGGUA:
        invs = (a2, a4, a6, a8)
        cards = (a3, a5, a7, a9)
        parts = [f"{_p_name(invs[k])}: {_card_label(cards[k])}" for k in range(a1)]
        return f"Tsathoggua Discard: {', '.join(parts)}"
    if t == ACT_RESOLVE_FOLIO_ORDER:
        cards = (a2, a3, a4, a5)
        return f"Folio Order: {' -> '.join(_card_label(cards[k]) for k in range(a1))}"
    return f"Action({t})"


def decode_ts_action(bufs: EnvBuffers, env_idx: int, action_idx: int) -> dict[str, Any]:
    st = bufs.state_i16[env_idx]
    row = bufs.legal_actions[env_idx, action_idx]
    t = int(row[0])
    a1, a2, a3, a4, a5, a6, a7, a8, a9 = (int(row[i]) for i in range(1, 10))
    np_cnt = int(st[S_NUM_PLAYERS])

    def _inv_id(p: int) -> str:
        return ROLE_IDS[int(st[O_INV + p * INV_STRIDE + I_ROLE])]

    if t == ACT_WALK:
        d: dict[str, Any] = {"type": "walk", "to": LOCATION_IDS[a1]}
        if a2 >= 0:
            d["via"] = LOCATION_IDS[a2]
        return d
    if t == ACT_TAKE_BUS:
        return {"type": "take_bus", "to": LOCATION_IDS[a1], "discardCardUid": card_uid(a2)}
    if t == ACT_CORRESPONDENT_BUS_HOP:
        return {"type": "correspondent_bus_hop", "to": LOCATION_IDS[a1]}
    if t == ACT_USE_GATE:
        return {"type": "use_gate", "to": LOCATION_IDS[a1]}
    if t == ACT_DEFEAT_CULTIST:
        return {"type": "defeat_cultist"}
    if t == ACT_DEFEAT_SHOGGOTH:
        return {"type": "defeat_shoggoth"}
    if t == ACT_GIVE_CLUE:
        return {"type": "give_clue", "toInvestigatorId": _inv_id(a1), "cardUid": card_uid(a2)}
    if t == ACT_TAKE_CLUE:
        return {"type": "take_clue", "fromInvestigatorId": _inv_id(a1), "cardUid": card_uid(a2)}
    if t == ACT_GIVE_RELIC:
        d = {"type": "give_relic", "actorId": _inv_id(a1), "toInvestigatorId": _inv_id(a2), "cardUid": card_uid(a3)}
        if a4 != 0:
            d["asFreeIllusionistAction"] = True
        return d
    if t == ACT_TAKE_RELIC:
        d = {"type": "take_relic", "actorId": _inv_id(a1), "fromInvestigatorId": _inv_id(a2), "cardUid": card_uid(a3)}
        if a4 != 0:
            d["asFreeIllusionistAction"] = True
        return d
    if t == ACT_SEAL_GATE:
        return {"type": "seal_gate", "discardCardUids": [card_uid(int(row[2 + k])) for k in range(a1)]}
    if t == ACT_ESOTERICIST_MOVE_CULTIST:
        d = {"type": "esotericist_move_cultist", "from": LOCATION_IDS[a1], "to": LOCATION_IDS[a2]}
        if a3 >= 0:
            d["via"] = LOCATION_IDS[a3]
        return d
    if t == ACT_ESOTERICIST_MOVE_SHOGGOTH:
        return {"type": "esotericist_move_shoggoth", "from": LOCATION_IDS[a1], "to": LOCATION_IDS[a2]}
    if t == ACT_ESOTERICIST_INSANE_MOVE_CULTISTS:
        moves = [{"from": LOCATION_IDS[a2], "to": LOCATION_IDS[a3]}]
        if a1 == 2:
            moves.append({"from": LOCATION_IDS[a4], "to": LOCATION_IDS[a5]})
        return {"type": "esotericist_insane_move_cultists", "moves": moves}
    if t == ACT_CORRESPONDENT_INSANE_RECOVER_CLUE:
        return {"type": "correspondent_insane_recover_clue", "cardUid": card_uid(a1)}
    if t == ACT_PLAY_RELIC:
        payload: dict[str, Any] = {"relicId": RELIC_IDS[a3]}
        if a3 == 0:
            if a4 == 0:
                payload["mode"] = "shoggoth"
                payload["targetLocation"] = LOCATION_IDS[a5]
            elif a4 == 1:
                payload["mode"] = "cultists"
                payload["targets"] = [LOCATION_IDS[x] for x in (a5, a6, a7, a8) if x >= 0]
            else:
                payload["mode"] = "noop"
        elif a3 == 1:
            payload["mode"] = "extra_actions" if a4 == 0 else "noop"
        elif a3 == 4:
            payload["town"] = TOWN_IDS[a5] if a4 == 0 else None
        elif a3 == 5:
            payload["cardUid"] = card_uid(a5) if a4 == 0 else None
        elif a3 == 7:
            payload["targetOldOneId"] = OLD_ONE_IDS[a5] if a4 == 0 else None
        elif a3 == 8:
            payload["to"] = LOCATION_IDS[a5]
        elif a3 == 9:
            if a4 == 0:
                payload["mode"] = "all_plus_one"
            else:
                payload["mode"] = "one_full"
                payload["targetInvestigatorId"] = _inv_id(a5)
        elif a3 == 11:
            if a4 == 0:
                payload["myClueUid"] = card_uid(a5)
                payload["otherInvestigatorId"] = _inv_id(a6)
                payload["theirClueUid"] = card_uid(a7)
            else:
                payload["mode"] = "noop"
        return {"type": "play_relic", "actorId": _inv_id(a1), "cardUid": card_uid(a2), "payload": payload}
    if t == ACT_END_ACTIONS:
        return {"type": "end_actions"}
    if t == ACT_ADVANCE_DRAW:
        return {"type": "advance_draw"}
    if t == ACT_CONTINUE_AFTER_DREAD_RISING:
        return {"type": "continue_after_dread_rising"}
    if t == ACT_ADVANCE_SUMMON:
        return {"type": "advance_summon"}
    if t == ACT_RESOLVE_HAND_LIMIT_DISCARD:
        return {"type": "resolve_hand_limit_discard", "investigatorId": _inv_id(a1), "cardUid": card_uid(a2)}
    if t == ACT_RESOLVE_SHOGGOTH_TIE_BREAK:
        return {"type": "resolve_shoggoth_tie_break", "chosenNextLocation": LOCATION_IDS[a1]}
    if t == ACT_RESOLVE_INSANE_SANCTUARY:
        return {"type": "resolve_insane_sanctuary", "investigatorId": _inv_id(a1), "sanctuary": LOCATION_IDS[a2]}
    if t == ACT_RESOLVE_ATLACH_NACHA:
        return {"type": "resolve_atlach_nacha", "investigatorId": _inv_id(a1), "choice": "lose_sanity" if a2 == 0 else "place_cultist"}
    if t == ACT_RESOLVE_SHUDDE_MELL:
        vals = (a1, a2, a3, a4)
        return {"type": "resolve_shudde_mell", "allocations": {_inv_id(p): vals[p] for p in range(np_cnt) if vals[p] > 0}}
    if t == ACT_RESOLVE_TSATHOGGUA:
        invs = (a2, a4, a6, a8)
        cards = (a3, a5, a7, a9)
        return {"type": "resolve_tsathoggua", "discards": [{"investigatorId": _inv_id(invs[k]), "cardUid": card_uid(cards[k])} for k in range(a1)]}
    if t == ACT_RESOLVE_FOLIO_ORDER:
        cards = (a2, a3, a4, a5)
        return {"type": "resolve_folio_order", "orderedCardUids": [card_uid(cards[k]) for k in range(a1)]}
    raise ValueError(f"Unknown action type: {t}")


class BatchEnv:
    """Multi-core Numba-parallel vectorized Elder Seals environment."""

    def __init__(
        self,
        num_envs: int,
        difficulties: Sequence[str | int] = DIFFICULTY_IDS,
        player_counts: Sequence[int] = (2, 3, 4),
        gates_to_win: int = 4,
        seed: int = 0,
        auto_advance_forced: bool = True,
        shaping_gamma: float = 1.0,
        pad_actions_to: int | None = None,
    ) -> None:
        self.num_envs = int(num_envs)
        self._diff_choices = _normalize_difficulties(difficulties)
        self._pc_choices = _normalize_player_counts(player_counts)
        self._gates_to_win = int(gates_to_win)
        self.auto_advance_forced = bool(auto_advance_forced)
        self.shaping_gamma = np.float32(shaping_gamma)
        self.pad_actions_to = pad_actions_to
        self._rng = np.random.default_rng(int(seed))

        self.bufs = EnvBuffers.allocate(self.num_envs)
        self._potentials = np.zeros(self.num_envs, dtype=np.float32)

        self._out_term = np.zeros(self.num_envs, dtype=np.float32)
        self._out_shaping = np.zeros(self.num_envs, dtype=np.float32)
        self._out_done = np.zeros(self.num_envs, dtype=np.bool_)
        self._fin_meta = np.zeros((self.num_envs, 9), dtype=np.int32)
        self._fin_roles = np.zeros((self.num_envs, 4), dtype=np.int8)
        self._fin_relics = np.zeros((self.num_envs, 12), dtype=np.int8)

        self._obs_state_cat = np.empty((self.num_envs, STATE_CAT_DIM), dtype=np.int32)
        self._obs_state_dense = np.empty((self.num_envs, STATE_DENSE_DIM), dtype=np.float32)
        self._obs_act_cat = np.empty((self.num_envs, MAX_LEGAL_ACTIONS, ACTION_CAT_DIM), dtype=np.int32)
        self._obs_act_dense = np.empty((self.num_envs, MAX_LEGAL_ACTIONS, ACTION_DENSE_DIM), dtype=np.float32)
        self._obs_legal_mask = np.empty((self.num_envs, MAX_LEGAL_ACTIONS), dtype=np.bool_)

    def set_curriculum(
        self,
        difficulties: Sequence[str | int] | None = None,
        player_counts: Sequence[int] | None = None,
        gates_to_win: int | None = None,
    ) -> None:
        if difficulties is not None:
            self._diff_choices = _normalize_difficulties(difficulties)
        if player_counts is not None:
            self._pc_choices = _normalize_player_counts(player_counts)
        if gates_to_win is not None:
            if gates_to_win not in (1, 2, 3, 4):
                raise ValueError(f"gates_to_win must be in 1..4, got {gates_to_win}")
            self._gates_to_win = int(gates_to_win)

    def _sample_reset_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seeds = self._rng.integers(1, 0x7FFFFFFF, size=self.num_envs, dtype=np.int64)
        diffs = self._diff_choices[self._rng.integers(0, len(self._diff_choices), size=self.num_envs)].astype(np.int8, copy=False)
        pcs = self._pc_choices[self._rng.integers(0, len(self._pc_choices), size=self.num_envs)].astype(np.int8, copy=False)
        return seeds, diffs, pcs

    def _build_obs(self) -> dict[str, np.ndarray]:
        max_k = int(self.bufs.legal_counts.max()) if self.num_envs > 0 else 1
        k_pad = max(1, max_k if self.pad_actions_to is None else max(self.pad_actions_to, max_k))
        act_cat = self._obs_act_cat[:, :k_pad, :]
        act_dense = self._obs_act_dense[:, :k_pad, :]
        legal_mask = self._obs_legal_mask[:, :k_pad]

        encode_batch_kernel(
            self.bufs.state_i16,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            k_pad,
            self._obs_state_cat,
            self._obs_state_dense,
            act_cat,
            act_dense,
            legal_mask,
        )
        return {
            "state_cat": self._obs_state_cat.copy(),
            "state_dense": self._obs_state_dense.copy(),
            "action_cat": np.ascontiguousarray(act_cat),
            "action_dense": np.ascontiguousarray(act_dense),
            "legal_mask": np.ascontiguousarray(legal_mask),
            "legal_counts": self.bufs.legal_counts.copy(),
        }

    def reset(self) -> dict[str, np.ndarray]:
        seeds, diffs, pcs = self._sample_reset_params()
        roles = np.full((self.num_envs, 4), -1, dtype=np.int8)
        reset_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            seeds,
            diffs,
            pcs,
            roles,
            self._gates_to_win,
            self.auto_advance_forced,
            self._potentials,
        )
        return self._build_obs()

    def step(
        self, action_indices: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        acts = np.ascontiguousarray(action_indices, dtype=np.int32)
        reset_seeds, reset_diffs, reset_pcs = self._sample_reset_params()
        step_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            acts,
            self.auto_advance_forced,
            True,
            self.shaping_gamma,
            reset_seeds,
            reset_diffs,
            reset_pcs,
            self._gates_to_win,
            self._potentials,
            self._out_term,
            self._out_shaping,
            self._out_done,
            self._fin_meta,
            self._fin_roles,
            self._fin_relics,
        )

        finished_episodes: list[dict[str, Any]] = []
        for e in np.flatnonzero(self._out_done):
            ei = int(e)
            m = self._fin_meta[ei]
            pc = int(m[3])
            lr_code = int(m[1])
            rl = int(m[8])
            finished_episodes.append(
                {
                    "env_idx": ei,
                    "won": bool(m[0]),
                    "loss_reason": LOSS_REASONS[lr_code - 1] if lr_code > 0 else None,
                    "difficulty": int(m[2]),
                    "player_count": pc,
                    "gates_sealed": int(m[4]),
                    "turns": int(m[5]),
                    "steps": int(m[6]),
                    "role_ids": tuple(int(self._fin_roles[ei, j]) for j in range(pc)),
                    "relics_played": tuple(int(self._fin_relics[ei, j]) for j in range(rl)),
                    "first_action_type": int(m[7]),
                }
            )

        obs = self._build_obs()
        return (
            obs,
            self._out_term.copy(),
            self._out_shaping.copy(),
            self._out_done.copy(),
            {"finished_episodes": finished_episodes},
        )


class SingleEnv:
    """Single-game cloneable environment for lookahead eval, parity, and AI Coach."""

    def __init__(
        self,
        difficulty: str | int = "standard",
        player_count: int = 4,
        gates_to_win: int = 4,
        seed: int = 0,
        roles: Sequence[str | int] | None = None,
        auto_advance_forced: bool = False,
        shaping_gamma: float = 1.0,
    ) -> None:
        self._diff = int(DIFF_TO_IDX[difficulty] if isinstance(difficulty, str) else difficulty)
        self._pc = int(player_count)
        self._gates_to_win = int(gates_to_win)
        self._seed = int(seed)
        self._roles_override = self._parse_roles(roles)
        self.auto_advance_forced = bool(auto_advance_forced)
        self.shaping_gamma = np.float32(shaping_gamma)
        self.bufs = EnvBuffers.allocate(1)
        self._potentials = np.zeros(1, dtype=np.float32)

        self._out_term = np.zeros(1, dtype=np.float32)
        self._out_shaping = np.zeros(1, dtype=np.float32)
        self._out_done = np.zeros(1, dtype=np.bool_)
        self._fin_meta = np.zeros((1, 9), dtype=np.int32)
        self._fin_roles = np.zeros((1, 4), dtype=np.int8)
        self._fin_relics = np.zeros((1, 12), dtype=np.int8)

    @staticmethod
    def _parse_roles(roles: Sequence[str | int] | None) -> np.ndarray:
        arr = np.full((1, 4), -1, dtype=np.int8)
        if roles is not None:
            for i, r in enumerate(roles):
                arr[0, i] = ROLE_TO_IDX[r] if isinstance(r, str) else int(r)
            for i in range(len(roles), 4):
                arr[0, i] = ROLE_PAD
        return arr

    def reset(
        self,
        seed: int | None = None,
        difficulty: str | int | None = None,
        player_count: int | None = None,
        roles: Sequence[str | int] | None = None,
    ) -> dict[str, np.ndarray]:
        if seed is not None:
            self._seed = int(seed)
        if difficulty is not None:
            self._diff = int(DIFF_TO_IDX[difficulty] if isinstance(difficulty, str) else difficulty)
        if player_count is not None:
            self._pc = int(player_count)
        if roles is not None:
            self._roles_override = self._parse_roles(roles)

        reset_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            np.array([self._seed], dtype=np.int64),
            np.array([self._diff], dtype=np.int8),
            np.array([self._pc], dtype=np.int8),
            self._roles_override,
            self._gates_to_win,
            self.auto_advance_forced,
            self._potentials,
        )
        return self.featurize()

    def clone(self) -> "SingleEnv":
        other = SingleEnv.__new__(SingleEnv)
        other._diff = self._diff
        other._pc = self._pc
        other._gates_to_win = self._gates_to_win
        other._seed = self._seed
        other._roles_override = self._roles_override.copy()
        other.auto_advance_forced = self.auto_advance_forced
        other.shaping_gamma = self.shaping_gamma
        other.bufs = self.bufs.clone()
        other._potentials = self._potentials.copy()
        other._out_term = np.zeros(1, dtype=np.float32)
        other._out_shaping = np.zeros(1, dtype=np.float32)
        other._out_done = np.zeros(1, dtype=np.bool_)
        other._fin_meta = np.zeros((1, 9), dtype=np.int32)
        other._fin_roles = np.zeros((1, 4), dtype=np.int8)
        other._fin_relics = np.zeros((1, 12), dtype=np.int8)
        return other

    def featurize(self) -> dict[str, np.ndarray]:
        sc, sd = featurize_state(self.bufs, 0)
        ac, ad, lm = featurize_legal_actions(self.bufs, 0)
        return {
            "state_cat": sc,
            "state_dense": sd,
            "action_cat": ac,
            "action_dense": ad,
            "legal_mask": lm,
            "legal_counts": int(self.bufs.legal_counts[0]),
        }

    def step(
        self, action_idx: int
    ) -> tuple[dict[str, np.ndarray], float, float, bool, dict[str, Any]]:
        step_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            np.array([int(action_idx)], dtype=np.int32),
            self.auto_advance_forced,
            False,
            self.shaping_gamma,
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int8),
            np.zeros(1, dtype=np.int8),
            self._gates_to_win,
            self._potentials,
            self._out_term,
            self._out_shaping,
            self._out_done,
            self._fin_meta,
            self._fin_roles,
            self._fin_relics,
        )
        done = bool(self._out_done[0])
        info: dict[str, Any] = {}
        if done:
            m = self._fin_meta[0]
            pc = int(m[3])
            lr_code = int(m[1])
            rl = int(m[8])
            ep = {
                "env_idx": 0,
                "won": bool(m[0]),
                "loss_reason": LOSS_REASONS[lr_code - 1] if lr_code > 0 else None,
                "difficulty": int(m[2]),
                "player_count": pc,
                "gates_sealed": int(m[4]),
                "turns": int(m[5]),
                "steps": int(m[6]),
                "role_ids": tuple(int(self._fin_roles[0, j]) for j in range(pc)),
                "relics_played": tuple(int(self._fin_relics[0, j]) for j in range(rl)),
                "first_action_type": int(m[7]),
            }
            info = {"finished_episodes": [ep], **ep}
        return self.featurize(), float(self._out_term[0]), float(self._out_shaping[0]), done, info

    @property
    def is_done(self) -> bool:
        return int(self.bufs.state_i16[0, S_OUTCOME]) != OUTCOME_ONGOING

    @property
    def num_legal_actions(self) -> int:
        return int(self.bufs.legal_counts[0])

    @property
    def gates_sealed(self) -> int:
        return int(self.bufs.state_i16[0, O_GATE_SEALED : O_GATE_SEALED + 4].sum())

    @property
    def turn_number(self) -> int:
        return int(self.bufs.state_i16[0, S_TURN_NUMBER])

    @property
    def potential(self) -> float:
        return compute_potential(self.bufs, 0)

    def get_outcome(self) -> tuple[str, str | None]:
        st = self.bufs.state_i16[0]
        oc = int(st[S_OUTCOME])
        if oc == OUTCOME_ONGOING:
            return ("ongoing", None)
        if oc == OUTCOME_WON:
            return ("won", None)
        lr = int(st[S_LOSS_REASON])
        return ("lost", LOSS_REASONS[lr - 1] if lr > 0 else None)

    def get_action_labels(self) -> list[str]:
        n = int(self.bufs.legal_counts[0])
        return [decode_action_label(self.bufs, 0, i) for i in range(n)]

    def get_ts_actions(self) -> list[dict[str, Any]]:
        n = int(self.bufs.legal_counts[0])
        return [decode_ts_action(self.bufs, 0, i) for i in range(n)]


# ---------------------------------------------------------------------------
# V2 Vectorized Batch Environment (`BatchEnvV2`) & Cloneable `SingleEnvV2`
# ---------------------------------------------------------------------------

class BatchEnvV2:
    """Multi-core Numba-parallel vectorized Elder Seals environment (V2).

    Emits structured entity-token public observations (`loc_cat..legal_counts`)
    plus a strictly separate `"full"` sub-dict (when `include_full=True`) for
    Asymmetric Actor-Critic PPO (`FullStateCriticV2`) and `OmniscientOracleV2`.
    """

    def __init__(
        self,
        num_envs: int,
        difficulties: Sequence[str | int] = DIFFICULTY_IDS,
        player_counts: Sequence[int] = (2, 3, 4),
        gates_to_win: int = 4,
        seed: int = 0,
        auto_advance_forced: bool = True,
        shaping_gamma: float = 1.0,
        include_full: bool = True,
        loss_reward: float = 0.0,
        pad_actions_to: int | None = None,
    ) -> None:
        self.num_envs = int(num_envs)
        self._diff_choices = _normalize_difficulties(difficulties)
        self._pc_choices = _normalize_player_counts(player_counts)
        self._gates_to_win = int(gates_to_win)
        self.auto_advance_forced = bool(auto_advance_forced)
        self.shaping_gamma = np.float32(shaping_gamma)
        self.include_full = bool(include_full)
        self.loss_reward = np.float32(loss_reward)
        self.pad_actions_to = pad_actions_to
        self._rng = np.random.default_rng(int(seed))

        self.bufs = EnvBuffers.allocate(self.num_envs)
        self._potentials = np.zeros(self.num_envs, dtype=np.float32)

        self._out_term = np.zeros(self.num_envs, dtype=np.float32)
        self._out_shaping = np.zeros(self.num_envs, dtype=np.float32)
        self._out_done = np.zeros(self.num_envs, dtype=np.bool_)
        self._fin_meta = np.zeros((self.num_envs, 9), dtype=np.int32)
        self._fin_roles = np.zeros((self.num_envs, 4), dtype=np.int8)
        self._fin_relics = np.zeros((self.num_envs, 12), dtype=np.int8)

        # Pre-allocated V2 public observation buffers (zero per-step allocation)
        n = self.num_envs
        self._loc_cat = np.empty((n, 24, LOC_CAT_DIM), dtype=np.int16)
        self._loc_dense = np.empty((n, 24, LOC_DENSE_DIM), dtype=np.float32)
        self._inv_cat = np.empty((n, 4, INV_CAT_DIM), dtype=np.int16)
        self._inv_dense = np.empty((n, 4, INV_DENSE_DIM), dtype=np.float32)
        self._oo_cat = np.empty((n, 7, OO_CAT_DIM), dtype=np.int16)
        self._oo_dense = np.empty((n, 7, OO_DENSE_DIM), dtype=np.float32)
        self._relic_cat = np.empty((n, 12, RELIC_CAT_DIM), dtype=np.int16)
        self._relic_dense = np.empty((n, 12, RELIC_DENSE_DIM), dtype=np.float32)
        self._folio_cat = np.empty((n, FOLIO_MAX_LEN, FOLIO_CAT_DIM), dtype=np.int16)
        self._folio_mask = np.empty((n, FOLIO_MAX_LEN), dtype=np.bool_)
        self._hand_cat = np.empty((n, HAND_MAX_LEN, HAND_CAT_DIM), dtype=np.int16)
        self._hand_dense = np.empty((n, HAND_MAX_LEN, HAND_DENSE_DIM), dtype=np.float32)
        self._hand_mask = np.empty((n, HAND_MAX_LEN), dtype=np.bool_)
        self._pdisc_cat = np.empty((n, PDISC_MAX_LEN, PDISC_CAT_DIM), dtype=np.int16)
        self._pdisc_mask = np.empty((n, PDISC_MAX_LEN), dtype=np.bool_)
        self._global_cat = np.empty((n, GLOBAL_CAT_DIM), dtype=np.int16)
        self._global_dense = np.empty((n, GLOBAL_DENSE_DIM), dtype=np.float32)
        self._act_cat = np.empty((n, MAX_LEGAL_ACTIONS, ACT_CAT_V2_DIM), dtype=np.int16)
        self._act_dense = np.empty((n, MAX_LEGAL_ACTIONS, ACT_DENSE_V2_DIM), dtype=np.float32)
        self._legal_mask = np.empty((n, MAX_LEGAL_ACTIONS), dtype=np.bool_)

        # Pre-allocated V2 full-state hidden buffers
        self._h_pdeck_cat = np.empty((n, HIDDEN_PDECK_MAX_LEN, HIDDEN_PDECK_CAT_DIM), dtype=np.int16)
        self._h_pdeck_mask = np.empty((n, HIDDEN_PDECK_MAX_LEN), dtype=np.bool_)
        self._h_sdeck_cat = np.empty((n, HIDDEN_SDECK_MAX_LEN, HIDDEN_SDECK_CAT_DIM), dtype=np.int16)
        self._h_sdeck_mask = np.empty((n, HIDDEN_SDECK_MAX_LEN), dtype=np.bool_)
        self._h_oo_id = np.empty((n, 7), dtype=np.int16)
        self._h_relic_meta = np.empty((n, 12, HIDDEN_RELIC_META_DIM), dtype=np.float32)
        self._h_global = np.empty((n, HIDDEN_GLOBAL_DIM), dtype=np.float32)

    def set_curriculum(
        self,
        difficulties: Sequence[str | int] | None = None,
        player_counts: Sequence[int] | None = None,
        gates_to_win: int | None = None,
    ) -> None:
        if difficulties is not None:
            self._diff_choices = _normalize_difficulties(difficulties)
        if player_counts is not None:
            self._pc_choices = _normalize_player_counts(player_counts)
        if gates_to_win is not None:
            if gates_to_win not in (1, 2, 3, 4):
                raise ValueError(f"gates_to_win must be in 1..4, got {gates_to_win}")
            self._gates_to_win = int(gates_to_win)

    def _sample_reset_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seeds = self._rng.integers(1, 0x7FFFFFFF, size=self.num_envs, dtype=np.int64)
        diffs = self._diff_choices[self._rng.integers(0, len(self._diff_choices), size=self.num_envs)].astype(np.int8, copy=False)
        pcs = self._pc_choices[self._rng.integers(0, len(self._pc_choices), size=self.num_envs)].astype(np.int8, copy=False)
        return seeds, diffs, pcs

    def featurize_full(self) -> dict[str, np.ndarray]:
        encode_full_v2_batch_kernel(
            self.bufs.state_i16,
            self._h_pdeck_cat,
            self._h_pdeck_mask,
            self._h_sdeck_cat,
            self._h_sdeck_mask,
            self._h_oo_id,
            self._h_relic_meta,
            self._h_global,
        )
        return {
            "hidden_pdeck_cat": self._h_pdeck_cat.copy(),
            "hidden_pdeck_mask": self._h_pdeck_mask.copy(),
            "hidden_sdeck_cat": self._h_sdeck_cat.copy(),
            "hidden_sdeck_mask": self._h_sdeck_mask.copy(),
            "hidden_oo_id": self._h_oo_id.copy(),
            "hidden_relic_meta": self._h_relic_meta.copy(),
            "hidden_global": self._h_global.copy(),
        }

    def _build_obs(self) -> dict[str, Any]:
        max_k = int(self.bufs.legal_counts.max()) if self.num_envs > 0 else 1
        k_pad = max(1, max_k if self.pad_actions_to is None else max(int(self.pad_actions_to), max_k))
        act_cat = self._act_cat[:, :k_pad, :]
        act_dense = self._act_dense[:, :k_pad, :]
        legal_mask = self._legal_mask[:, :k_pad]

        encode_public_v2_batch_kernel(
            self.bufs.state_i16,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            k_pad,
            self._loc_cat,
            self._loc_dense,
            self._inv_cat,
            self._inv_dense,
            self._oo_cat,
            self._oo_dense,
            self._relic_cat,
            self._relic_dense,
            self._folio_cat,
            self._folio_mask,
            self._hand_cat,
            self._hand_dense,
            self._hand_mask,
            self._pdisc_cat,
            self._pdisc_mask,
            self._global_cat,
            self._global_dense,
            act_cat,
            act_dense,
            legal_mask,
        )
        obs: dict[str, Any] = {
            "loc_cat": self._loc_cat.copy(),
            "loc_dense": self._loc_dense.copy(),
            "inv_cat": self._inv_cat.copy(),
            "inv_dense": self._inv_dense.copy(),
            "oo_cat": self._oo_cat.copy(),
            "oo_dense": self._oo_dense.copy(),
            "relic_cat": self._relic_cat.copy(),
            "relic_dense": self._relic_dense.copy(),
            "folio_cat": self._folio_cat.copy(),
            "folio_mask": self._folio_mask.copy(),
            "hand_cat": self._hand_cat.copy(),
            "hand_dense": self._hand_dense.copy(),
            "hand_mask": self._hand_mask.copy(),
            "pdisc_cat": self._pdisc_cat.copy(),
            "pdisc_mask": self._pdisc_mask.copy(),
            "global_cat": self._global_cat.copy(),
            "global_dense": self._global_dense.copy(),
            "act_cat": np.ascontiguousarray(act_cat),
            "act_dense": np.ascontiguousarray(act_dense),
            "legal_mask": np.ascontiguousarray(legal_mask),
            "legal_counts": self.bufs.legal_counts.copy(),
        }
        if self.include_full:
            obs["full"] = self.featurize_full()
        return obs

    def reset(self) -> dict[str, Any]:
        seeds, diffs, pcs = self._sample_reset_params()
        roles = np.full((self.num_envs, 4), -1, dtype=np.int8)
        reset_batch_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            seeds,
            diffs,
            pcs,
            roles,
            self._gates_to_win,
            self.auto_advance_forced,
            self._potentials,
        )
        return self._build_obs()

    def step(
        self, action_indices: np.ndarray
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        acts = np.ascontiguousarray(action_indices, dtype=np.int32)
        reset_seeds, reset_diffs, reset_pcs = self._sample_reset_params()
        step_batch_v2_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            acts,
            self.auto_advance_forced,
            True,
            self.shaping_gamma,
            self.loss_reward,
            reset_seeds,
            reset_diffs,
            reset_pcs,
            self._gates_to_win,
            self._potentials,
            self._out_term,
            self._out_shaping,
            self._out_done,
            self._fin_meta,
            self._fin_roles,
            self._fin_relics,
        )

        finished_episodes: list[dict[str, Any]] = []
        for e in np.flatnonzero(self._out_done):
            ei = int(e)
            m = self._fin_meta[ei]
            pc = int(m[3])
            lr_code = int(m[1])
            rl = int(m[8])
            finished_episodes.append(
                {
                    "env_idx": ei,
                    "won": bool(m[0]),
                    "loss_reason": LOSS_REASONS[lr_code - 1] if lr_code > 0 else None,
                    "difficulty": int(m[2]),
                    "player_count": pc,
                    "gates_sealed": int(m[4]),
                    "turns": int(m[5]),
                    "steps": int(m[6]),
                    "role_ids": tuple(int(self._fin_roles[ei, j]) for j in range(pc)),
                    "relics_played": tuple(int(self._fin_relics[ei, j]) for j in range(rl)),
                    "first_action_type": int(m[7]),
                }
            )

        obs = self._build_obs()
        return (
            obs,
            self._out_term.copy(),
            self._out_shaping.copy(),
            self._out_done.copy(),
            {"finished_episodes": finished_episodes},
        )


class SingleEnvV2(SingleEnv):
    """Single-game cloneable V2 environment supporting both V2 (public/full) and V1 obs."""

    def __init__(
        self,
        difficulty: str | int = "standard",
        player_count: int = 4,
        gates_to_win: int = 4,
        seed: int = 0,
        roles: Sequence[str | int] | None = None,
        auto_advance_forced: bool = False,
        shaping_gamma: float = 1.0,
        include_full: bool = False,
        loss_reward: float = 0.0,
    ) -> None:
        super().__init__(
            difficulty=difficulty,
            player_count=player_count,
            gates_to_win=gates_to_win,
            seed=seed,
            roles=roles,
            auto_advance_forced=auto_advance_forced,
            shaping_gamma=shaping_gamma,
        )
        self.include_full = bool(include_full)
        self.loss_reward = np.float32(loss_reward)

    def clone(self) -> "SingleEnvV2":
        other = SingleEnvV2.__new__(SingleEnvV2)
        other._diff = self._diff
        other._pc = self._pc
        other._gates_to_win = self._gates_to_win
        other._seed = self._seed
        other._roles_override = self._roles_override.copy()
        other.auto_advance_forced = self.auto_advance_forced
        other.shaping_gamma = self.shaping_gamma
        other.include_full = self.include_full
        other.loss_reward = self.loss_reward
        other.bufs = self.bufs.clone()
        other._potentials = self._potentials.copy()
        other._out_term = np.zeros(1, dtype=np.float32)
        other._out_shaping = np.zeros(1, dtype=np.float32)
        other._out_done = np.zeros(1, dtype=np.bool_)
        other._fin_meta = np.zeros((1, 9), dtype=np.int32)
        other._fin_roles = np.zeros((1, 4), dtype=np.int8)
        other._fin_relics = np.zeros((1, 12), dtype=np.int8)
        return other

    def featurize_v1(self) -> dict[str, np.ndarray]:
        return super().featurize()

    def featurize_full(self) -> dict[str, np.ndarray]:
        return featurize_full_v2_single(self.bufs, 0)

    def featurize_v2(self, include_full: bool | None = None) -> dict[str, Any]:
        inc = self.include_full if include_full is None else bool(include_full)
        obs: dict[str, Any] = featurize_public_v2_single(self.bufs, 0)
        if inc:
            obs["full"] = featurize_full_v2_single(self.bufs, 0)
        return obs

    def featurize(self) -> dict[str, Any]:
        return self.featurize_v2(include_full=self.include_full)

    def step(
        self, action_idx: int
    ) -> tuple[dict[str, Any], float, float, bool, dict[str, Any]]:
        step_batch_v2_kernel(
            self.bufs.state_i16,
            self.bufs.rng_state,
            self.bufs.seed,
            self.bufs.legal_actions,
            self.bufs.legal_counts,
            np.array([int(action_idx)], dtype=np.int32),
            self.auto_advance_forced,
            False,
            self.shaping_gamma,
            self.loss_reward,
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int8),
            np.zeros(1, dtype=np.int8),
            self._gates_to_win,
            self._potentials,
            self._out_term,
            self._out_shaping,
            self._out_done,
            self._fin_meta,
            self._fin_roles,
            self._fin_relics,
        )
        done = bool(self._out_done[0])
        info: dict[str, Any] = {}
        if done:
            m = self._fin_meta[0]
            pc = int(m[3])
            lr_code = int(m[1])
            rl = int(m[8])
            ep = {
                "env_idx": 0,
                "won": bool(m[0]),
                "loss_reason": LOSS_REASONS[lr_code - 1] if lr_code > 0 else None,
                "difficulty": int(m[2]),
                "player_count": pc,
                "gates_sealed": int(m[4]),
                "turns": int(m[5]),
                "steps": int(m[6]),
                "role_ids": tuple(int(self._fin_roles[0, j]) for j in range(pc)),
                "relics_played": tuple(int(self._fin_relics[0, j]) for j in range(rl)),
                "first_action_type": int(m[7]),
            }
            info = {"finished_episodes": [ep], **ep}
        return self.featurize(), float(self._out_term[0]), float(self._out_shaping[0]), done, info
