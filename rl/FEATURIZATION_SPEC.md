# Elder Seals RL Featurization Specification (v1)

Canonical state and legal-action tensor schema shared 1:1 between:
- Python/Numba training simulator (`rl/sim/featurizer.py`)
- PyTorch shared-weights policy/value network (`rl/model/policy.py`)
- Zero-dependency browser TypeScript inference (`src/ai/`)

## 1. Strict Public-Information Guarantee

Observations MUST ONLY depend on information legally visible to the table:
- Board state (Cultists, Shoggoths, Gate sealed/warded status)
- All investigators' roles, locations, sanity, insanity, and hands (cooperative open-hand game)
- Revealed Old Ones (and whether canceled by Sigil of Leng); **unrevealed Old One track slots MUST emit `12` (`UNREVEALED`)**
- Player Discard pile, Removed Relics, Summoning Discard pile, card counts (`playerDeck.length`, `summoningDeck.length`, `relicReserve.length`, `removedDreadRisingCount`)
- Public belief state reconstructed strictly from public events (`src/ui/tacticalCues.ts`):
  - Summoning Hot Top-Deck Waves (`wave_loc_depth[24]`)
  - Dread Rising Pile Outlook (`dread_safe_cards`, `dread_next_draw_prob`, accounting for `bowdoin_folio` play timing)
  - Public Clue counts (`unseen_clues_per_town[4]`)
- During an active `bowdoin_folio_order` prompt ONLY, the `<= 4` `peekedCards` are publicly revealed for ordering in the action features.

Hidden deck orders (`playerDeck`, `summoningDeck`, `relicReserve`, `unusedOldOnes`, unrevealed `oldOneTrack` slots) NEVER enter any feature.

## 2. Canonical Index Tables (Exact Match to `src/engine/catalog.ts`)

| Table | Vocab | Pad / None | Ordered IDs |
|---|---:|---:|---|
| `TOWN_IDS` | `5` | `4` | `0:portland`, `1:bangor`, `2:eastport`, `3:bar_harbor` |
| `LOCATION_IDS` | `25` | `24` | `0:union_station`, `1:observatory_hill`, `2:old_port_precinct`, `3:portland_head_light`, `4:custom_house_lodge`, `5:munjoy_wharf`, `6:kenduskeag_cafe`, `7:sawmill_ruins`, `8:cedar_chapel`, `9:penobscot_inn`, `10:timber_homestead`, `11:caribou_bog`, `12:quoddy_shipyard`, `13:passamaquoddy_infirmary`, `14:sardine_cannery`, `15:old_sow_promenade`, `16:tidewater_curios`, `17:tidal_wharves`, `18:acadia_pines`, `19:jordan_pond_lodge`, `20:harbor_fish_market`, `21:thunder_hole_wharf`, `22:criterion_theater`, `23:bass_harbor_light` |
| `ROLE_IDS` | `8` | `7` | `0:investigator`, `1:physician`, `2:chauffeur`, `3:slayer`, `4:illusionist`, `5:esotericist`, `6:correspondent` |
| `OLD_ONE_IDS` | `13` | `12` | `0:cthulhu`, `1:azathoth`, `2:atlach_nacha`, `3:dagon`, `4:hastur`, `5:ithaqua`, `6:nyarlathotep`, `7:shub_niggurath`, `8:shudde_mell`, `9:tsathoggua`, `10:yig`, `11:yog_sothoth` |
| `RELIC_IDS` | `13` | `12` | `0:beacon_lamp`, `1:scrimshaw_idol`, `2:granite_fetish`, `3:bowdoin_folio`, `4:granite_ward_stone`, `5:mariners_sandglass`, `6:fresnel_lens`, `7:sigil_of_leng`, `8:silver_harbor_key`, `9:fog_bell_chime`, `10:caulked_iron_box`, `11:binnacle_mirror` |
| `DIFFICULTY_IDS` | `3` | - | `0:introductory`, `1:standard`, `2:expert` |
| `PLAYER_COUNT_ID` | `3` | - | `0:2P`, `1:3P`, `2:4P` (`num_players - 2`) |
| `PLAYER_REL` | `5` | `4` | `(player_idx - active_player_idx) % num_players` in `0..3` |
| `PHASE_PROMPT_IDS` | `16` | - | `0:actions`, `1:draw`, `2:summon`, `3:game_over`, `4:hand_limit_discard`, `5:shoggoth_tie_break`, `6:insane_seal_sanctuary`, `7:atlach_nacha_choice`, `8:shudde_mell_loss`, `9:tsathoggua_discard`, `10:bowdoin_folio_order`, `11:between_dread_rising`, `12:insane_illusionist_must_play_relic`, `13..15:reserved` |
| `ACTION_TYPE_IDS` | `28` | `27` | `0:walk`, `1:take_bus`, `2:correspondent_bus_hop`, `3:use_gate`, `4:defeat_cultist`, `5:defeat_shoggoth`, `6:give_clue`, `7:take_clue`, `8:give_relic`, `9:take_relic`, `10:seal_gate`, `11:esotericist_move_cultist`, `12:esotericist_move_shoggoth`, `13:esotericist_insane_move_cultists`, `14:correspondent_insane_recover_clue`, `15:play_relic`, `16:end_actions`, `17:advance_draw`, `18:continue_after_dread_rising`, `19:advance_summon`, `20:resolve_hand_limit_discard`, `21:resolve_shoggoth_tie_break`, `22:resolve_insane_sanctuary`, `23:resolve_atlach_nacha`, `24:resolve_shudde_mell`, `25:resolve_tsathoggua`, `26:resolve_folio_order` |

## 3. State Observation Tensors

### 3.1 `state_cat`: `int32[18]` (Active-Investigator-First Ego-Centric Order)

| Slice | Field | Vocab | Rule |
|---|---|---:|---|
| `0..3` | `role_ids[4]` | `8` | `inv[(active + r) % N].role` for `r < N`, else `7` |
| `4..7` | `loc_ids[4]` | `25` | `inv[(active + r) % N].loc` for `r < N`, else `24` |
| `8..14` | `old_one_ids[7]` | `13` | `slot.oldOneId` if `slot.revealed`, else `12` |
| `15` | `difficulty_id` | `3` | `0..2` |
| `16` | `player_count_id` | `3` | `N - 2` (`0..2`) |
| `17` | `phase_prompt_id` | `16` | If prompt active: `3 + prompt_kind` (`4..12`); else `turn_phase` (`0..3`) |

### 3.2 `state_dense`: `float32[344]`

Concatenation of 3 contiguous blocks: `locations (216) | players (88) | globals (40)`.

#### Block 0: Per-Location Features (`[0:216]`, stride `9` for `loc = 0..23`)

| Local Offset | Feature | Formula |
|---:|---|---|
| `0` | `cultists_norm` | `cultists[loc] / 3.0` |
| `1` | `shoggoths_norm` | `shoggoths[loc] / 3.0` |
| `2` | `is_open_gate` | `1.0` if gate and not sealed, else `0.0` |
| `3` | `is_sealed_gate` | `1.0` if gate and sealed, else `0.0` |
| `4` | `is_warded` | `1.0` if `gates[town(loc)].warded`, else `0.0` |
| `5` | `bfs_dist_open_gate` | `min(dist_to_nearest_open_gate(loc), 8) / 8.0` (`1.0` if all sealed) |
| `6` | `in_hot_top_wave` | `1.0` if `loc` in top reshuffled Summoning wave (`waves[0]`), else `0.0` |
| `7` | `in_summon_discard` | `1.0` if `loc` in `summoningDiscard`, else `0.0` |
| `8` | `has_shoggoth_icon` | `1.0` if `LOCATIONS[loc].hasShoggothMoveIcon`, else `0.0` |

#### Block 1: Per-Player Features (`[216:304]`, stride `22` for ego slot `r = 0..3`; all `0.0` if `r >= N`)

Let `p = (active + r) % N`. Let `prompt_owner` be the prompt-owning player (`hand_limit_discard`, `insane_seal_sanctuary`, `bowdoin_folio_order`, `insane_illusionist_must_play_relic`, or `atlach_nacha_choice.pendingInvestigatorIds[0]`) when such a prompt is active, else `active`.

| Local Offset | Feature | Formula |
|---:|---|---|
| `0` | `sanity_norm` | `inv[p].sanity / 4.0` |
| `1` | `is_insane` | `1.0` if `inv[p].isInsane`, else `0.0` |
| `2` | `actions_rem_norm` | `actionsRemaining / 5.0` if `r == 0`, else `0.0` |
| `3` | `hand_len_norm` | `inv[p].hand.length / 8.0` |
| `4..7` | `clues_per_town[4]` | `count_clues(p, town) / 5.0` for `town = 0..3` |
| `8..19` | `relic_mask[12]` | `1.0` if `inv[p]` holds relic `rid`, else `0.0` |
| `20` | `is_current_actor` | `1.0` if `p == prompt_owner`, else `0.0` |
| `21` | `dist_own_best_gate` | `min(bfs(inv[p].loc, best_open_gate(p)), 8) / 8.0` (`0.0` if all sealed). `best_open_gate(p)` is the open Gate whose town has the highest Clue count in `inv[p].hand` (ties broken by shortest BFS distance from `inv[p].loc`). |

#### Block 2: Global Scalars (`[304:344]`, length `40`)

| Local Offset | Feature | Formula |
|---:|---|---|
| `0` | `gates_sealed_frac` | `gates_sealed / 4.0` |
| `1` | `old_ones_awakened_frac` | `revealed_old_ones / 7.0` |
| `2` | `cultist_supply_frac` | `cultistSupply / 26.0` |
| `3` | `shoggoth_supply_frac` | `shoggothSupply / 3.0` |
| `4` | `player_deck_rem_frac` | `playerDeck.length / 52.0` |
| `5` | `summon_rate_norm` | `currentSummoningRate / 3.0` |
| `6` | `dread_rising_drawn_frac` | `removedDreadRisingCount / 4.0` |
| `7` | `hot_wave_size_frac` | `len(waves[0]) / 24.0` (`0.0` if no hot wave) |
| `8` | `hot_wave_shoggoth_frac` | `icons(waves[0]) / len(waves[0])` (`0.0` if empty) |
| `9` | `next_summon_shoggoth_prob` | `tacticalCues.nextDraw.icons / nextDraw.size` |
| `10` | `dread_next_draw_prob` | `tacticalCues.dreadOutlook.nextDraw` in `[0, 1]` |
| `11` | `dread_safe_cards_norm` | `min(tacticalCues.dreadOutlook.safe, 16) / 16.0` |
| `12..15` | `player_discard_clues[4]` | `count_discard_clues(town) / 11.0` |
| `16..27` | `active_old_one_flags[12]` | `1.0` if Old One `oo` is revealed and NOT canceled |
| `28` | `skip_next_summoning` | `1.0` if `activeRelicEffects.skipNextSummoningStep` |
| `29` | `next_gate_seal_discount` | `float(activeRelicEffects.nextGateSealCostReduction)` |
| `30` | `strongbox_active` | `1.0` if `activeRelicEffects.strongboxImmunity !== null` |
| `31` | `relic_reserve_frac` | `relicReserve.length / 8.0` |
| `32` | `summon_deck_frac` | `summoningDeck.length / 24.0` |
| `33` | `turn_number_norm` | `min(turnNumber, 60) / 30.0` |
| `34` | `any_hot_wave_frac` | `sum(len(w) for w in waves) / 24.0` |
| `35` | `gates_to_win_frac` | `gates_to_win / 4.0` (`1.0` in standard 4-gate games) |
| `36..39` | `unseen_clues_per_town[4]` | `max(0, clues_per_town(diff) - in_hands[t] - in_discard[t]) / 11.0` |

## 4. Legal Action Tensors (`K` Legal Actions from `getLegalActions(state)`)

### 4.1 `action_cat`: `int32[K, 7]`

| Col | Field | Vocab | Pad | Meaning |
|---:|---|---:|---:|---|
| `0` | `action_type` | `28` | `27` | Index into `ACTION_TYPE_IDS` |
| `1` | `target_loc` | `25` | `24` | Destination/target location (`walk`, `take_bus`, `use_gate`, `defeat_*`, `seal_gate`, `silver_harbor_key`, `shoggoth_tie_break`, `insane_sanctuary`, etc.) |
| `2` | `target_town` | `5` | `4` | Town of Clue spent/traded/recovered/sealed/warded, or town of `target_loc` |
| `3` | `target_player_rel` | `5` | `4` | Active-first relative index of partner/target/actor player |
| `4` | `relic_id` | `13` | `12` | Relic played, traded, or discarded (`bowdoin_folio` for `resolve_folio_order`) |
| `5` | `old_one_id` | `13` | `12` | Old One targeted (`sigil_of_leng`) or prompting (`atlach_nacha`, `shudde_mell`, `tsathoggua`) |
| `6` | `secondary_loc` | `25` | `24` | Intermediate `via` (`walk`), origin `from` (`esotericist_*`, `shoggoth_tie_break`), or 2nd target (`beacon_lamp`) |

### 4.2 `action_dense`: `float32[K, 18]`

| Col | Feature | Formula / Semantics |
|---:|---|---|
| `0` | `action_cost_norm` | `action_cost / 3.0` |
| `1` | `is_sanity_risk` | `1.0` if action triggers a Sanity Die roll and Strongbox is inactive |
| `2` | `clues_spent_norm` | `clues_discarded_or_spent / 6.0` |
| `3` | `cultists_removed_norm` | `min(cultists_removed, 4) / 4.0` |
| `4` | `shoggoths_removed` | `1.0` if removes a Shoggoth (`defeat_shoggoth` or `beacon_lamp` shoggoth) |
| `5` | `is_gate_seal` | `1.0` for `seal_gate` |
| `6` | `reduces_hand_overflow` | `1.0` if action reduces hand size at/above hand limit or during `hand_limit_discard` |
| `7` | `target_loc_cultists` | `cultists[target_loc] / 3.0` (`0.0` if `target_loc == 24`) |
| `8` | `target_loc_shoggoths` | `shoggoths[target_loc] / 3.0` (`0.0` if `target_loc == 24`) |
| `9` | `dest_dist_open_gate` | `min(dist_to_open_gate(target_loc), 8) / 8.0` (`0.0` if `target_loc == 24`) |
| `10` | `moves_closer_best_gate` | `+1.0` closer, `-1.0` farther, `0.0` otherwise (relative to active player's `best_open_gate`) |
| `11` | `clue_conc_delta_norm` | `delta(sum_{open t} max_p clues[p, t]) / 5.0` |
| `12` | `is_free_action` | `1.0` if `action_cost == 0` during Actions phase (excluding `end_actions`) |
| `13` | `is_noop_or_pass` | `1.0` for `end_actions`, Relic `noop` modes, `atlach_nacha` `place_cultist` |
| `14` | `sanity_delta_norm` | Deterministic team Sanity delta `/ 4.0` (`+` cure/heal, `-` Atlach-Nacha/Shudde M'ell) |
| `15` | `causes_insanity` | `1.0` if deterministic insanity or Sanity roll risk when `sanity == 1` |
| `16` | `prompt_aux_1` | Action-specific cue: `folio` top-2 Dread count `/ 2`; `tie_break` dest occupant fraction; `shudde_mell` max single loss `/ 4`; `tsathoggua` relics discarded `/ 4`; `play_relic` non-active actor flag; `esotericist` moves from 3-cultist flashpoint or moves Shoggoth away from open Gate |
| `17` | `prompt_aux_2` | Action-specific cue: `folio` top-2 open-gate Clue/Relic count `/ 2`; `shudde_mell` healthy-player loss fraction; `tsathoggua` sealed-town discard fraction; `play_relic` `submode / 2.0`; `esotericist` dest cultists `/ 3` or Shoggoth distance delta `/ 2` |
