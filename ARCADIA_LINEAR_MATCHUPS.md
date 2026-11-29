# Control Arcadia: v11 Linear replay audit

**Scope:** Rust `ac216e8` (after the rule-test fixes), presets from Python `571e520`, and the checked-in Rust Linear weights on both sides. This audit measures the current simulator, not the balance of the tabletop rules.

## What the live games show

| Opponent | Arcadia wins / 10,000 | Median winning turn (counting both players) | Most common finishing damage, as % of Arcadia wins |
|---|---:|---:|---|
| Midrange Ankhena | 9,695 (96.95%) | 19 | Omega Defender 30.6%, Alpha Defender 26.3%, Null Golem 17.1%, Meteor Shower 10.1% |
| Enrage Legion | 8,369 (83.69%) | 18 | Alpha Defender 26.0%, Null Golem 21.1%, Meteor Shower 20.1%, Omega Defender 15.8% |
| Aggro Legion | 8,394 (83.94%) | 18 | Alpha Defender 28.0%, Null Golem 20.9%, Meteor Shower 19.9%, Omega Defender 15.5% |

- **Midrange Ankhena:** Arcadia opens with Mana Shield and Clairvoyant Mage (median first play on turns 1 and 2 of its own, conditional on playing them). Ancient Prophecy removed Sentinel of Ritual 4,215 times in the first four rounds. Meteor Shower cleared Fruit of Eternality and other small blockers, then big bodies closed. Of the 2,968 Omega finishes, **2,110 were retaliation against an attacking Sand Spear hero** (21.8% of Arcadia wins). Midrange's wins usually came from Slumbering Dragon (200 of 305). Midrange cast neither The Godrays nor Shifting Entropy in this sample. These Nodes don't improve the one-step score; adding a bonus for The Godrays alone did not help Ankhena (Arcadia 97.31%), nor did offering the missing Time Passage hero target materially change this matchup (96.84%).
- **Enrage Legion:** Mana Shield tokens repeatedly block Cavalier, Defect, and Vanguard. Mana Slice most often kills Cavalier or Legionnaire; Ancient Prophecy handles Legionnaire and other larger bodies. Null Golem pressures while immune to targeted Flame Spear and Decapitate. Alpha, Null, and Meteor do most of the finishing. Flame Spear alone accounts for 24.2% of Legion's wins, ahead of Kingslayer at 15.1%.
- **Aggro Legion:** The same plan works. Mana Shield tokens made 14,362 blocks in 10,000 games, including 1,537 against Greedy Goblin (Enrage: 1,034). Mana Slice removed Goblin 2,015 times (Enrage: 1,415). Kingslayer accounted for 14.6% of Aggro's wins, behind Flame Spear at 24.5%.

### Example replays

Turn numbers in these examples count each player's turn separately. These are examples, not the basis for the aggregate rates.

- **Midrange, seed 4084, Arcadia second:** On turn 19 Ankhena's Dragon takes Arcadia to 8 vitality. Ankhena equips Sand Spear and chooses a solo attack into Omega at 4 vitality, dying to retaliation. With immediately losing moves rejected by Linear, Ankhena instead attacks a Mana Shield token and its Dragon finishes the game on turn 21. This particular game flips, but the overall rate only moves from 96.95% to 96.63%: the veto eliminated the retaliation finishes in the 10,000-game Ankhena sample, and Arcadia almost always found another way to win.
- **Enrage, seed 0, Arcadia second:** Mana Shield on turn 2, Mage on 4, Null on 6 and 8. Alpha on 12, Meteor on 14, and Omega on 16. The second Meteor is lethal on turn 18, with Arcadia at 4 vitality.
- **Aggro, seed 0, Arcadia first:** Mana Shield on turn 1. Null on 5; Prophecy and Slice target Legionnaire and Greedy Goblin on 7. Alpha enters in the main phase on turn 11. Arcadia casts Meteor and Alpha deals lethal on turn 13.

## Paired interventions

These are **percentage-point changes in Arcadia's win rate** on identical seeds and seats. A card knockout leaves the copies in place but removes their play actions. It preserves the original deck and opening shuffle; it also creates dead draws, so this is not a deck-substitution estimate or directly comparable to the earlier neutral-replacement audit. Effects are not additive. The Spellguard and token-stat probes leave the cards playable.

| Knockout / change | Midrange | Enrage | Aggro |
|---|---:|---:|---:|
| Scholar of Arcadia | −0.87 | −2.17 | −2.64 |
| Beta Defender | −0.96 | −5.14 | −5.28 |
| Clairvoyant Mage | −4.42 | −10.91 | −11.17 |
| **Null Golem** | **−2.67** | **−20.83** | **−20.46** |
| Null Golem without Spellguard | −0.43 | −7.51 | −7.75 |
| **Alpha Defender** | **−6.14** | **−21.55** | **−20.32** |
| Omega Defender | −1.49 | −5.71 | −5.66 |
| **Mana Shield** | **−3.37** | **−14.19** | **−14.58** |
| Mana Shield with 0/2 tokens instead of 0/3 | −0.05 | −2.47 | −2.48 |
| **Mana Slice** | **−1.19** | **−12.67** | **−12.60** |
| Repress | −2.88 | −8.25 | −7.03 |
| Retrospection | 0.00 | −0.03 | +0.01 |
| Ancient Prophecy | −4.08 | −6.41 | −5.44 |
| Flash of Knowledge | −2.17 | −2.94 | −3.06 |
| Lightning | +0.21 | +0.10 | +0.11 |
| Banish | −1.90 | −2.55 | −1.99 |
| **Meteor Shower** | **−9.26** | **−12.16** | **−12.52** |
| Null Golem + Mana Shield + Mana Slice | −17.96 | −53.85 | −54.41 |
| Meteor Shower + Alpha Defender + Omega Defender | −95.22 | −70.12 | −69.85 |

Against Legion, both the early defensive cards and the late closers matter. Against Ankhena, Meteor and the large Defenders are harder to replace: a knockout of the three leaves Arcadia at 1.73%, with the caveat that it creates nine dead draws. Omega's high share of finishing blows and modest single-card knockout are not contradictory: with Omega gone, Alpha, Null, and Meteor can still finish many of the same games.

## Rules and agent gaps that the traces exposed

1. **Alpha Defender is a main-phase 8/8 with no additional cost in Rust.** The TeX and Python require an attack-step play and exile of another friendly card. The stock Linear agent lacks the combat-response play needed to use a correctly timed Alpha; suppressing the illegal main-phase action is therefore a knockout, not a full parity fix. A separate scratch variant charged the exile while preserving the current timing (used a shield token first, then a small patron or cheap hand card).
2. **Repress doesn't exile a second hand card in Rust.** Its hook draws two and says the cost was handled at cast, but the cast path omits it. The scratch variant disallows it with no other hand card and exiles the cheapest other card at cast.
3. **Linear doesn't treat terminal loss as worse than every nonterminal state.** It can prefer a losing attack if the same action improves its board evaluation. Rejecting immediate self-lethal in the lookahead fixes the Sand Spear symptom but changes the aggregate win rate by less than 0.4 points in each matchup.

| Scratch rule/agent variant | Midrange | Enrage | Aggro |
|---|---:|---:|---:|
| Baseline | 96.95% | 83.69% | 83.94% |
| Charge Alpha's exile cost only (still main-phase) | 96.46% | 81.63% | 82.03% |
| Charge Repress's exile cost | 94.94% | 77.01% | 77.91% |
| Charge both exile costs (Alpha still main-phase) | 93.91% | 74.76% | 75.73% |
| Disable Alpha's main-phase play + charge Repress's exile | 83.06% | 51.38% | 53.76% |
| Reject immediate self-lethal, otherwise stock | 96.63% | 83.49% | 83.66% |

Restoring the extra casting costs is already material against Legion. The timing knockout shows how sensitive the results are to proactive Alpha, but doesn't tell us what the rate will be with legal attack-step Alpha and properly modeled responses on both sides. I would address those rule paths before treating the ladder as a deck-balance result.

## Method and reproduction

The stock baseline is reproducible with `python python/run_sim.py --version v11 --agent 1 -n 10000` from this directory after rebuilding the release extension. In preset matchup order, seeds `0..4999` have the earlier-listed deck going first, and `5000..9999` swap the seats. The scratch Rust build recorded actual chosen plays, board removals, blocks, hero damage, and finishes without collecting any events from the Linear agent's speculative state clones. Its winner sequence matched the stock build game-for-game across all 30,000 games. Each intervention used the same seeds and seats. I also repeated the self-lethal veto on a disjoint 10,000-seed block per matchup and saw the same small effect. The original 10 Rust rule tests passed on the audited build. The scratch interventions above were not changes to that baseline.

## After the production rule fix

The Rust engine now charges the exile cost at cast time for both cards, in both the main and response paths. Alpha is no longer a main-phase action. The attack-step window lets the defending agent resolve Alpha before assigning blocks; the production agents share a simple defensive selection policy. The Linear weights are unchanged. This fixes the two audited cards, not general combat-response parity with Python.

Arcadia win rates, native default policies in each engine:

| Opponent | Rust Linear before | Rust Linear after | Rust Heuristic after | Python Linear rerun |
|---|---:|---:|---:|---:|
| Midrange Ankhena | 96.95% | 84.18% | 50.35% | 50.0% |
| Enrage Legion | 83.69% | 52.99% | 31.55% | 29.5% |
| Aggro Legion | 83.94% | 55.05% | 31.27% | 38.0% |
| Mean | 88.19% | 64.07% | 37.72% | 39.2% |

The Rust columns use 10,000 games/pair on the same seat-balanced seeds described above. The Python rerun used 600 games/pair (300 per seat, seeds 0–599) on `571e520`, native Python Linear on both sides, v11 card/rule data, and a 70-turn cap. The PRNGs and Linear implementations differ, so the Python column is a reference, not a paired control. In the fixed Rust engine, against **the same Linear Ankhena pilot**, swapping just Arcadia from Heuristic to Linear increased Arcadia from **42.38% to 84.18%**. That residual is clearly policy-sensitive; it does not rule out more shared rules or combat-response differences.

Verification: `cargo test --locked --release --lib` passed 17 tests (7 new); `maturin develop --release --locked` rebuilt the Python extension; `python python/parity_cards.py` matched all 67 static card records. Run `python python/run_sim.py --version v11 --agent 1 -n 10000` (or `--agent 0` for Heuristic) in the rebuilt virtualenv. Mixed-pilot runs use `sim_core.play_batch` with the two agent IDs set independently.
