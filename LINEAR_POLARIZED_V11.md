# Polarized v11 Rust Linear matchups, after the conformance pass

Production follow-up: the [terminal guard rerun](TERMINAL_GUARD_V11.md) measures the shipped agent fix. The traces and interventions below are from before that fix.

The engine is the post-conformance working tree based on `2e1d54e` (see [SPEC_COMPLIANCE.md](SPEC_COMPLIANCE.md)). Both sides play the optimized lists from [`results/coopt-v11-60s.json`](results/coopt-v11-60s.json) with unchanged Rust Linear weights. This audit is about the Rust model, not a tabletop balance verdict.

## What the traces show

I ranked all ten five-deck pairings and traced the top four (all Arcadia) plus the most lopsided non-Arcadia pairing. Each row has 4,000 games on the previous report's seat-balanced seed schedule. The ordered winner sequences matched the uninstrumented build exactly.

| Favored deck vs opponent | Win rate | What actually closes the game |
|---|---:|---|
| Arcadia vs Enrage Legion | 75.7% | Mana Shield tokens most often block Cavalier and Defect. Meteor Shower is the top finisher (720 of 3,027 wins); Null Golem is next (508). |
| Arcadia vs Midrange Ankhena | 74.9% | Meteor clears Fruit and other blockers; Ancient Prophecy removes Sentinel. Omega deals lethal retaliation to the Sand Spear hero in 886 games (29.6% of Arcadia wins). |
| Arcadia vs Aggro Legion | 74.4% | Same early defense as Enrage, with more Shield blocks against Greedy Goblin. Meteor and Null lead the finishes (739 and 544 of 2,975 wins). |
| Arcadia vs Control Ankhena | 72.6% | Shield tokens block Embalmed Corpse 4,302 times. Omega's retaliation accounts for 667 wins (23.0%). When Ankhena wins, Timeless Champion is its most frequent finisher (439 of 1,098 wins). |
| Midrange Ankhena vs Enrage Legion | 63.6% | Fruit absorbs early attacks; Sentinel and Time Passage matter on board. Timeless Champion (570 of 2,543 wins), Rockfaced Troll (347), and Timeline Remnant (328) often finish. |

When those cards are played, Arcadia's median first plays are Mana Shield in round 1, Clairvoyant Mage in round 2, Null Golem in round 3, Ogre in round 5, Troll in round 6, Meteor in round 7, and Omega in round 8. A round here is one turn per player. The sample traces record committed casts and damage, not speculative lookahead moves.

## Paired interventions

**A knockout is not a deck substitution.** The tested copies stay in the same deck slots but cannot be played, so a knockout creates dead draws. The real swapback rows instead use legal decklists. Card-level effects include the pilot choosing different moves and are not additive. All rates in this table are for Arcadia with only the listed change, against the unchanged optimized opponent.

| Intervention | vs Enrage | vs Midrange | vs Aggro | vs Control Ankhena |
|---|---:|---:|---:|---:|
| Baseline | 75.7% | 74.9% | 74.4% | 72.6% |
| Restore shipped Arcadia (undo all four swaps) | 48.3% | 51.1% | 45.8% | 54.6% |
| Restore two Lightning in place of two Trolls | 62.6% | 59.8% | 59.3% | 61.7% |
| Restore Beta + Retrospection in place of the two Ogres | 65.8% | 69.4% | 62.7% | 66.9% |
| No Meteor Shower casts | 50.5% | 33.4% | 44.0% | 41.6% |
| No Alpha Defender casts | 74.4% | 73.9% | 73.0% | 71.0% |

- **Legion:** Null Golem knockouts cost Arcadia 24–25 points, Mana Shield 18–19 points, and Mana Slice 15–16 points. Flurry was Legion's largest single-card knockout lever in both Arcadia pairings: taking it away increased Arcadia's rate by about 12 points. It is a useful opposing card, not evidence that Flurry should change.
- **Ankhena:** Disabling Midrange's Sand Spear or Sand Monster *helped Arcadia* (about 11 points each), despite all the retaliations. Against Control, disabling Eternal Slumber pushed Arcadia from 72.6% to 94.0%. Sand Monster interrupted 1,342 Meteors in the Midrange matchup and 1,227 in the Control matchup.
- **Non-Arcadia comparison:** Disabling Sentinel, Troll, or Time Passage moved Midrange from 63.6% to 40.8%, 45.9%, or 46.1% against Enrage. Taking away Enrage's Decapitate instead pushed Midrange to 78.7%.

## Follow-up on disjoint seeds

These are shifts in the favored deck's win rate on a second 4,000-game block per pairing. The altered card still has its normal cost and all unaffected abilities.

| Arcadia intervention | vs Enrage | vs Midrange | vs Aggro | vs Control Ankhena |
|---|---:|---:|---:|---:|
| Meteor loses its **patron** damage only | −26.0 pp | −43.2 pp | −27.7 pp | −37.0 pp |
| Meteor loses its **hero** damage only | −3.2 pp | −2.0 pp | −4.3 pp | −1.9 pp |
| Null Golem loses Spellguard only | −9.5 pp | −2.6 pp | −9.5 pp | −2.0 pp |
| Arcadia's Troll goes from 6/7 to 6/5 | −5.8 pp | −5.4 pp | −7.7 pp | −2.7 pp |
| Opponent prioritizes immediate wins and rejects immediate losses in its existing lookahead | −1.7 pp | −7.8 pp | −1.7 pp | −4.0 pp |

The terminal-score probe removed all 849 and 666 observed Omega retaliation finishes against Midrange and Control in that second block, respectively. Arcadia still won 66.3% and 69.2%. That's a measurable policy bug, but most retaliation finishes were not games Ankhena could otherwise save. The probe uses Linear's existing lookahead and does not give it knowledge of actual opposing responses.

With both pilots otherwise stock, **switching off Legion's optional attacker plays after blockers changed these pairings by at most 0.15 points** across the two seed blocks, despite roughly 275 combat Decapitates per Arcadia–Legion trace batch. Switching off Arcadia's optional defender plays changed its rates by only 1.0–1.6 points in the primary block, about the same as the Alpha knockout. These are separate policy switches, not removal of all stack responses or evidence that the timing rules do not matter.

**Takeaway:** The additional Ogres and Trolls explain a large part of the optimized Rust advantage, but the strongest card effect was Meteor clearing the opposing board, not its face damage. The early package is especially important into Legion. Ankhena's terminal scoring is the next clear agent fix indicated by these traces; the after-blocker tactic did not explain the Legion gap.

## Artifacts

[`results/linear-polarized-v11.json`](results/linear-polarized-v11.json) contains ordered baseline win hashes, trace counts, sample win/loss event streams and seed numbers for each pairing, 202 primary interventions, and 30 follow-up interventions with paired win/loss flips. The temporary probe and rerun scripts are under `/tmp/card-linear-trace.6VdBkS/` for this session. No engine, policy, rule, weight, or deck changes from the probes were applied to the checkout. Timing here was about 5 seconds to trace 20,000 games, and about 39 seconds for 808,000 primary ablation games spread over five concurrent jobs.
