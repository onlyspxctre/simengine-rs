# v12 Linear self-play

v12 follows `../card_game.tex`: Mana Shield makes two 0/2 tokens, Repress costs 1 blue + 1 gray, Meteor Shower costs 8 blue and still deals 5, and Null Golem is a 2/2 with Spellguard. Mana Slice, deck contents, rule flags, and the trained Rust Linear weights did not change. The v12 preset's default field has all five archetypes; the archived v11 default still lists four.

## Rust results

Both comparisons include all five archetypes with 10,000 games per pairing, half in each seat. v11 and v12 use the same ordered decks and seed-to-seat assignments within each field. The optimized field is the frozen selection from `results/coopt-v11-60s.json`, **not** a new v12 optimization.

| Deck | Shipped v11 → v12 | Frozen optimized v11 → v12 |
|---|---:|---:|
| Midrange Ankhena | 51.91% → 57.61% | 53.97% → 57.68% |
| Enrage Legion | 48.33% → 57.31% | 36.71% → 43.61% |
| Control Ankhena | 41.02% → 45.62% | 46.85% → 50.59% |
| Control Arcadia | 60.77% → 32.25% | 71.15% → 49.77% |
| Aggro Legion | 47.97% → 57.21% | 41.32% → 48.34% |

With the neutral-heavy optimized list, v12 Arcadia went 52.87% vs Midrange Ankhena, 47.60% vs Enrage, 54.47% vs Control Ankhena, and 44.14% vs Aggro. With its shipped list it fell to 16.99% and 17.97% against the Legion builds. The result is much more balanced in the frozen optimized field (34.4 → 14.1 point spread); the shipped field is not comparably balanced.

Restoring one v11 card at a time (other three changes still active) in the optimized v12 field gave these Arcadia means:

| v11 value restored | Arcadia mean | Change from v12 |
|---|---:|---:|
| Null Golem 3/3 | 63.97% | +14.20 pp |
| Meteor Shower 7 blue | 53.66% | +3.89 pp |
| Mana Shield tokens 0/3 | 52.69% | +2.92 pp |
| Repress 1 blue | 51.18% | +1.41 pp |

These are matched games with live legal decks, not card knockouts; effects are not assumed to be additive. In this setup, Null Golem's stat change is the largest lever.

## Python cross-check

Native Python Linear on the frozen optimized field (600 games per pairing, both versions on the same seeds) puts Arcadia at 50.42% in v11 and 37.12% in v12. v12 Arcadia is at 15.67% into each Legion list and 74.67% into Control Ankhena. The engines agree on the direction of the changes, but not on where the optimized list lands. Python is still a different policy/rules model, not a parity oracle.

The [raw report](results/v12-linear.json) contains all matrices and single-card restorations. The archived v1–v11 preset data exactly matches the pre-v12 snapshot. The rebuilt Rust extension reproduced all 20 published v11 Rust Linear win counts (shipped and optimized fields) on the original terminal-guard seed schedule. Rust and Python canonical registries agree on all 67 static card definitions.

## Reproduce

After rebuilding from the Rust repo (`maturin develop --release --locked`):

```sh
for version in v11 v12; do
  .venv/bin/python python/run_sim.py --version "$version" --agent 1 --all-archetypes -n 10000
  .venv/bin/python python/run_sim.py --version "$version" --agent 1 --all-archetypes -n 10000 \
    --optimized-from results/coopt-v11-60s.json
done
```
