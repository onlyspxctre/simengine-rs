# Terminal guard: paired v11 rerun

`7380dc4` (before) vs `33b555a` (after). Same post-conformance engine rules, decklists, seed-to-seat assignments and Linear weights. Each matrix is 4,000 games per pairing, evenly split by seat. See [`results/terminal-guard-v11.json`](results/terminal-guard-v11.json) for all eight before/after matrices (shipped and optimized decks, Linear and Heuristic).

The engine still allows a risky or self-lethal move. Stock agents now treat a win in their one-step model as better than any nonterminal position, and exclude modelled losses from main-phase scoring/search. Linear reuses its existing lookahead; Heuristic and the Monte Carlo agents vet candidates before ranking or rolling them out. This is not a guarantee against unseen responses: `NullPolicy` in the one-step model does not act like a live opposing policy.

| Arcadia vs optimized opponent (Linear) | Before | After |
|---|---:|---:|
| Midrange Ankhena | 74.9% | 67.7% |
| Enrage Legion | 75.7% | 74.3% |
| Control Ankhena | 72.6% | 68.3% |
| Aggro Legion | 74.4% | 72.8% |
| Mean | 74.37% | 70.75% |

Arcadia's mean in the optimized Heuristic field moved from 69.1% to 63.8%. In the shipped field, the means moved from 63.9% to 60.0% (Linear) and 51.4% to 46.6% (Heuristic). These are changes with **both** pilots guarded, not a one-sided ablation.

The new Linear traces matched the stock winners game-for-game. Omega Defender retaliation lethals against Sand Spear went from **886 to 0** vs Midrange Ankhena and **667 to 0** vs Control Ankhena, each in a 4,000-game block. Arcadia still won each pairing; removing those finishes did not make all of the games winnable for Ankhena.

Verification: `cargo test --locked --release --lib` passed 38 tests. All seven agent configurations reject the losing swing and a self-lethal Flurry and take a modeled win before scoring. A separate test verifies that Heuristic and Linear can still take a safe First Strike attack into a wounded Omega. Rebuilt the extension with `maturin develop --release --locked`.

To reproduce the optimized Linear matrix from the rebuilt extension:

```sh
PYTHONPATH=python RAYON_NUM_THREADS=8 .venv/bin/python - <<'PY'
import json
from functools import partial
from itertools import combinations
from co_optimize import HOLDOUT_BLOCK, Referee, get_preset, overrides_for, rust_batch

with open('results/coopt-v11-60s.json') as f:
    run = json.load(f)
field = run['optimized']
ref = Referee(field, partial(rust_batch, run['colors'], get_preset('v11').rule_flags,
                             overrides=overrides_for('v11'))
for a, b in combinations(field, 2):
    w = ref.wins(a, field[a], b, field[b], 1, 4000, run['seed'] + HOLDOUT_BLOCK)
    print(f'{a} vs {b}: {w / 4000:.2%}')
PY
```
