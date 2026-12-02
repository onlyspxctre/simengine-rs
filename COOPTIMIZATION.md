# Deck co-optimization

Run from the Rust simulator repo with the release extension installed (`maturin develop --release --locked` in the project virtualenv).

- **`edge`** is the default. Its deckbuilding pool is the printed cards in `../card_game.tex` that the Rust registry implements. It uses the current Rust card definitions and the shipped decklists and rule flags from the adjacent `card-game-simengine` Python repo. The TeX lookup reads eligibility, not card stats or rule text.
- **`v1`–`v11`** still load from the adjacent Python repo. New numbered releases load from `preset_snapshots/`. Co-optimization uses the selected archived catalog rather than filtering it through today's TeX. The Rust registry still keeps retired cards for historical runs.

To save the current edge data as a new version:

```sh
.venv/bin/python python/sim_presets.py snapshot v12 --summary "Official v12"
```

This writes `preset_snapshots/v12.json` with full card records (including generated tokens), decklists, deck order, flags, and the source TeX hash. It does not overwrite an existing release. The runner discovers snapshots automatically; `v12` is not an alias for `edge`. A snapshot preserves data, not old engine code. Rust replays supported historical fields (mana costs, attack, vitality, durability, speed, and keywords) using overrides.

The [previous report](results/coopt-v12-current.json) was generated before the live preset was renamed to `edge`. To run the live optimization:

```sh
RAYON_NUM_THREADS=2 PYTHONHASHSEED=0 .venv/bin/python python/co_optimize.py \
  --version edge --seconds 0 --rounds 1 --holdout-games 600 \
  --output results/coopt-edge.json
```

The recorded run used Rust `b22444e`, Python preset data `571e520`, and printed rules `11e686f`. It completed one round with one accepted swap per deck. All five lists gained against the shipped field on both Rust judges.

To run with archived v11 cards on the current engine:

```sh
RAYON_NUM_THREADS=12 PYTHONHASHSEED=0 .venv/bin/python python/co_optimize.py \
  --version v11 --seconds 60 --holdout-games 4000 --python-games 600 \
  --output results/coopt-v11-60s.json
```

The timer covers search, not validation. A round enumerates legal single-card swaps (40 cards, at most three copies, faction or Neutral, no tokens, and only cards in the selected preset). It screens them with Rust Linear, then tests the 12 best with both Rust Linear and Heuristic against the shipped, current, and preceding field snapshots. Identical versions of each opposing archetype are counted only once. The best candidate gets a fresh confirmation block and needs a one-percentage-point mean gain with no more than a two-point drop under either pilot. Accepted changes take effect together; an incomplete round is discarded. Use `--seconds 0 --rounds N` with the same seed to reproduce a completed round count without depending on machine speed.

The JSON includes full starting and final deck lists, accepted swaps, and raw wins for three distinct comparisons on fresh seeds:

- **Shipped vs shipped:** the five-list baseline, including the reintroduced Control Ankhena.
- **New vs shipped:** only the row deck changes. This measures gains against the original field.
- **New field:** both sides use the optimized lists. The average across decks must still be 50%; a lower rate here can mean opponents adapted faster, not that the row deck got worse.

Add `--ffmclin-games` (or `--ffmclin-games 500`) for an optional Rust rollout holdout. This is a **total cap**, not a per-pair count, and does not affect the search. It runs only shipped vs shipped and optimized vs shipped, with FastFlatMC-lin on both seats. The two panels share matchup seeds and balance seats. With five archetypes the 500-game cap gives 16 games per pairing (480 total); the remainder is unused to keep pairings and seats even. A smaller cap is supported, e.g. `--ffmclin-games 240` gives eight games per pairing (240 total). Use `0` or omit the option to disable it. The JSON records the actual game count and elapsed time under `Rust FastFlatMC-lin`. Treat this small panel as a sanity check, not a precise win-rate estimate.

Python validation is optional (`--python-games 0` skips it). It uses Python's own Linear policy, not Rust Linear inside the Python engine. A gain on both makes a candidate more interesting for playtesting; it does not establish tabletop balance. This is a local search, not a guarantee of optimal lists, and it does not enforce archetype identity beyond faction and starting deck.

The [recorded run](results/coopt-v11-60s.json) used Rust `2e1d54e` and Python `571e520`. It completed four rounds with 20 accepted swaps. All five candidates improved against the shipped field on the three holdout panels. Against fellow optimized lists, Rust Linear favored Control Arcadia (78.0% average), while native Python Linear favored Aggro Legion (61.6%) and put Control Ankhena last (22.1%). On the recorded revisions, use `--seconds 0 --rounds 4` in place of `--seconds 60` to select the same round count.

To run the optimizer tests:

```sh
.venv/bin/python -m unittest discover -s python -p 'test_co_optimize.py'
```
