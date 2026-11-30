# Deck co-optimization

Run from `card-game-simengine-rs` with the release extension installed (`maturin develop --release --locked` in the project virtualenv). The runner loads the adjacent Python repo's selected preset (`--version v11` or `--version v12`, default v12) and uses the active card list in `../card_game.tex` for swap eligibility. It includes **Control Ankhena** in both versions without modifying any shipped lists.

To run with archived v11 cards on the current engine:

```sh
RAYON_NUM_THREADS=12 PYTHONHASHSEED=0 .venv/bin/python python/co_optimize.py \
  --version v11 --seconds 60 --holdout-games 4000 --python-games 600 \
  --output results/coopt-v11-60s.json
```

The timer covers search, not validation. A round enumerates legal single-card swaps (40 cards, at most three copies, faction or Neutral, no tokens or vaulted cards). It screens them with Rust Linear, then tests the 12 best with both Rust Linear and Heuristic against the shipped, current, and preceding field snapshots. Identical versions of each opposing archetype are counted only once. The best candidate gets a fresh confirmation block and needs a one-percentage-point mean gain with no more than a two-point drop under either pilot. Accepted changes take effect together; an incomplete round is discarded. Use `--seconds 0 --rounds N` with the same seed to reproduce a completed round count without depending on machine speed.

The JSON includes full starting and final deck lists, accepted swaps, and raw wins for three distinct comparisons on fresh seeds:

- **Shipped vs shipped:** the five-list baseline, including the reintroduced Control Ankhena.
- **New vs shipped:** only the row deck changes. This measures gains against the original field.
- **New field:** both sides use the optimized lists. The average across decks must still be 50%; a lower rate here can mean opponents adapted faster, not that the row deck got worse.

Python validation is optional (`--python-games 0` skips it). It uses Python's own Linear policy, not Rust Linear inside the Python engine. A gain on both makes a candidate more interesting for playtesting; it does not establish tabletop balance. This is a local search, not a guarantee of optimal lists, and it does not enforce archetype identity beyond faction and starting deck.

The [recorded run](results/coopt-v11-60s.json) used Rust `2e1d54e` and Python `571e520`. It completed four rounds with 20 accepted swaps. All five candidates improved against the shipped field on the three holdout panels. Against fellow optimized lists, Rust Linear favored Control Arcadia (78.0% average), while native Python Linear favored Aggro Legion (61.6%) and put Control Ankhena last (22.1%). On the recorded revisions, use `--seconds 0 --rounds 4` in place of `--seconds 60` to select the same round count.

To run the optimizer tests:

```sh
.venv/bin/python -m unittest discover -s python -p 'test_co_optimize.py'
```
