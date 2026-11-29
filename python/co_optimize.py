"""Co-optimize the five v11 lists with Rust batch games; leave presets untouched.

    python python/co_optimize.py --seconds 60 --python-games 400 --output results/coopt-v11.json

Search time excludes holdouts. A round's swaps are committed together, so no
list gets to optimize against a list updated earlier in that same round. For a
repeatable round count, use --seconds 0 --rounds N with the same --seed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations, count
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import sys
import time

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "card-game-simengine"))

from presets import get_preset  # noqa: E402
import sim_core  # noqa: E402

JUDGES = (1, 0)  # Linear first, Heuristic second
AGENT_NAMES = {1: "Linear", 0: "Heuristic"}
PRESET = "v11"  # Older presets have mana-cost differences Rust overrides do not carry yet.
DECK_SIZE = 40
MAX_COPIES = 3
BLOCK = 1_000_000_000  # disjoint search stages and holdout seed ranges
HOLDOUT_BLOCK = BLOCK * 1_000_000


def card_pools(preset, colors, rules_path):
    # Only uncommented printed cards are eligible. The v11 registry still holds
    # older cards (e.g. Chained Dragon and Galactic Collapse) for legacy presets.
    printed = set(re.findall(r"^[ \t]*\\item\s+\\textbf\{([^{}]+)\}", rules_path.read_text(), re.M))
    rust_names = {card["name"] for card in sim_core.dump_cards()}
    return {
        color: frozenset(
            name for name in (printed & rust_names & preset.cards.keys())
            if not preset.cards[name].is_token and preset.cards[name].faction in (color, "Neutral")
        ) for color in colors
    }


def check_deck(cards, pool):
    if sum(cards.values()) != DECK_SIZE or any(not 1 <= n <= MAX_COPIES for n in cards.values()):
        raise ValueError("Deck must have 40 cards, 1–3 copies of each entry")
    if illegal := cards.keys() - pool:
        raise ValueError(f"Deck has unavailable cards: {', '.join(sorted(illegal))}")


def swaps(cards, pool):
    for cut in sorted(cards):
        for add in sorted(pool):
            if cut == add or cards.get(add, 0) >= MAX_COPIES:
                continue
            trial = cards.copy()
            trial[cut] -= 1
            if not trial[cut]:
                del trial[cut]
            trial[add] = trial.get(add, 0) + 1
            # Rust expands a deck in insertion order before shuffling. Always
            # use the same sort convention, including for the shipped lists.
            yield cut, add, dict(sorted(trial.items()))


def opponents(rosters, exclude):
    """Group unique snapshots by archetype so each archetype has equal weight."""
    return {
        name: list({tuple(roster[name].items()): roster[name] for roster in rosters}.values())
        for name in rosters[0] if name != exclude
    }


class Referee:
    def __init__(self, names, count_seat0):
        self.index = {name: i for i, name in enumerate(names)}
        self.count_seat0 = count_seat0

    def wins(self, a, da, b, db, agent, n, base_seed, variant=0):
        i, j = self.index[a], self.index[b]
        if i > j:
            return n - self.wins(b, db, a, da, agent, n, base_seed, variant)
        # A pairing keeps the same seed-to-seat assignment even when a different
        # deck is under test. Variants and agents get separate subranges.
        lo = base_seed + (i * len(self.index) + j) * 10_000_000 + variant * 1_000_000 + agent * 100_000
        half = n // 2
        r0 = self.count_seat0(a, da, b, db, agent, range(lo, lo + half))
        r1 = self.count_seat0(b, db, a, da, agent, range(lo + half, lo + n))
        return r0 + half - r1


def rust_batch(colors, flags, a, da, b, db, agent, seeds):
    results = sim_core.play_batch(da, colors[a], agent, db, colors[b], agent, list(seeds), flags)
    return results.count(0)


def python_chunk(task):
    # Spawned workers only run for optional native-Python validation, not Rust.
    from engine import GameState
    from linear_agent import LinearAgent

    a, da, b, db, seeds = task
    p = get_preset(PRESET)
    colors = p.decks[a]["color"], p.decks[b]["color"]
    wins = 0
    for seed in seeds:
        game = GameState(a, da, colors[0], b, db, colors[1], random.Random(seed),
                         rule_flags=p.rule_flags, cards=p.cards)
        agents = [LinearAgent(a), LinearAgent(b)]
        game.agents_ref = agents
        wins += game.play_game(agents, max_turns=70) == 0
    return wins


def python_batch(ex, a, da, b, db, agent, seeds):
    assert agent == 1
    tasks = ((a, da, b, db, seeds[i:i+16]) for i in range(0, len(seeds), 16))
    return sum(ex.map(python_chunk, tasks))


def rates(judge, name, cards, field, agents, n, seed):
    return {
        agent: sum(
            sum(judge.wins(name, cards, opp, deck, agent, n, seed, i)
                for i, deck in enumerate(variants)) / (n * len(variants))
            for opp, variants in field.items()
        ) / len(field)
        for agent in agents
    }


def average(scores):
    return sum(scores.values()) / len(scores)


def search(judge, shipped, colors, pools, seconds, max_rounds, seed):
    current = shipped.copy()
    previous = shipped
    history = []
    start = time.monotonic()
    deadline = start + seconds if seconds else float("inf")

    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError

    for rnd in count(1):
        if max_rounds is not None and rnd > max_rounds:
            break
        snapshot = current.copy()
        updates = {}
        try:
            for name, baseline in snapshot.items():
                check_time()
                active = opponents([snapshot], name)
                archive = opponents([snapshot, shipped, previous], name)
                search_seed = seed + rnd * 3 * BLOCK
                screened = []
                for cut, add, deck in swaps(baseline, pools[colors[name]]):
                    check_time()
                    wr = average(rates(judge, name, deck, active, (1,), 48, search_seed))
                    screened.append((wr, cut, add, deck))
                if not screened:
                    continue
                screened.sort(key=lambda row: row[0], reverse=True)

                finalists = []
                for _, cut, add, deck in screened[:12]:
                    check_time()
                    wr = average(rates(judge, name, deck, archive, JUDGES, 192, search_seed + BLOCK))
                    finalists.append((wr, cut, add, deck))
                _, cut, add, deck = max(finalists, key=lambda row: row[0])

                # Only the top finalist sees this seed block. Require a useful
                # gain overall, without a large regression under either judge.
                check_time()
                base = rates(judge, name, baseline, archive, JUDGES, 768, search_seed + 2 * BLOCK)
                check_time()
                best = rates(judge, name, deck, archive, JUDGES, 768, search_seed + 2 * BLOCK)
                gains = {AGENT_NAMES[a]: 100 * (best[a] - base[a]) for a in JUDGES}
                if average(gains) >= 1.0 and min(gains.values()) >= -2.0:
                    updates[name] = (deck, {"cut": cut, "add": add, "gain_pp": gains})
        except TimeoutError:
            print(f"Time budget reached; discarded incomplete round {rnd}.", flush=True)
            break
        if not updates:
            print(f"Round {rnd}: no swap cleared confirmation.", flush=True)
            break
        previous = snapshot
        current.update({name: deck for name, (deck, _) in updates.items()})
        changes = {name: change for name, (_, change) in updates.items()}
        history.append({"round": rnd, "changes": changes})
        print(f"Round {rnd} ({time.monotonic() - start:.1f}s):", flush=True)
        for name, change in changes.items():
            gain = average(change['gain_pp'])
            print(f"  {name}: −{change['cut']} / +{change['add']} ({gain:+.1f}pp vs frozen field)", flush=True)
    return current, history, time.monotonic() - start


def holdouts(ref, shipped, optimized, agent, n, seed):
    def matrix(lhs, rhs, symmetric):
        out = {name: {} for name in lhs}
        pairs = combinations(lhs, 2) if symmetric else ((a, b) for a in lhs for b in rhs if a != b)
        for a, b in pairs:
            w = ref.wins(a, lhs[a], b, rhs[b], agent, n, seed)
            out[a][b] = w
            if symmetric:
                out[b][a] = n - w
        return out

    return {"games_per_pair": n,
            "shipped_vs_shipped": matrix(shipped, shipped, True),
            "optimized_vs_shipped": matrix(optimized, shipped, False),
            "optimized_vs_optimized": matrix(optimized, optimized, True)}


def show_holdouts(label, result):
    n = result["games_per_pair"]
    baseline, anchored, final = (result[key] for key in (
        "shipped_vs_shipped", "optimized_vs_shipped", "optimized_vs_optimized"))
    print(f"\n{label} holdout ({n:,} games per pairing)")
    print(f"  {'Deck':<19}  Shipped   New vs shipped     New field")
    for name, old in baseline.items():
        a, b, c = [100 * sum(row.values()) / (n * len(row)) for row in (old, anchored[name], final[name])]
        print(f"  {name:<19} {a:6.1f}% {b:10.1f}% ({b-a:+.1f}pp) {c:10.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60, help="search budget; 0 with --rounds disables the timer")
    ap.add_argument("--rounds", type=int, help="optional cap on search rounds")
    ap.add_argument("--seed", type=int, default=11_000_000)
    ap.add_argument("--holdout-games", type=int, default=4000, help="fresh games/pair per Rust judge")
    ap.add_argument("--python-games", type=int, default=0, help="optional fresh games/pair under native Python Linear")
    ap.add_argument("--output", type=Path, default=Path("coopt-v11.json"))
    args = ap.parse_args()
    if not 0 <= args.seconds < float('inf') or (args.rounds is not None and not 1 <= args.rounds <= 1000) or not (args.seconds or args.rounds):
        ap.error("use a positive time budget or a round cap (1–1000)")
    if not 0 <= args.seed < 2**32:
        ap.error("--seed must be a nonnegative 32-bit integer")
    for n in (args.holdout_games, args.python_games or 2):
        if not 2 <= n <= 99_998 or n % 2:
            ap.error("holdout game counts must be positive even numbers below 100,000 (or 0 to skip Python)")

    p = get_preset(PRESET)
    # v11's ordinary matrix excludes Control Ankhena, but v11 has its legal list.
    shipped = {name: dict(sorted(spec["cards"].items())) for name, spec in p.decks.items()}
    colors = {name: p.decks[name]["color"] for name in shipped}
    rules_path = WORKSPACE / "card_game.tex"
    pools = card_pools(p, set(colors.values()), rules_path)
    for name, cards in shipped.items():
        check_deck(cards, pools[colors[name]])
    judge = Referee(shipped, partial(rust_batch, colors, p.rule_flags))
    print(f"v11: {', '.join(shipped)} | {args.seconds:g}s search budget", flush=True)
    optimized, history, elapsed = search(judge, shipped, colors, pools, args.seconds, args.rounds, args.seed)
    print(f"Search finished in {elapsed:.1f}s, {len(history)} completed rounds with accepted swaps.", flush=True)
    for name, cards in optimized.items():
        check_deck(cards, pools[colors[name]])
    base_seed = args.seed + HOLDOUT_BLOCK
    scores = {}
    for agent in JUDGES:
        label = "Rust " + AGENT_NAMES[agent]
        scores[label] = holdouts(judge, shipped, optimized, agent, args.holdout_games, base_seed)
        show_holdouts(label, scores[label])
    report = {"preset": PRESET, "seed": args.seed, "search_seconds": round(elapsed, 3),
              "rounds": history, "colors": colors, "shipped": shipped,
              "optimized": optimized, "holdouts": scores}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved lists, accepted swaps, and Rust holdouts: {args.output}", flush=True)

    if args.python_games:
        print("\nValidating in the native Python engine...", flush=True)
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), mp_context=get_context("spawn")) as ex:
            py_ref = Referee(shipped, partial(python_batch, ex))
            label = "Python Linear"
            scores[label] = holdouts(py_ref, shipped, optimized, 1, args.python_games, base_seed + BLOCK)
            show_holdouts(label, scores[label])
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nAdded Python holdouts to {args.output}")


if __name__ == "__main__":
    main()
