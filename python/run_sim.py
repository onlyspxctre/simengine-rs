"""Matchup matrix runner for the Rust sim_core engine.

Reusable (non-ad-hoc) replacement for the per-run scripts. Runs a full
round-robin for a preset under a chosen agent, printing a per-cell win-rate
matrix (so individual matchups are easy to read) plus per-deck averages and the
meta spread. Supports per-version faithful rules + card overrides.

Agents: 0 heuristic, 1 linear, 2 mcts, 3 flatmc, 4 fastflatmc, 5 fastflatmc-linear,
        6 wideflatmc.

Usage:
    python3 python/run_sim.py --version v11 --agent 1 -n 1000
    python3 python/run_sim.py --version v1  --agent 6 -n 200   # strong referee on v1
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "card-game-simengine")))

import sim_core  # noqa: E402
from presets import get_preset  # noqa: E402
from cards import CARDS as CANON  # noqa: E402

AGENT_NAMES = {0: "Heuristic", 1: "Linear", 2: "MCTS", 3: "FlatMC",
               4: "FastFlatMC", 5: "FastFlatMC-lin", 6: "WideFlatMC"}


def overrides_for(preset):
    """Per-card stat/keyword/speed overrides: diff preset.cards vs canonical registry."""
    p = get_preset(preset)
    ov = {}
    for name, cd in p.cards.items():
        base = CANON.get(name)
        if base is None:
            continue
        o = {}
        if cd.attack != base.attack:
            o["attack"] = cd.attack
        if cd.vitality != base.vitality:
            o["vitality"] = cd.vitality
        if cd.durability != base.durability:
            o["durability"] = cd.durability
        if cd.speed != base.speed:
            o["speed"] = cd.speed
        add = set(cd.keywords) - set(base.keywords)
        rem = set(base.keywords) - set(cd.keywords)
        if add:
            o["kw_add"] = list(add)
        if rem:
            o["kw_remove"] = list(rem)
        if o:
            ov[name] = o
    return ov


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def run_matrix(version, agent, n, faithful=True):
    p = get_preset(version)
    names = p.names
    flags = p.rule_flags if faithful else None
    ov = overrides_for(version) if faithful else None
    seeds = list(range(n))
    wins = {}  # (row, col) -> row win count
    for i, nA in enumerate(names):
        for j, nB in enumerate(names):
            if i >= j:
                continue
            dA, dB = p.decks[nA], p.decks[nB]
            half = n // 2
            r0 = sim_core.play_batch(dA["cards"], dA["color"], agent,
                                     dB["cards"], dB["color"], agent, seeds[:half], flags, ov)
            r1 = sim_core.play_batch(dB["cards"], dB["color"], agent,
                                     dA["cards"], dA["color"], agent, seeds[half:], flags, ov)
            a_wins = sum(1 for r in r0 if r == 0) + sum(1 for r in r1 if r == 1)
            wins[(nA, nB)] = a_wins
            wins[(nB, nA)] = n - a_wins
    return names, wins, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v11")
    ap.add_argument("--agent", type=int, default=1, choices=list(AGENT_NAMES))
    ap.add_argument("-n", "--games", type=int, default=1000, help="games per pairing")
    ap.add_argument("--unfaithful", action="store_true",
                    help="use v11 default rules/cards instead of the preset's own")
    args = ap.parse_args()

    t = time.time()
    names, wins, n = run_matrix(args.version, args.agent, args.games, faithful=not args.unfaithful)
    dt = time.time() - t

    print(f"\n{args.version} | agent={AGENT_NAMES[args.agent]} | {n} games/pairing | "
          f"{'faithful rules+cards' if not args.unfaithful else 'v11 default rules'} | {dt:.1f}s\n")

    # Per-cell matrix (row win% vs col).
    w = max(len(x) for x in names)
    hdr = " " * (w + 2) + "".join(f"{c[:10]:>11}" for c in names) + f"{'AVG':>9}"
    print(hdr)
    avg = {}
    for nA in names:
        cells, row = [], []
        for nB in names:
            if nA == nB:
                cells.append(f"{'--':>11}")
            else:
                wr = 100.0 * wins[(nA, nB)] / n
                row.append(wr)
                cells.append(f"{wr:>10.1f}%")
        avg[nA] = sum(row) / len(row)
        print(f"{nA:<{w+2}}" + "".join(cells) + f"{avg[nA]:>8.1f}%")

    spread = max(avg.values()) - min(avg.values())
    best, worst = max(avg, key=avg.get), min(avg, key=avg.get)
    print(f"\nspread {spread:.1f}pp | best {best} ({avg[best]:.1f}%) | worst {worst} ({avg[worst]:.1f}%)")

    # Flag lopsided individual cells (|wr-50| >= 15).
    flagged = []
    seen = set()
    for nA in names:
        for nB in names:
            if nA == nB or (nB, nA) in seen:
                continue
            seen.add((nA, nB))
            wr = 100.0 * wins[(nA, nB)] / n
            if abs(wr - 50) >= 15:
                _, lo, hi = wilson(wins[(nA, nB)], n)
                flagged.append(f"  {nA} vs {nB}: {wr:.1f}%  [{lo*100:.0f},{hi*100:.0f}]")
    if flagged:
        print("\nlopsided matchups (|WR-50| >= 15):")
        print("\n".join(flagged))


if __name__ == "__main__":
    main()
