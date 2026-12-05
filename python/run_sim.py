"""Matchup matrix runner for the Rust sim_core engine.

Reusable (non-ad-hoc) replacement for the per-run scripts. Runs a full
round-robin for a preset under a chosen agent, printing a per-cell win-rate
matrix (so individual matchups are easy to read) plus per-deck averages and the
meta spread. Supports per-version faithful rules + card overrides.

Agents are chosen by name (or by their current integer code); the table lives
in Rust (`Agent` in src/lib.rs) and is read through `sim_core.agent_codes()`.
Run with --help to list them.

Usage:
    python3 python/run_sim.py --version edge --agent Linear -n 1000
    python3 python/run_sim.py --version v1  --agent FastFlatMC-lin -n 200   # strong referee on v1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import sim_core
from sim_presets import CURRENT_VERSION, get_preset, list_presets, overrides_for

AGENT_CODES = sim_core.agent_codes()  # name -> code, defined by `Agent` in src/lib.rs
AGENT_NAMES = {code: name for name, code in AGENT_CODES.items()}


def agent_code(arg):
    """Parse an agent given by name (case-insensitive) or integer code."""
    by_name = {name.lower(): code for name, code in AGENT_CODES.items()}
    if arg.lower() in by_name:
        return by_name[arg.lower()]
    if arg.isdigit() and int(arg) in AGENT_NAMES:
        return int(arg)
    raise argparse.ArgumentTypeError(f"unknown agent {arg!r}; choose from: {', '.join(AGENT_CODES)}")


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def run_matrix(version, agent, n, faithful=True, *, all_archetypes=False, decklists=None):
    p = get_preset(version)
    names = list(p.decks) if all_archetypes else p.names
    decks = p.decks
    if decklists is not None:
        decks = {}
        for name in names:
            cards = decklists[name]
            spec = p.decks[name]
            if (sum(cards.values()) != 40 or any(not 1 <= copies <= 3 for copies in cards.values())
                    or any(card not in p.cards or p.cards[card].is_token
                           or p.cards[card].faction not in (spec['color'], 'Neutral') for card in cards)):
                raise ValueError(f"Invalid optimized list for {name} in {version}")
            decks[name] = {**spec, "cards": cards}
    flags = p.rule_flags if faithful else None
    ov = overrides_for(version) if faithful else None
    seeds = list(range(n))
    wins = {}  # (row, col) -> row win count
    for i, nA in enumerate(names):
        for j, nB in enumerate(names):
            if i >= j:
                continue
            dA, dB = decks[nA], decks[nB]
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
    ap.add_argument("--version", default=CURRENT_VERSION, choices=list_presets())
    ap.add_argument("--agent", type=agent_code, default=AGENT_CODES["Linear"],
                    help="agent name or code: " + ", ".join(f"{v} ({k})" for k, v in AGENT_NAMES.items()))
    ap.add_argument("-n", "--games", type=int, default=1000, help="games per pairing")
    ap.add_argument("--all-archetypes", action="store_true", help="include all lists, even if the preset's default field was smaller")
    ap.add_argument("--optimized-from", type=Path, help="use the frozen optimized lists from a co-optimizer JSON report")
    ap.add_argument("--unfaithful", action="store_true",
                    help="use the canonical Rust rules/cards instead of the preset's own")
    args = ap.parse_args()
    if args.games < 2 or args.games % 2:
        ap.error("--games must be a positive even number for balanced seats")

    t = time.time()
    try:
        decklists = json.loads(args.optimized_from.read_text())["optimized"] if args.optimized_from else None
        names, wins, n = run_matrix(args.version, args.agent, args.games, faithful=not args.unfaithful,
                                    all_archetypes=args.all_archetypes, decklists=decklists)
    except (OSError, ValueError, KeyError) as e:
        ap.error(str(e))
    dt = time.time() - t

    print(f"\n{args.version} | agent={AGENT_NAMES[args.agent]} | {n} games/pairing | "
          f"{'optimized lists' if decklists is not None else 'shipped lists'} | "
          f"{'preset cards/rules' if not args.unfaithful else 'canonical Rust cards/rules'} | {dt:.1f}s\n")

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
