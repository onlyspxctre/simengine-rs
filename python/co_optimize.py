"""Co-optimize an edge or archived preset with Rust batch games.

    python python/co_optimize.py --version edge --seconds 60 --python-games 400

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
import time

import sim_core
from sim_presets import CURRENT_VERSION, get_preset, list_presets, overrides_for

AGENT_CODES = sim_core.agent_codes()  # name -> code, defined by `Agent` in src/lib.rs
AGENT_NAMES = {code: name for name, code in AGENT_CODES.items()}
HEURISTIC, LINEAR, FASTFLATMC_LIN = (AGENT_CODES[n] for n in ("Heuristic", "Linear", "FastFlatMC-lin"))
JUDGES = (LINEAR, HEURISTIC)  # Linear (80%) and Heuristic (20%)
JUDGE_WEIGHTS = {LINEAR: 0.8, HEURISTIC: 0.2, "Linear": 0.8, "Heuristic": 0.2}
# Per-agent seed sub-range. These are the agent codes from before the Agent
# renumbering; keep them so a given --seed reproduces earlier coopt runs.
SEED_SLOT = {HEURISTIC: 0, LINEAR: 1, FASTFLATMC_LIN: 4}
MAX_FAST_HOLDOUT_GAMES = 500
OUTLIER_PER_COPY_PP = 5.0
NEUTRAL_AVG_OUTLIER_PP = 2.5
DECK_SIZE = 40
MAX_COPIES = 3
BLOCK = 1_000_000_000  # disjoint search stages and holdout seed ranges
HOLDOUT_BLOCK = BLOCK * 1_000_000


def card_pools(preset, colors):
    # Edge has already been filtered by the printed rules. Archived presets
    # use their saved card catalog, never today's printed pool.
    rust_names = {card["name"] for card in sim_core.dump_cards()}
    return {
        color: frozenset(
            name for name, card in preset.cards.items()
            if name in rust_names and not card.is_token and card.faction in (color, "Neutral")
        ) for color in colors
    }


def check_deck(cards, pool):
    if sum(cards.values()) != DECK_SIZE or any(not 1 <= n <= MAX_COPIES for n in cards.values()):
        raise ValueError("Deck must have 40 cards, 1–3 copies of each entry")
    if illegal := cards.keys() - pool:
        raise ValueError(f"Deck has unavailable cards: {', '.join(sorted(illegal))}")


def shared_cards(a, b):
    return sum(min(a.get(k, 0), b.get(k, 0)) for k in a.keys() & b.keys())


def swaps(cards, pool, *, min_counts=None, siblings=()):
    for cut in sorted(cards):
        if min_counts and cards[cut] <= min_counts.get(cut, 0):
            continue
        for add in sorted(pool):
            if cut == add or cards.get(add, 0) >= MAX_COPIES:
                continue
            trial = cards.copy()
            trial[cut] -= 1
            if not trial[cut]:
                del trial[cut]
            trial[add] = trial.get(add, 0) + 1
            if siblings and any(shared_cards(trial, sib) > limit for sib, limit in siblings):
                continue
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
        lo = base_seed + (i * len(self.index) + j) * 10_000_000 + variant * 1_000_000 + SEED_SLOT[agent] * 100_000
        half = n // 2
        r0 = self.count_seat0(a, da, b, db, agent, range(lo, lo + half))
        r1 = self.count_seat0(b, db, a, da, agent, range(lo + half, lo + n))
        return r0 + half - r1


def rust_batch(colors, flags, a, da, b, db, agent, seeds, *, overrides):
    results = sim_core.play_batch(da, colors[a], agent, db, colors[b], agent, list(seeds), flags, overrides)
    return results.count(0)


def python_chunk(task):
    # Spawned workers only run for optional native-Python validation, not Rust.
    from engine import GameState
    from linear_agent import LinearAgent

    version, a, da, b, db, seeds = task
    p = get_preset(version)
    colors = p.decks[a]["color"], p.decks[b]["color"]
    wins = 0
    for seed in seeds:
        game = GameState(a, da, colors[0], b, db, colors[1], random.Random(seed),
                         rule_flags=p.rule_flags, cards=p.cards)
        agents = [LinearAgent(a), LinearAgent(b)]
        game.agents_ref = agents
        wins += game.play_game(agents, max_turns=70) == 0
    return wins


def python_batch(ex, version, a, da, b, db, agent, seeds):
    assert agent == 1
    tasks = ((version, a, da, b, db, seeds[i:i+16]) for i in range(0, len(seeds), 16))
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


def average(scores, weights=JUDGE_WEIGHTS):
    if len(scores) == 1:
        return next(iter(scores.values()))
    total_w = sum(weights[k] for k in scores)
    return sum(v * weights[k] for k, v in scores.items()) / total_w


def search(judge, shipped, colors, pools, seconds, max_rounds, seed, *, cores=None, max_overlap=30, search_ffmclin=0):
    current = shipped.copy()
    previous = shipped
    history = []
    start = time.monotonic()
    deadline = start + seconds if seconds else float("inf")
    initial_overlap = {
        (a, b): shared_cards(shipped[a], shipped[b])
        for a, b in combinations(shipped, 2) if colors[a] == colors[b]
    }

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
                siblings = []
                if max_overlap:
                    for other, other_deck in snapshot.items():
                        if other != name and colors[other] == colors[name]:
                            base_ov = initial_overlap.get((name, other), initial_overlap.get((other, name), 0))
                            siblings.append((other_deck, max(max_overlap, base_ov)))
                search_seed = seed + rnd * 3 * BLOCK
                screened = []
                min_counts = cores.get(name) if cores else None
                for cut, add, deck in swaps(baseline, pools[colors[name]], min_counts=min_counts, siblings=siblings):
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
                    if search_ffmclin:
                        check_time()
                        mc_base = rates(judge, name, baseline, archive, (FASTFLATMC_LIN,), search_ffmclin, search_seed + 2 * BLOCK)
                        check_time()
                        mc_best = rates(judge, name, deck, archive, (FASTFLATMC_LIN,), search_ffmclin, search_seed + 2 * BLOCK)
                        mc_gain = 100 * (mc_best[FASTFLATMC_LIN] - mc_base[FASTFLATMC_LIN])
                        gains[AGENT_NAMES[FASTFLATMC_LIN]] = mc_gain
                        if mc_gain < 0.0:
                            print(f"  [vetoed by FastFlatMC-lin] {name}: −{cut} / +{add} ({mc_gain:+.1f}pp)", flush=True)
                            continue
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
            gain = average({k: v for k, v in change['gain_pp'].items() if k in JUDGE_WEIGHTS})
            print(f"  {name}: −{change['cut']} / +{change['add']} ({gain:+.1f}pp vs frozen field)", flush=True)
    return current, history, time.monotonic() - start


def holdouts(ref, shipped, optimized, agent, n, seed, *, include_new_field=True):
    def matrix(lhs, rhs, symmetric):
        out = {name: {} for name in lhs}
        pairs = combinations(lhs, 2) if symmetric else ((a, b) for a in lhs for b in rhs if a != b)
        for a, b in pairs:
            w = ref.wins(a, lhs[a], b, rhs[b], agent, n, seed)
            out[a][b] = w
            if symmetric:
                out[b][a] = n - w
        return out

    result = {"games_per_pair": n,
              "shipped_vs_shipped": matrix(shipped, shipped, True),
              "optimized_vs_shipped": matrix(optimized, shipped, False)}
    if include_new_field:
        result["optimized_vs_optimized"] = matrix(optimized, optimized, True)
    return result


def fast_holdout_budget(deck_count, cap):
    if not 1 <= cap <= MAX_FAST_HOLDOUT_GAMES:
        raise ValueError(f"FastFlatMC-lin holdout cap must be at most {MAX_FAST_HOLDOUT_GAMES} games")
    if deck_count < 2:
        raise ValueError("FastFlatMC-lin holdout needs at least two archetypes")
    # Each unordered pair has one shared baseline and two one-sided upgrades.
    # Each of those cells needs an even number of games for balanced seats.
    cells = 3 * (deck_count * (deck_count - 1) // 2)
    per_cell = 2 * (cap // (2 * cells))
    if not per_cell:
        raise ValueError(f"FastFlatMC-lin holdout needs at least {2 * cells} games for this field")
    return per_cell, per_cell * cells


def fast_holdout(ref, shipped, optimized, cap, seed):
    n, total = fast_holdout_budget(len(shipped), cap)
    start = time.monotonic()
    result = holdouts(ref, shipped, optimized, FASTFLATMC_LIN, n, seed, include_new_field=False)
    return {**result, "game_cap": cap, "total_games": total,
            "seconds": round(time.monotonic() - start, 3)}


def show_holdouts(label, result):
    n = result["games_per_pair"]
    baseline = result["shipped_vs_shipped"]
    anchored = result["optimized_vs_shipped"]
    final = result.get("optimized_vs_optimized")
    size = f"{n:,} games per pairing"
    if "total_games" in result:
        size += f", {result['total_games']:,}/{result['game_cap']:,} games total, {result['seconds']:.1f}s"
    print(f"\n{label} holdout ({size})")
    print(f"  {'Deck':<19}  Shipped   New vs shipped" + ("     New field" if final is not None else ""))
    for name, old in baseline.items():
        a, b = [100 * sum(row.values()) / (n * len(row)) for row in (old, anchored[name])]
        end = f" {100 * sum(final[name].values()) / (n * len(final[name])):10.1f}%" if final is not None else ""
        print(f"  {name:<19} {a:6.1f}% {b:10.1f}% ({b-a:+.1f}pp){end}")


def swap_cards(cards, cuts, adds):
    trial = cards.copy()
    for cut in cuts:
        trial[cut] -= 1
        if trial[cut] == 0:
            del trial[cut]
    for add in adds:
        trial[add] = trial.get(add, 0) + 1
    return dict(sorted(trial.items()))


def _ablation_replacements(deck, shipped_deck, card, count):
    replacements = []
    for candidate in ("Greedy Goblin", "Chromatic Golem"):
        if candidate == card:
            continue
        room = MAX_COPIES - deck.get(candidate, 0)
        take = min(room, count - len(replacements))
        replacements.extend([candidate] * take)
    for cut_card in sorted(shipped_deck):
        if len(replacements) >= count:
            break
        if cut_card == card:
            continue
        room = min(MAX_COPIES - deck.get(cut_card, 0), max(0, shipped_deck[cut_card] - deck.get(cut_card, 0)))
        take = min(room, count - len(replacements))
        replacements.extend([cut_card] * take)
    for fallback in sorted(shipped_deck):
        if len(replacements) >= count:
            break
        if fallback == card:
            continue
        room = MAX_COPIES - deck.get(fallback, 0) - replacements.count(fallback)
        take = min(max(0, room), count - len(replacements))
        replacements.extend([fallback] * take)
    return replacements


def added_card_ablations(ref, shipped, optimized, agent, n, seed, *, only=None):
    rows = []
    for idx, (name, opt_deck) in enumerate(optimized.items()):
        ship_deck = shipped[name]
        for jdx, card in enumerate(sorted(opt_deck)):
            added = opt_deck[card] - ship_deck.get(card, 0)
            if added <= 0:
                continue
            if only is not None and (name, card) not in only:
                continue
            replacements = _ablation_replacements(opt_deck, ship_deck, card, added)
            if len(replacements) != added:
                continue
            without = swap_cards(opt_deck, [card] * added, replacements)
            wins = ref.wins(name, opt_deck, name, without, agent, n, seed + idx * 100 + jdx)
            edge_pp = 100 * (wins / n - 0.5)
            per_copy_pp = edge_pp / added
            rows.append({
                "deck": name,
                "card": card,
                "added_copies": added,
                "replaced_with": replacements,
                "edge_pp": round(edge_pp, 2),
                "per_copy_pp": round(per_copy_pp, 2),
                "outlier": per_copy_pp >= OUTLIER_PER_COPY_PP,
            })
    rows.sort(key=lambda r: r["per_copy_pp"], reverse=True)
    return rows


def all_card_ablations(ref, shipped, optimized, agent, n, seed, *, only=None):
    rows = []
    for idx, (name, opt_deck) in enumerate(optimized.items()):
        ship_deck = shipped[name]
        for jdx, card in enumerate(sorted(opt_deck)):
            if only is not None and (name, card) not in only:
                continue
            replacements = _ablation_replacements(opt_deck, ship_deck, card, 1)
            if len(replacements) != 1:
                continue
            without = swap_cards(opt_deck, [card], replacements)
            wins = ref.wins(name, opt_deck, name, without, agent, n, seed + idx * 100 + jdx)
            edge_pp = 100 * (wins / n - 0.5)
            rows.append({
                "deck": name,
                "card": card,
                "copies": opt_deck[card],
                "replaced_with": replacements,
                "edge_pp": round(edge_pp, 2),
                "per_copy_pp": round(edge_pp, 2),
                "outlier": edge_pp >= OUTLIER_PER_COPY_PP,
            })
    rows.sort(key=lambda r: r["edge_pp"], reverse=True)
    return rows


def _neutral_cut_slot(cards, neutral):
    for preferred in ("Greedy Goblin", "Chromatic Golem"):
        if preferred != neutral and cards.get(preferred, 0) >= 1:
            return preferred
    candidates = [c for c in sorted(cards) if c != neutral]
    return min(candidates, key=lambda c: (cards[c], c))


def neutral_insertion_sweep(ref, neutrals, optimized, agent, n, seed, *, only=None):
    rows = []
    targets = [c for c in sorted(neutrals) if only is None or c in only]
    for idx, neutral in enumerate(targets):
        deltas = {}
        for jdx, (name, cards) in enumerate(optimized.items()):
            if cards.get(neutral, 0) >= MAX_COPIES:
                continue
            cut = _neutral_cut_slot(cards, neutral)
            trial = swap_cards(cards, [cut], [neutral])
            wins = ref.wins(name, trial, name, cards, agent, n, seed + idx * 100 + jdx)
            deltas[name] = round(100 * (wins / n - 0.5), 2)
        if not deltas:
            continue
        avg_pp = sum(deltas.values()) / len(deltas)
        max_pp = max(deltas.values())
        pos = sum(1 for v in deltas.values() if v >= 1.5)
        rows.append({
            "card": neutral,
            "deltas_pp": deltas,
            "avg_delta_pp": round(avg_pp, 2),
            "max_delta_pp": round(max_pp, 2),
            "outlier": max_pp >= OUTLIER_PER_COPY_PP or (avg_pp >= NEUTRAL_AVG_OUTLIER_PP and pos >= 3),
        })
    rows.sort(key=lambda r: (r["max_delta_pp"], r["avg_delta_pp"]), reverse=True)
    return rows


def undertuned_summary(history, pools, colors, optimized):
    cut_decks = {}
    for rnd in history:
        for deck, change in rnd["changes"].items():
            cut_decks.setdefault(change["cut"], []).append(deck)
    most_cut = sorted(
        ({"card": card, "cuts": len(decks), "decks": sorted(set(decks))} for card, decks in cut_decks.items()),
        key=lambda r: (r["cuts"], len(r["decks"]), r["card"]),
        reverse=True,
    )
    used = {card for deck in optimized.values() for card, n in deck.items() if n > 0}
    all_pool = sorted({card for pool in pools.values() for card in pool})
    unused = [card for card in all_pool if card not in used]
    overlaps = [
        {"decks": [a, b], "shared": shared_cards(optimized[a], optimized[b])}
        for a, b in combinations(optimized, 2) if colors[a] == colors[b]
    ]
    return {"most_cut": most_cut, "unused_in_pool": unused, "same_faction_overlap": overlaps}


def show_undertuned_summary(summary):
    print("\nUndertuned / unused card summary (0 extra games)")
    if summary["most_cut"]:
        cuts = ", ".join(f"{r['card']} ({r['cuts']}x across {len(r['decks'])}d)" for r in summary["most_cut"])
        print(f"  Most cut: {cuts}")
    if summary["unused_in_pool"]:
        print(f"  0 copies in optimized: {', '.join(summary['unused_in_pool'])}")
    if summary.get("same_faction_overlap"):
        ov = ", ".join(f"{r['decks'][0]} / {r['decks'][1]}: {r['shared']}/{DECK_SIZE}" for r in summary["same_faction_overlap"])
        print(f"  Same-faction overlap: {ov}")


def show_card_audit(label, audit):
    print(f"\n{label} card audit ({audit['games_per_check']:,} games/check)")
    if audit.get("added_card_ablations"):
        print("  Added-card ablations (optimized vs replaced with baseline):")
        for row in audit["added_card_ablations"]:
            tag = " [OUTLIER]" if row["outlier"] else ""
            repl = ", ".join(row["replaced_with"])
            print(f"    {row['deck']:<18} +{row['added_copies']}x {row['card']:<22} "
                  f"vs [{repl}]: {row['edge_pp']:+5.1f}pp ({row['per_copy_pp']:+5.1f}pp/copy){tag}")
    if audit.get("all_card_ablations"):
        print("  Full-deck 1-copy leave-one-out ablations (top 15 + all outliers):")
        shown = 0
        for row in audit["all_card_ablations"]:
            if shown >= 15 and not row["outlier"]:
                continue
            tag = " [OUTLIER]" if row["outlier"] else ""
            repl = ", ".join(row["replaced_with"])
            print(f"    {row['deck']:<18} {row['copies']}x {row['card']:<24} "
                  f"vs [{repl}]: {row['edge_pp']:+5.1f}pp{tag}")
            shown += 1
    if audit["neutral_insertion_sweep"]:
        print("  Cross-archetype Neutral insertion (+1 copy mirror delta):")
        for row in audit["neutral_insertion_sweep"]:
            tag = " [OUTLIER]" if row["outlier"] else ""
            detail = ", ".join(f"{''.join(w[:3] for w in d.split())}:{v:+.1f}" for d, v in row["deltas_pp"].items())
            print(f"    {row['card']:<22} avg {row['avg_delta_pp']:+5.1f}pp | max {row['max_delta_pp']:+5.1f}pp | {detail}{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=list_presets(), default=CURRENT_VERSION)
    ap.add_argument("--seconds", type=float, default=60, help="search budget; 0 with --rounds disables the timer")
    ap.add_argument("--rounds", type=int, help="optional cap on search rounds")
    ap.add_argument("--seed", type=int, default=11_000_000)
    ap.add_argument("--holdout-games", type=int, default=4000, help="fresh games/pair per Rust judge")
    ap.add_argument("--python-games", type=int, default=0, help="optional fresh games/pair under native Python Linear")
    ap.add_argument("--ffmclin-games", type=int, nargs="?", const=MAX_FAST_HOLDOUT_GAMES, default=0,
                    metavar="CAP", help="optional FastFlatMC-lin holdout cap across all games (default cap: 500 when enabled)")
    ap.add_argument("--audit-games", type=int, default=1000,
                    help="games per check for added-card ablation & Neutral sweep under Linear (0 to skip)")
    ap.add_argument("--audit-all-cards", action="store_true",
                    help="audit 1 copy of every card in each optimized deck instead of only newly added cards")
    ap.add_argument("--audit-ffmclin", type=int, default=0,
                    help="optional FastFlatMC-lin games per check on flagged card-audit outliers")
    ap.add_argument("--search-ffmclin", type=int, default=0,
                    help="optional FastFlatMC-lin games per pairing as a confirmation veto gate (>= 0.0pp) on each round's finalist")
    ap.add_argument("--max-overlap", type=int, default=30,
                    help="max shared cards between same-faction decks during search (0 to disable)")
    ap.add_argument("--cores", type=Path,
                    help="optional JSON file mapping deck names to minimum protected card counts")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    output = args.output or Path(f"coopt-{args.version}.json")
    if not 0 <= args.seconds < float('inf') or (args.rounds is not None and not 1 <= args.rounds <= 1000) or not (args.seconds or args.rounds):
        ap.error("use a positive time budget or a round cap (1–1000)")
    if not 0 <= args.seed < 2**32:
        ap.error("--seed must be a nonnegative 32-bit integer")
    for n in (args.holdout_games, args.python_games or 2, args.audit_games or 2, args.audit_ffmclin or 2, args.search_ffmclin or 2):
        if not 2 <= n <= 99_998 or n % 2:
            ap.error("game counts must be positive even numbers below 100,000 (or 0 to skip optional checks)")

    p = get_preset(args.version)
    # Keep all five lists even when the archived four-deck v11 matrix omitted one.
    shipped = {name: dict(sorted(spec["cards"].items())) for name, spec in p.decks.items()}
    colors = {name: p.decks[name]["color"] for name in shipped}
    if args.ffmclin_games:
        try:
            fast_holdout_budget(len(shipped), args.ffmclin_games)
        except ValueError as e:
            ap.error(str(e))
    pools = card_pools(p, set(colors.values()))
    for name, cards in shipped.items():
        check_deck(cards, pools[colors[name]])
    judge = Referee(shipped, partial(rust_batch, colors, p.rule_flags, overrides=overrides_for(p.version)))
    cores = json.loads(args.cores.read_text()) if args.cores else None
    print(f"{p.version}: {', '.join(shipped)} | {args.seconds:g}s search budget", flush=True)
    optimized, history, elapsed = search(
        judge, shipped, colors, pools, args.seconds, args.rounds, args.seed,
        cores=cores, max_overlap=args.max_overlap, search_ffmclin=args.search_ffmclin,
    )
    print(f"Search finished in {elapsed:.1f}s, {len(history)} completed rounds with accepted swaps.", flush=True)
    for name, cards in optimized.items():
        check_deck(cards, pools[colors[name]])
    base_seed = args.seed + HOLDOUT_BLOCK
    scores = {}
    for agent in JUDGES:
        label = "Rust " + AGENT_NAMES[agent]
        scores[label] = holdouts(judge, shipped, optimized, agent, args.holdout_games, base_seed)
        show_holdouts(label, scores[label])
    report = {"preset": p.version, "seed": args.seed, "search_seconds": round(elapsed, 3),
              "rounds": history, "colors": colors, "shipped": shipped,
              "optimized": optimized, "holdouts": scores}
    summary = undertuned_summary(history, pools, colors, optimized)
    show_undertuned_summary(summary)
    report["undertuned_summary"] = summary
    if args.audit_games:
        neutrals = sorted(
            name for name, card in p.cards.items()
            if card.faction == "Neutral" and not card.is_token
            and all(name in pools[c] for c in pools)
        )
        audit_seed = base_seed + 3 * BLOCK
        ablation_key = "all_card_ablations" if args.audit_all_cards else "added_card_ablations"
        ablation_fn = all_card_ablations if args.audit_all_cards else added_card_ablations
        lin_audit = {
            "games_per_check": args.audit_games,
            ablation_key: ablation_fn(judge, shipped, optimized, 1, args.audit_games, audit_seed),
            "neutral_insertion_sweep": neutral_insertion_sweep(judge, neutrals, optimized, 1, args.audit_games, audit_seed + BLOCK),
        }
        show_card_audit("Rust Linear", lin_audit)
        report["card_audit"] = {"Rust Linear": lin_audit}
        if args.audit_ffmclin:
            flagged_added = {(r["deck"], r["card"]) for r in lin_audit[ablation_key] if r["outlier"]}
            flagged_neutrals = {r["card"] for r in lin_audit["neutral_insertion_sweep"] if r["outlier"]}
            if flagged_added or flagged_neutrals:
                print(f"\nConfirming flagged outliers with FastFlatMC-lin ({args.audit_ffmclin} games/check)...", flush=True)
                ff_audit = {
                    "games_per_check": args.audit_ffmclin,
                    ablation_key: ablation_fn(
                        judge, shipped, optimized, FASTFLATMC_LIN, args.audit_ffmclin, audit_seed + 2 * BLOCK, only=flagged_added),
                    "neutral_insertion_sweep": neutral_insertion_sweep(
                        judge, neutrals, optimized, FASTFLATMC_LIN, args.audit_ffmclin, audit_seed + 3 * BLOCK, only=flagged_neutrals),
                }
                show_card_audit("Rust FastFlatMC-lin", ff_audit)
                report["card_audit"]["Rust FastFlatMC-lin"] = ff_audit
            else:
                print("\nNo card-audit outliers flagged for FastFlatMC-lin confirmation.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved lists, accepted swaps, and Rust holdouts: {output}", flush=True)

    if args.ffmclin_games:
        label = "Rust " + AGENT_NAMES[FASTFLATMC_LIN]
        print(f"\nValidating with {label}...", flush=True)
        scores[label] = fast_holdout(judge, shipped, optimized, args.ffmclin_games, base_seed + 2 * BLOCK)
        show_holdouts(label, scores[label])
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nAdded FastFlatMC-lin holdout to {output}", flush=True)

    if args.python_games:
        print("\nValidating in the native Python engine...", flush=True)
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), mp_context=get_context("spawn")) as ex:
            py_ref = Referee(shipped, partial(python_batch, ex, p.version))
            label = "Python Linear"
            scores[label] = holdouts(py_ref, shipped, optimized, 1, args.python_games, base_seed + BLOCK)
            show_holdouts(label, scores[label])
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nAdded Python holdouts to {output}")


if __name__ == "__main__":
    main()
