"""Cross-agent meta comparison for the Rust sim_core engine.

Runs a preset's self-play matrix under several agents and shows each deck's
average win rate side by side. This is the key diagnostic for distinguishing a
REAL balance problem (dominant under every agent, weak and strong alike) from an
AGENT ARTIFACT (dominant only under strong agents). See the Arcadia vs v1-Legion
contrast: v1 Legion is agent-robust (real); v11 Arcadia spikes only under strong
play (suspected agent lean).

Usage:
    python3 python/meta_compare.py --version v11
    python3 python/meta_compare.py --version v1 --agents Heuristic,Linear,NNUE -n 400
"""

from __future__ import annotations

import argparse
import time

import sim_core
from run_sim import AGENT_CODES, AGENT_NAMES, agent_code
from sim_presets import CURRENT_VERSION, get_preset, list_presets, overrides_for


def avg_matrix(version, agent, n):
    p = get_preset(version)
    names = p.names
    flags = p.rule_flags
    ov = overrides_for(version)
    seeds = list(range(n))
    avg = {}
    for nA in names:
        tot_w = tot_g = 0
        for nB in names:
            if nA == nB:
                continue
            dA, dB = p.decks[nA], p.decks[nB]
            half = n // 2
            r0 = sim_core.play_batch(dA["cards"], dA["color"], agent,
                                     dB["cards"], dB["color"], agent, seeds[:half], flags, ov)
            r1 = sim_core.play_batch(dB["cards"], dB["color"], agent,
                                     dA["cards"], dA["color"], agent, seeds[half:], flags, ov)
            tot_w += sum(1 for r in r0 if r == 0) + sum(1 for r in r1 if r == 1)
            tot_g += n
        avg[nA] = 100.0 * tot_w / tot_g
    return names, avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=CURRENT_VERSION, choices=list_presets())
    ap.add_argument("--agents", default="Heuristic,Linear,FastFlatMC-lin,NNUE",
                    help="comma-separated agent names or codes")
    ap.add_argument("-n", "--games", type=int, default=600, help="games per pairing per agent")
    args = ap.parse_args()

    agents = [agent_code(x.strip()) for x in args.agents.split(",")]
    # Lower game counts for expensive rollout agents.
    rollout_agents = {AGENT_CODES[n] for n in AGENT_CODES if "MC" in n}  # FastFlatMC*, ISMCTS*

    def n_for(a):
        if a in rollout_agents:
            return min(args.games, 300)
        return args.games

    t = time.time()
    results = {}
    names = None
    for a in agents:
        names, results[a] = avg_matrix(args.version, a, n_for(a))
    dt = time.time() - t

    print(f"\n{args.version} cross-agent self-play (avg WR per deck), {dt:.0f}s\n")
    hdr = f"{'deck':<20}" + "".join(f"{AGENT_NAMES[a][:11]:>13}" for a in agents)
    print(hdr)
    for nm in names:
        print(f"{nm:<20}" + "".join(f"{results[a][nm]:>12.1f}%" for a in agents))

    print("\nspread per agent:")
    for a in agents:
        v = results[a]
        sp = max(v.values()) - min(v.values())
        print(f"  {AGENT_NAMES[a]:<14} {sp:5.1f}pp  (best {max(v, key=v.get)}, worst {min(v, key=v.get)})")

    # Robustness flag: a deck dominant under EVERY agent vs only strong ones.
    print("\ndiagnostic (dominant = avg >= 60%):")
    for nm in names:
        doms = [AGENT_NAMES[a] for a in agents if results[a][nm] >= 60]
        if doms:
            tag = "AGENT-ROBUST (likely real)" if len(doms) == len(agents) else "strong-play-only (suspected agent lean)"
            print(f"  {nm}: dominant under {doms} -> {tag}")


if __name__ == "__main__":
    main()
