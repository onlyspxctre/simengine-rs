# Rust v11 rules conformance

The source of truth is the current `../card_game.tex`, not the Python engine or the old implementation checklist. These tests use constructed game states and scripted choices to distinguish engine enforcement from a policy choosing (or overlooking) a play. This is a conformance pass for the current printed game; it does not certify the legacy presets or every rule in the TeX.

## This pass

Run `cargo test --locked --release --lib`. The suite has **34 tests** (17 new, one older test strengthened). Applying the same tests to the preceding engine (`2e1d54e`), with only an `Action` constructor adapter, produced **15 failures**. They all pass on the updated engine.

| TeX section / card | What is tested or corrected |
|---|---|
| **Speeds; Attack Step; stack resolution** | Off-turn Fast requires a pending stack; Instants can affect the board before blockers; Fast effects stay pending and resolve LIFO before damage. A removed blocker opens the way to the hero. Decapitate can do this at its printed Fast speed; Flame Spear cannot unless made Fast. Main plays and responses share cast validation. |
| **Targeting and casting conditions** | Spellguard and Slumber reject targeted damage before mana is spent; an invalidated target voids the entire spell at resolution. Untargeted Meteor Shower can hit Spellguard, but does not damage sleeping patrons. |
| **Spell/Patron timing exceptions** | Shifting Entropy affects spells, not Instant patrons. Sand Monster is interrupt-only. Flash of Knowledge is Instant and costs one colored mana as an interrupt. Greedy Goblin's Greed draw waits for the patron to resolve. Mana Slice doesn't get an off-turn cast outside a window; its mana refund is tested in real combat. |
| **Flame Spear; Cleaving** | The printed card is **Slow and deals 5**, not 6. Friendly patrons are valid targets; excess from the spell still damages the caster's opponent. The native Python engine currently uses 6 and is not the oracle for this card. |
| **Time Passage** | Damage may target a hero; with the v11 rule setting the cast requires at least two cards left to mill. Losing the chosen target before resolution voids the spell, including the mill. |
| **Exile versus destruction** | Banish exiles board targets rather than putting them in the graveyard; tests cover weapons, Nodes, Arenas and Runes. Exiling Kingslayer does not trigger Wither. Destroying Omega Defender exiles it; Decapitate obliterates it into its graveyard instead. |
| **Weapons** | Replacing Kingslayer destroys it, triggering Wither just like durability breakage. Re-equipping the returned card uses its reduced attack, and durability is capped at two. |
| **Mana and decking out** | Neutral mana cannot pay colored pips; colored mana can pay gray pips. Each failed draw creates one opposing Grim Reaper, independently of the previous draw. |

For simulations, the existing shared combat policy now has some of the newly legal lines: it can use after-blocker Decapitate and defensive Instants. It is not an exhaustive response policy. Rules tests do not depend on those tactics except where explicitly testing production policies.

## Known gaps — not yet spec-compliant

- **Full response priority:** General nested Instant interrupts are not modeled (Sand Monster has a dedicated path). Death Ward auto-reveals without the optional reveal / Rune response stack. Dispell only has cast-time interception, not the full activation/reveal path. The combat window enumerates hand plays, not all activated abilities; e.g. the Slow tap abilities still resolve directly.
- **Attack and block choice:** Agents don't get to declare arbitrary subsets or order attacks freely, Feeble forced blocks are missing, and the current Vindicator implementation automatically picks a target rather than offering all choices and a pass. These are game action-space gaps, not just heuristic weights.
- **Predict and zones:** Scholar, Clairvoyant Mage, Ancient Prophecy and Mind Scramble still lack full Predict choices; Ancient Prophecy uses a fixed 6 damage. Retrospection, Drakespotter's temporary play permission, and Junk Golem's graveyard play are incomplete. Banish's target enumeration covers the board cards the simulator represents, not other possible interpretations of the printed “ANYTHING.”
- **Other explicit options:** Shackling Chains does not select three distinct targets. Lightning does not offer the printed 12-damage arena destruction option. Several Bloom/Choose One cards still use automatic choices (e.g. Sentinel of Ritual, Dustbound Scavenger, Destroyer of Timelines).
- **Simulation policy and historical presets:** Legal play is not necessarily good play. The built-in agents now honor terminal results in their main-phase model, but that model still does not simulate all opposing interrupts. The 70-turn adjudication is a simulator convention, not a printed win rule. The batch API now carries archived printed mana costs, but older presets still have unmodeled rule interactions.

## Same-lists check after the fixes

With the five optimized lists from `results/coopt-v11-60s.json`, the same 4,000 holdout games/pair and the same weights, Arcadia averaged **74.4%** under Rust Linear (previously **78.0%**) and **69.1%** under Rust Heuristic (previously **67.0%**). The listed corrections were applied together; this is not an estimate of any one fix's impact. The old optimizer report is retained as a pre-change result, and the decks were not re-optimized.

After rebuilding with `maturin develop --release --locked`, the Rust self-play row can be reproduced from the original report (the field, seat assignments and seed schedule are unchanged):

```sh
PYTHONPATH=python RAYON_NUM_THREADS=8 .venv/bin/python - <<'PY'
import json
from functools import partial
from co_optimize import HOLDOUT_BLOCK, Referee, get_preset, overrides_for, rust_batch

with open('results/coopt-v11-60s.json') as f:
    run = json.load(f)
field, name = run['optimized'], 'Control Arcadia'
ref = Referee(field, partial(rust_batch, run['colors'], get_preset('v11').rule_flags,
                             overrides=overrides_for('v11'))
for agent in (1, 0):  # Linear, Heuristic
    wins = {opp: ref.wins(name, field[name], opp, deck, agent, 4000, run['seed'] + HOLDOUT_BLOCK)
            for opp, deck in field.items() if opp != name}
    print(agent, wins, sum(wins.values()) / 16000)
PY
```
