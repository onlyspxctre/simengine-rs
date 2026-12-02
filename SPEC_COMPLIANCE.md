# Rust Spec Conformance

The source of truth is `../card_game.tex`, not the native Python engine or historical simulation reports. Rule tests use constructed game states and scripted choices to distinguish engine enforcement from agent policy decisions.

## Verification Checklist for Future Agents

1. **Run the Rust rule & agent test suite:**
   ```sh
   cargo test --locked --release --lib
   ```
   Currently **63 tests** pass (covering `../card_game.tex` rules, card hooks, archived preset overrides, and agent invariants).
2. **Run the Python preset & co-optimization tests:**
   ```sh
   PYTHONPATH=python .venv/bin/python -m unittest discover -s python -p "test_*.py"
   ```
   Currently **7 tests** pass (verifying live `edge` card parsing from `../card_game.tex` against the Rust registry, deck legality, and `co_optimize.py` holdouts).
3. **When modifying `../card_game.tex`, `src/registry_data.rs`, `src/engine.rs`, or `src/card_hooks_impls.rs`:**
   - Add scripted constructed-state tests in `src/tests.rs` (independent of agent policy) for every new or changed card/rule interaction.
   - Rebuild the Python extension (`VIRTUAL_ENV=.venv maturin develop --release --locked --quiet`) before running `python/run_sim.py` or `python/co_optimize.py`.
   - Keep archived presets (`v1`–`v11`) isolated via `Flags` / `CardOverride` rather than mutating historical rules.

## Covered Rules & Mechanics

| TeX section / card | What is tested and enforced |
|---|---|
| **Speeds; Attack Step; stack resolution** | Off-turn Fast requires a pending stack; Instants can affect the board before blockers; Fast effects resolve LIFO before damage. Removing a blocker opens the path to the hero (`Decapitate` at Fast speed; `Flame Spear` Slow unless made Fast). Main plays and responses share cast validation. |
| **Targeting, `Spellguard`, `Slumber`** | `Slumber` rejects targeted damage before mana is spent; invalidated targets void the spell at resolution. `Spellguard` grants full immunity to **Spells** (targeted and untargeted); untargeted `Meteor Shower` does not damage sleeping patrons. |
| **Spell/Patron timing exceptions** | `Shifting Entropy` affects spells, not Instant patrons. `Sand Monster` is interrupt-only. `Flash of Knowledge` is Instant and costs 1 colored mana as an interrupt. `Greedy Goblin`'s Greed draw waits for resolution. `Mana Slice` refunds mana only in legal combat windows. |
| **`Sand Spear`, `Flame Spear`, `Cleaving`** | `Sand Spear` triggers Slumber immediately after damage with no hero retaliation. `Flame Spear` is Slow and deals `5` (valid on friendly patrons; excess still hits the opponent). |
| **`Time Passage`** | Damage may target a hero; with the `v11+` rule flag, casting requires at least 2 cards left to mill. Losing the target before resolution voids the spell, including the mill. |
| **`Predict` & alternate-zone casting** | `Predict` choices are exposed via `Policy` for `Scholar of Arcadia`, `Clairvoyant Mage`, `Ancient Prophecy`, and `Mind Scramble`. `Retrospection` and `Drakespotter` exile-cast permissions and `Junk Golem` graveyard casting are enforced and tested. |
| **Targeted/modal cards** | `Shackling Chains` requires 3 distinct targets and propagates Fire damage. `Sentinel of Ritual` (Slumber / `+1/+1` counters), `Chained Dragon` Enrage targeting, and `Lightning` arena-destruction / pay options are covered. |
| **Exile vs destruction & Weapons** | `Banish` exiles board targets (patrons, weapons, Nodes, Arenas, Runes). Exiling `Kingslayer` does not trigger Wither; replacing or breaking it does, and re-equipping uses reduced attack with durability capped at 2. `Omega Defender` exiles on destruction, while `Decapitate` obliterates it to the graveyard. |
| **Mana and decking out** | Neutral mana cannot pay colored pips; colored mana can pay gray pips. Each failed draw creates one opposing `Grim Reaper`. |

## Known Gaps — Not Yet Fully Spec-Compliant

- **Full response priority:** General nested Instant interrupts are not modeled (aside from `Sand Monster`'s dedicated path). `Death Ward` auto-reveals without an optional reveal / Rune response stack. `Dispell` only handles cast-time interception, not full activation/reveal paths. Combat response windows enumerate hand plays, not all Slow activated abilities.
- **Attack and block choice:** Agents cannot declare arbitrary attacker subsets or attack orders (`legal_actions` exposes `AttackAll` as all-or-nothing), `Feeble` forced blocks are missing, and `Vindicator` auto-selects a target rather than enumerating all targets + pass.
- **Scope / remaining card approximations:** `Banish` target enumeration covers board permanents represented in the simulator rather than every possible reading of "ANYTHING." Remaining automatic `Bloom` / `Choose One` edge cases use heuristic defaults where not explicitly enumerated.
- **Simulator conventions:** The `70`-turn game cap / adjudication is a simulator convention rather than a printed rule. Built-in agents honor immediate terminal outcomes in their main-phase check, but do not model all opposing hidden interrupts at 1-ply.
