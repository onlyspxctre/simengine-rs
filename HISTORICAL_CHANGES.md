# Historical Balance & Engine Changes

Summary of the major balance iterations and simulator corrections leading to the current `edge` ruleset, without retaining superseded match matrices.

## `v11` → `v12`: Control Arcadia Nerfs
- **Why:** In `v11` (and especially in co-optimized neutral-heavy fields), `Control Arcadia` dominated the meta.
- **Printed changes:**
  - `Null Golem`: `3/3` → `2/2` with `Spellguard` (single-card ablation showed this stat nerf was by far the largest lever).
  - `Meteor Shower`: `7` blue → `8` blue (still deals `5`).
  - `Mana Shield`: tokens `0/3` → `0/2`.
  - `Repress`: `1` blue → `1` blue + `1` neutral.
- **Outcome:** Brought `Control Arcadia` back down toward the pack in `v12`, though neutral top-end stat sticks (`Rockfaced Troll`, `Ogre of the Acre`) still distorted co-optimization.

## `v12` → `edge`: Neutral Top-End Removal & Live TeX Preset
- **Why:** Co-optimization on `v12` repeatedly converged on `Rockfaced Troll` and `Ogre of the Acre`, polarizing `Control Arcadia` and `Midrange Ankhena` against the rest of the field.
- **Changes:**
  - Removed `Rockfaced Troll` and `Ogre of the Acre` from the printed card pool (`edge` now resolves directly from `../card_game.tex` and the Rust registry, with numbered presets preserved as standalone snapshots).
  - Fixed `Sand Spear` (Slumber triggers immediately after damage without hero retaliation), `Spellguard` (full immunity to Spells, while untargeted effects still resolve per rules), and `Eclipse the Sun` (guarded against empty-board casts).
  - Upgraded `LinearPolicy` (and `FastFlatMC-lin`'s shortlist) with a bounded `Heuristic` prior and 2-ply mana-setup lookahead (`Prismatic Crystal` and mana abilities).
- **Outcome:** Across all five archetypes (`Midrange Ankhena`, `Enrage Legion`, `Control Ankhena`, `Control Arcadia`, `Aggro Legion`), `FastFlatMC-lin` spreads compressed into a tight ~6 pp band with a healthy rock-paper-scissors triangle and zero lopsided matchups.
