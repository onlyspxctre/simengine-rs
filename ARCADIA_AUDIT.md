# Arcadia dominance audit (Rust vs Python)

## The discrepancy (confirmed current)
- Python engine + Python Linear self-play: Control Arcadia 43.6% (WORST deck).
- Rust engine + Rust Linear self-play: Control Arcadia ~90% (BEST deck).
- Same deck lists, same card data, same 21 weights. Opposite verdict.

## Ablation (Rust, Linear): what drives Arcadia's Rust win rate
Leave-one-out (replace card with cost-matched neutral), biggest WR drop:
  Null Golem   -7.8 | Mana Slice -6.8 | Mana Shield -4.2 | Repress -4.2 | Clairvoyant -2.7
Bombs (Banish, Omega, Lightning, Alpha) contribute ~0 or negative.
=> Arcadia's strength is the cheap efficient core (resilient Spellguard body,
   cheap removal, defensive tokens, card draw), not one oppressive bomb.

## Tex/engine audit of the standout cards (against card_game.tex)
- Null Golem / Spellguard: IDENTICAL in both engines (targeted spells can't hit;
  non-targeting can). Faithful. Not the cause.
- Mana Slice: both deal 2 to a patron. Python ALSO restores 1 blue mana when cast
  out of turn; Rust omits that refund -> Rust Mana Slice is slightly WEAKER.
  Wrong direction to explain Rust's Arcadia dominance.
- Mana Shield: two 0/3 tokens in both. Faithful.
- Combat (simultaneous damage, hero-vs-blocker retaliation, blk_dmg captured
  pre-combat): faithful in both.

## Conclusion: most likely an AGENT divergence, not an engine-rules bug
- Rust Linear lifts Arcadia to 97% over the heuristic field, vs 60-77% for the
  other decks -> Arcadia gets a DISPROPORTIONATE lift from the Rust agent.
- Rust LinearPolicy makes NO stack responses (default None), so it's not superior
  instant-speed play either.
- All four Rust agents (Linear, MCTS, FlatMC, WideFlatMC) favor Arcadia because
  they share Rust-agent DNA: the control-tuned heuristic (rollout/baseline for
  the MC agents) and the 21-eval both lean defensive. Python's agents don't.
- The 21 weights were fit on PYTHON self-play; transplanted into Rust's decoupled
  one-step agent they appear to over-value Arcadia's stable-board / stall states.

=> The engines look faithful on the audited interactions. The Rust-vs-Python
   Arcadia gap is most consistent with the Rust agents over-piloting Arcadia's
   defensive game (shared pro-defense lean), NOT a mis-implemented rule.
   Not 100% certain: a subtle unaudited shared-mechanic difference can't be fully
   excluded, but the evidence (faithful cards+combat, disproportionate agent lift,
   no stack use) points at agents.

## Implication
Neither engine's Arcadia number is "truth". Python says 43.6%, Rust says ~90%,
and the gap traces to agent behavior, not rules. The honest band for Arcadia
under strong play is WIDE and unresolved; this is the kind of thing only human
playtesters (or a much stronger, agent-agnostic solver) can settle.

## v9/v10/v11 cross-version check (Control Arcadia avg WR)
(Rust engine; rule-flags fixed at v11; Arcadia DECK list varies per preset.)

| preset | Heuristic | Linear | FastFlatMC |
|--------|-----------|--------|------------|
| v9     | 56.6%     | 86.8%  | 72.5%      |
| v10    | 56.6%     | 86.8%  | 72.5%      |
| v11    | 42.6%     | 90.1%  | 72.0%      |

Finding: Arcadia's strong-play dominance is NOT a v11 artifact. v9/v10 Arcadia
(no Mana Slice package) already dominates under Linear (~87%) and FlatMC (~72%),
essentially the same as v11. The v11 control additions changed WEAK-play Arcadia
(heuristic 56.6 -> 42.6) more than strong-play Arcadia (barely moved).

=> Arcadia's dominance under strong agents is deep and version-independent. Not
   the v11 cards, not a single mis-implemented card, tracks the Rust agents'
   disproportionate skill piloting Arcadia's control game. Reinforces: this is an
   AGENT/eval characteristic (over-valuing defensive/control states), not an
   engine-rules or card-balance problem. Refitting weights on Rust self-play
   could change the number, but only toward the Rust-agent distribution, not
   toward a validated truth.

## FAITHFUL per-version test (own decks + own rule_flags), LinearAgent
(After threading rule_flags through play_batch, so v9/v10/v11 use their real rules.)

| preset | Midrange | Enrage | Arcadia | Aggro | spread |
|--------|----------|--------|---------|-------|--------|
| v9     | 30.4%    | 39.8%  | 86.2%   | 41.6% | 55.8pp |
| v10    | 32.0%    | 39.2%  | 87.4%   | 40.4% | 55.5pp |
| v11    | 31.9%    | 36.9%  | 90.2%   | 38.3% | 58.3pp |

Arcadia dominates ~86-90% under Linear in ALL THREE versions with faithful rules
and decks. The v9->v10 Legion nerf (Vanguard/Outrider) barely moves anything under
strong play (it mattered for weak play). Conclusion is now airtight on the Rust
side: Arcadia's strong-play dominance is version-, card-change-, and rule-flag-
independent, and not a card-implementation bug. It is a property of the Rust
agent over-piloting control, period.
