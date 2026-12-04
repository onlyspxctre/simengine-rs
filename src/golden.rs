//! Golden fixed-seed regression for refactors that must not change play.
//!
//! Each case plays a short deck- and seat-balanced round-robin and hashes
//! every game's winner, turn count, vitalities and zone sizes. A refactor that
//! claims "no behavior change" must leave every hash untouched; a change that
//! intentionally alters play updates the hashes in the same commit and says so.
//!
//! Run: `cargo test --release --lib golden -- --ignored --nocapture`
//! Rebless after an intentional change: `GOLDEN_PRINT=1 cargo test --release --lib golden -- --ignored --nocapture`

use crate::engine::{new_game, play_game};
use crate::registry::id_by_name;
use crate::state::{CardOverride, Flags, GameState, OverrideMap};
use crate::types::*;
use crate::agents::HeuristicPolicy;
use crate::fastflatmc_agent::FastFlatMcPolicy;
use crate::flatmc_agent::FlatMcPolicy;
use crate::ismcts_agent::IsmctsPolicy;
use crate::linear_agent::LinearPolicy;
use crate::nnue_agent::NnuePolicy;
use crate::AgentPolicy;
use rayon::prelude::*;
use std::sync::Arc;

type List = &'static [(&'static str, i32)];

// Shipped edge decklists (edge rule flags == Flags::default()).
const MIDRANGE_ANKHENA: List = &[
    ("Dustbound Scavenger", 3), ("Fruit of Eternality", 3), ("Greedy Goblin", 2), ("Sand Monster", 3),
    ("Sentinel of Ritual", 3), ("Displaced Warrior", 3), ("Timeline Remnant", 3), ("Timeless Champion", 3),
    ("Slumbering Dragon", 3), ("Sand Spear", 3), ("Time Passage", 3), ("Shifting Entropy", 2),
    ("Fossilize", 3), ("Eclipse the Sun", 3),
];
const CONTROL_ANKHENA: List = &[
    ("Embalmed Corpse", 3), ("Dustbound Scavenger", 3), ("Fruit of Eternality", 3), ("Sand Monster", 3),
    ("Displaced Warrior", 2), ("Greedy Goblin", 2), ("Timeline Remnant", 2), ("Timeless Champion", 3),
    ("Destroyer of Timelines", 3), ("Sand Spear", 3), ("Time Passage", 3), ("Shifting Entropy", 2),
    ("Fossilize", 3), ("Eternal Slumber", 3), ("Entropic Reversal", 2),
];
const CONTROL_ARCADIA: List = &[
    ("Scholar of Arcadia", 2), ("Beta Defender", 3), ("Clairvoyant Mage", 3), ("Null Golem", 3),
    ("Alpha Defender", 3), ("Omega Defender", 3), ("Mana Shield", 3), ("Mana Slice", 3), ("Repress", 2),
    ("Retrospection", 1), ("Ancient Prophecy", 3), ("Flash of Knowledge", 3), ("Lightning", 2),
    ("Banish", 3), ("Meteor Shower", 3),
];
const AGGRO_LEGION: List = &[
    ("Scarlet Defect", 3), ("Crimson Cavalier", 3), ("Greedy Goblin", 3), ("Heedless Legionnaire", 3),
    ("Scarlet Vanguard", 3), ("Scarlet Outrider", 3), ("Minotaur", 3), ("Wartorn Barbarian", 2),
    ("Crimson Stained Axe", 3), ("Kingslayer", 3), ("Flurry", 3), ("Decapitate", 3), ("Spoils of War", 2),
    ("Flame Spear", 3),
];

// results/coopt-edge-veto.json "optimized": exercises Chromatic Golem and
// Scarlet Defect outside their usual decks.
const OPT_MIDRANGE_ANKHENA: List = &[
    ("Displaced Warrior", 3), ("Dustbound Scavenger", 3), ("Eclipse the Sun", 3), ("Fossilize", 3),
    ("Fruit of Eternality", 3), ("Greedy Goblin", 3), ("Sand Monster", 3), ("Sand Spear", 3),
    ("Scarlet Defect", 1), ("Sentinel of Ritual", 3), ("Slumbering Dragon", 3), ("Time Passage", 3),
    ("Timeless Champion", 3), ("Timeline Remnant", 3),
];
const OPT_CONTROL_ANKHENA: List = &[
    ("Destroyer of Timelines", 3), ("Displaced Warrior", 3), ("Dustbound Scavenger", 1), ("Embalmed Corpse", 3),
    ("Entropic Reversal", 2), ("Eternal Slumber", 3), ("Fossilize", 3), ("Fruit of Eternality", 3),
    ("Greedy Goblin", 3), ("Sand Monster", 3), ("Sand Spear", 3), ("Shifting Entropy", 1),
    ("Slumbering Dragon", 1), ("Time Passage", 3), ("Timeless Champion", 3), ("Timeline Remnant", 2),
];
const OPT_CONTROL_ARCADIA: List = &[
    ("Alpha Defender", 3), ("Ancient Prophecy", 3), ("Banish", 3), ("Beta Defender", 3), ("Chromatic Golem", 2),
    ("Clairvoyant Mage", 3), ("Flash of Knowledge", 3), ("Mana Shield", 3), ("Mana Slice", 3),
    ("Meteor Shower", 3), ("Null Golem", 3), ("Omega Defender", 3), ("Repress", 2), ("Retrospection", 1),
    ("Scholar of Arcadia", 2),
];
const OPT_AGGRO_LEGION: List = &[
    ("Chromatic Golem", 1), ("Crimson Cavalier", 3), ("Crimson Stained Axe", 1), ("Decapitate", 3),
    ("Flame Spear", 3), ("Flurry", 3), ("Greedy Goblin", 3), ("Heedless Legionnaire", 3), ("Kingslayer", 3),
    ("Minotaur", 3), ("Scarlet Defect", 3), ("Scarlet Outrider", 3), ("Scarlet Vanguard", 3),
    ("Spoils of War", 2), ("Wartorn Barbarian", 3),
];

const SHIPPED: [(List, Faction); 4] = [
    (MIDRANGE_ANKHENA, Faction::Ankhena),
    (CONTROL_ANKHENA, Faction::Ankhena),
    (CONTROL_ARCADIA, Faction::Arcadia),
    (AGGRO_LEGION, Faction::Legion),
];
const OPTIMIZED: [(List, Faction); 4] = [
    (OPT_MIDRANGE_ANKHENA, Faction::Ankhena),
    (OPT_CONTROL_ANKHENA, Faction::Ankhena),
    (OPT_CONTROL_ARCADIA, Faction::Arcadia),
    (OPT_AGGRO_LEGION, Faction::Legion),
];

/// v11 printed-card overrides relative to the current registry.
fn v11_overrides() -> OverrideMap {
    let mut o = OverrideMap::default();
    let id = |n: &str| id_by_name(n).unwrap();
    o.insert(id("Mana Shield Token"), CardOverride { vitality: Some(3), ..Default::default() });
    o.insert(id("Repress"), CardOverride { gray_cost: Some(0), ..Default::default() });
    o.insert(id("Meteor Shower"), CardOverride { colored_cost: Some(7), ..Default::default() });
    o.insert(id("Null Golem"), CardOverride { attack: Some(3), vitality: Some(3), ..Default::default() });
    o
}

fn deck(list: List) -> Vec<(CardId, i32)> {
    list.iter().map(|&(n, c)| (id_by_name(n).unwrap_or_else(|| panic!("unknown card {n}")), c)).collect()
}

fn fold(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x0000_0100_0000_01B3)
}

fn game_digest(gs: &GameState) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325;
    h = fold(h, gs.winner.unwrap() as u64);
    h = fold(h, gs.turn_number as u64);
    for p in &gs.players {
        h = fold(h, p.vitality as i64 as u64);
        h = fold(h, p.board.len() as u64);
        h = fold(h, p.hand.len() as u64);
        h = fold(h, p.main_deck.len() as u64);
        h = fold(h, p.graveyard.len() as u64);
        h = fold(h, p.exile.len() as u64);
    }
    h
}

/// Copy of `run_one`'s agent factory with default weights. Kept separate until
/// the factory is shared, so the golden hashes pin the old mapping.
fn agent(code: u8, seed: u64, seat: u8) -> AgentPolicy {
    let seat_seed = seed.wrapping_mul(7).wrapping_add(seat as u64);
    match code {
        1 => AgentPolicy::Linear(LinearPolicy::default()),
        2 => AgentPolicy::FlatMc(FlatMcPolicy { seed: seat_seed, ..Default::default() }),
        3 => AgentPolicy::FastFlatMc(FastFlatMcPolicy { seed: seat_seed, ..Default::default() }),
        4 => AgentPolicy::FastFlatMc(FastFlatMcPolicy { linear_rollout: true, seed: seat_seed, ..Default::default() }),
        6 => AgentPolicy::Nnue(NnuePolicy::default()),
        7 => AgentPolicy::FastFlatMc(FastFlatMcPolicy { nnue_rollout: true, seed: seat_seed, ..Default::default() }),
        8 => AgentPolicy::FastFlatMc(FastFlatMcPolicy { linear_rollout: true, nnue_shortlist: true, seed: seat_seed, ..Default::default() }),
        9 => AgentPolicy::Ismcts(IsmctsPolicy::with_seed(seat_seed)),
        _ => AgentPolicy::Heuristic(HeuristicPolicy),
    }
}

/// Hash `n` games per ordered pairing (mirrors included), seats split by seed parity.
fn round_robin(decks: &[(List, Faction); 4], overrides: &Arc<OverrideMap>, code: u8, n: u64) -> u64 {
    let decks: Vec<_> = decks.iter().map(|&(l, f)| (deck(l), f)).collect();
    let games: Vec<(usize, usize, u64)> =
        (0..4).flat_map(|i| (0..4).flat_map(move |j| (0..n).map(move |s| (i, j, s)))).collect();
    // Games run in parallel; digests are folded in a fixed order.
    let digests: Vec<u64> = games
        .par_iter()
        .map(|&(i, j, s)| {
            let seed = 1_000 * (i * 4 + j) as u64 + s;
            let (a, b) = if s % 2 == 1 { (j, i) } else { (i, j) };
            let mut gs = new_game(&decks[a].0, decks[a].1, &decks[b].0, decks[b].1, Flags::default(), seed);
            gs.overrides = Arc::clone(overrides);
            play_game(&mut gs, &agent(code, seed, 0), &agent(code, seed, 1));
            game_digest(&gs)
        })
        .collect();
    digests.into_iter().fold(0xCBF2_9CE4_8422_2325, fold)
}

/// (agent code, games per ordered pairing). Rollout agents get fewer games.
const AGENTS: &[(u8, u64)] = &[(0, 64), (1, 64), (2, 2), (3, 4), (4, 4), (6, 64), (7, 2), (8, 2), (9, 2)];

const GOLDEN: &[(&str, u8, u64)] = &[
    ("shipped", 0, 0x3C37D822ECF37B21),
    ("shipped", 1, 0x3B0498E9D08635AD),
    ("shipped", 2, 0x759AA66E88961F61),
    ("shipped", 3, 0x56AAB70150DE5744),
    ("shipped", 4, 0xF4593A4A4FEEC404),
    ("shipped", 6, 0x9257E7B762B91A85),
    ("shipped", 7, 0xB3A5F465C1EAE91F),
    ("shipped", 8, 0x0058565ADCF092E4),
    ("shipped", 9, 0x7293FA40EC967EC6),
    ("optimized", 0, 0x9F5591FF3157FA6E),
    ("optimized", 1, 0xCC11A9A019A5CE37),
    ("optimized", 2, 0x3E94BAA957D7B193),
    ("optimized", 3, 0x586A1A4B0C899326),
    ("optimized", 4, 0xDBF8E6881FC0F46D),
    ("optimized", 6, 0x0D0DF40530E84015),
    ("optimized", 7, 0xB9FD8946A5E04D41),
    ("optimized", 8, 0x2D79DC75FE1806CE),
    ("optimized", 9, 0x6494A613DC0744A2),
    ("shipped+v11ovr", 0, 0x48412B1794D2F760),
    ("shipped+v11ovr", 1, 0xF6887E8EA8FAAAE6),
    ("shipped+v11ovr", 2, 0x5D2392D2D844B04A),
    ("shipped+v11ovr", 3, 0x255FD524C7AB054A),
    ("shipped+v11ovr", 4, 0x51CC56326A4B7190),
    ("shipped+v11ovr", 6, 0x2FBC719CF1DCDF2F),
    ("shipped+v11ovr", 7, 0x3F3D2209023E670F),
    ("shipped+v11ovr", 8, 0xB235B8740B0B7D8C),
    ("shipped+v11ovr", 9, 0x6E2DDF2002E9E815),
];

#[test]
#[ignore = "slow: run in release before and after behavior-preserving refactors"]
fn golden() {
    let none = Arc::new(OverrideMap::default());
    let v11 = Arc::new(v11_overrides());
    let cases: [(&str, &[(List, Faction); 4], &Arc<OverrideMap>); 3] =
        [("shipped", &SHIPPED, &none), ("optimized", &OPTIMIZED, &none), ("shipped+v11ovr", &SHIPPED, &v11)];
    let print = std::env::var_os("GOLDEN_PRINT").is_some();
    let mut failures = Vec::new();
    for (label, decks, ovr) in cases {
        for &(agent, n) in AGENTS {
            let got = round_robin(decks, ovr, agent, n);
            if print {
                println!("    (\"{label}\", {agent}, 0x{got:016X}),");
                continue;
            }
            match GOLDEN.iter().find(|g| g.0 == label && g.1 == agent) {
                Some(&(_, _, want)) if want == got => {}
                Some(&(_, _, want)) => failures.push(format!("{label} agent {agent}: want 0x{want:016X}, got 0x{got:016X}")),
                None => failures.push(format!("{label} agent {agent}: no golden value (got 0x{got:016X})")),
            }
        }
    }
    assert!(failures.is_empty(), "golden hashes changed:\n  {}", failures.join("\n  "));
}
