//! Linear-evaluation agent (Rust port of Python's LinearAgent).
//!
//! Scores each candidate action by the learned value of the state it produces:
//! clone the state, apply the action, extract the 21-feature vector, dot with
//! the learned weights, pick the argmax. This is the same model class as the
//! Python LinearAgent and uses the same proven 21 weights.
//!
//! Guardrail (per design): the candidate set comes from legal_actions, which is
//! broad for card plays/targets; the heuristic's attack *selectivity* lives in
//! combat, not here, so LinearAgent is not pruned by the heuristic's greedy
//! attack choices at the card level. (Attack granularity is still a single
//! all-or-nothing action in the engine; noted as a known limitation.)

use crate::action::{Action, AttackerInfo, Policy};
use crate::engine::{apply_action_eval, legal_actions};
use crate::registry::card_def;
use crate::state::GameState;
use crate::types::*;

/// The default LinearAgent weights live in the generated weights.rs module
/// (fit on Rust self-play), mirroring Python's weights.py. Re-exported as WEIGHTS
/// for the existing call sites.
pub use crate::weights::DEFAULT_WEIGHTS as WEIGHTS;

const KW_RELEVANT: [u16; 5] = [
    Keywords::CLEAVING,
    Keywords::FIRST_STRIKE,
    Keywords::VINDICATOR,
    Keywords::SPELLGUARD,
    Keywords::MENACING,
];

fn threat_sum(gs: &GameState, pidx: usize) -> f32 {
    gs.players[pidx]
        .board
        .iter()
        .filter(|p| !p.is_asleep())
        .map(|p| p.current_attack(gs) as f32 * 2.2 + p.vitality as f32 * 0.9)
        .sum()
}

fn kw_count(gs: &GameState, pidx: usize) -> i32 {
    gs.players[pidx]
        .board
        .iter()
        .filter(|p| !p.is_asleep())
        .map(|p| KW_RELEVANT.iter().filter(|&&k| p.has_keyword(k)).count() as i32)
        .sum()
}

/// The 21-feature vector from pidx's view (matches Python extract_features[:21]).
pub fn extract_features(gs: &GameState, pidx: usize) -> [f32; 21] {
    let opp = 1 - pidx;
    let me = &gs.players[pidx];
    let ov = &gs.players[opp];

    let my_awake: Vec<&_> = me.board.iter().filter(|p| !p.is_asleep()).collect();
    let op_awake: Vec<&_> = ov.board.iter().filter(|p| !p.is_asleep()).collect();
    let my_atk: i32 = my_awake.iter().map(|p| p.current_attack(gs)).sum();
    let op_atk: i32 = op_awake.iter().map(|p| p.current_attack(gs)).sum();
    let my_vit: i32 = my_awake.iter().map(|p| p.vitality).sum();
    let op_vit: i32 = op_awake.iter().map(|p| p.vitality).sum();
    let my_sleep: i32 = me.board.iter().filter(|p| p.is_asleep()).map(|p| p.base_attack).sum();
    let op_sleep: i32 = ov.board.iter().filter(|p| p.is_asleep()).map(|p| p.base_attack).sum();

    [
        1.0,
        (me.vitality - ov.vitality) as f32 / 30.0,
        me.vitality as f32 / 30.0,
        (my_atk - op_atk) as f32 / 10.0,
        (my_vit - op_vit) as f32 / 10.0,
        (my_awake.len() as f32 - op_awake.len() as f32) / 5.0,
        (threat_sum(gs, pidx) - threat_sum(gs, opp)) / 20.0,
        (me.hand.len() as f32 - ov.hand.len() as f32) / 7.0,
        me.hand.len() as f32 / 10.0,
        (me.sources_total - ov.sources_total) as f32 / 10.0,
        me.available_total_mana() as f32 / 10.0,
        (me.main_deck.len() as f32 - ov.main_deck.len() as f32) / 20.0,
        me.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
        ov.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
        my_sleep as f32 / 10.0,
        op_sleep as f32 / 10.0,
        kw_count(gs, pidx) as f32 / 6.0,
        kw_count(gs, opp) as f32 / 6.0,
        me.nodes.len() as f32 / 3.0,
        ov.nodes.len() as f32 / 3.0,
        (me.graveyard.len() as f32 - ov.graveyard.len() as f32) / 20.0,
    ]
}

fn score_with(w: &[f32; 21], gs: &GameState, pidx: usize) -> f32 {
    extract_features(gs, pidx)
        .iter()
        .zip(w.iter())
        .map(|(f, wi)| f * wi)
        .sum()
}

pub struct LinearPolicy {
    pub weights: [f32; 21],
}

impl Default for LinearPolicy {
    fn default() -> Self {
        LinearPolicy { weights: WEIGHTS }
    }
}

impl Policy for LinearPolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        // Value of passing (the current state) as the baseline.
        let base = score_with(&self.weights, gs, pidx);
        let mut best_i = 0usize;
        let mut best_v = base;
        for (i, act) in actions.iter().enumerate() {
            if matches!(act, Action::Pass) {
                continue;
            }
            // One-step lookahead: clone, apply, score the resulting state.
            let mut sim = gs.clone();
            apply_action_eval(&mut sim, pidx, *act);
            // The feature model compares positions, not finished games. In
            // particular, slumbering a threat cannot outweigh losing our hero.
            match sim.winner {
                Some(winner) if winner == pidx => return i,
                Some(_) => continue,
                None => {}
            }
            let v = score_with(&self.weights, &sim, pidx);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    // Reuse the heuristic's competent blocking + interrupt behavior as the
    // non-action-phase policy (these aren't the main-phase decision LinearAgent
    // improves, and a learned blocker is out of scope here).
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        crate::agents::heuristic_block_plan(gs, pidx, attackers)
    }
    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        gs.players[pidx]
            .hand
            .iter()
            .enumerate()
            .filter(|(_, c)| gs.printed_total_cost(c.id) > 3)
            .map(|(i, _)| i)
            .collect()
    }
    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..gs.players[pidx].hand.len()).collect();
        idx.sort_by_key(|&i| gs.printed_total_cost(gs.players[pidx].hand[i].id));
        idx.into_iter().take(n).collect()
    }
    fn sand_monster(&self, gs: &GameState, _pidx: usize, spell_id: CardId) -> bool {
        let d = card_def(spell_id);
        matches!(d.name, "Meteor Shower" | "Banish" | "Flame Spear" | "Ancient Prophecy"
            | "Eternal Slumber" | "Eclipse the Sun" | "Lightning") || gs.printed_total_cost(spell_id) >= 3
    }
    fn cast_dispell(&self, _gs: &GameState, _pidx: usize, name: &str) -> bool {
        matches!(name, "The Godrays" | "Shifting Entropy" | "Warped Reality" | "Lightning")
    }
}

#[allow(dead_code)]
fn _unused(gs: &GameState, pidx: usize) {
    let _ = legal_actions(gs, pidx);
}
