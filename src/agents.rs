//! Decoupled agent policies.
//!
//! Both agents implement `Policy::choose_action` over the engine's enumerated
//! legal actions. This is the rewrite (not a port) agreed for stage 2: the
//! Python HeuristicAgent drove the engine imperatively; here the engine drives
//! and the agent only scores/picks. Parity is statistical (similar win rates),
//! not move-for-move.

use crate::action::{Action, Policy};
use crate::engine::legal_actions;
use crate::registry::card_def;
use crate::state::GameState;
use crate::types::*;

/// Shared tactical scoring of a candidate action, from pidx's view. Higher is
/// better. Captures the heuristic's priorities: develop board, attack when
/// profitable, play removal on threats, curve out.
fn action_value(gs: &GameState, pidx: usize, act: &Action) -> f32 {
    match act {
        Action::Pass => 0.0,
        Action::Attack { .. } => attack_value(gs, pidx),
        Action::PlayCard { hand_idx, .. } => {
            let c = &gs.players[pidx].hand[*hand_idx];
            play_value(gs, pidx, c.id)
        }
        Action::ActivateAbility { .. } => 0.5,
    }
}

fn play_value(gs: &GameState, pidx: usize, id: CardId) -> f32 {
    let d = card_def(id);
    // Prefer playing the most expensive thing we can (curve out), with a bump
    // for patrons (board presence) over situational spells.
    let base = d.total_cost() as f32;
    let kind_bump = match d.kind {
        Kind::Patron => 2.0,
        Kind::Weapon => 1.5,
        Kind::Spell => 1.0,
    };
    // Stat-weight patrons by body size.
    let body = (d.attack as f32) * 0.6 + (d.vitality as f32) * 0.4;
    base + kind_bump + body * 0.3
}

fn attack_value(gs: &GameState, pidx: usize) -> f32 {
    let opp = 1 - pidx;
    let h = gs.hardened_amount();
    let my_atk: i32 = gs.players[pidx]
        .board
        .iter()
        .filter(|p| p.can_attack() && p.current_attack(gs) > 0)
        .map(|p| (p.current_attack(gs) - h).max(0))
        .sum();
    let weapon_atk = if gs.players[pidx].weapon.is_some() && gs.players[pidx].hero_attacks_this_turn == 0 {
        (gs.players[pidx].weapon.as_ref().unwrap().attack - h).max(0)
    } else {
        0
    };
    let pressure = (my_atk + weapon_atk) as f32;
    let opp_blockers = gs.players[opp].board.iter().filter(|p| p.can_block()).count() as f32;
    // Attacking is good when we out-pressure their blockers; strongly good if lethal.
    let lethal = (my_atk + weapon_atk) >= gs.players[opp].vitality;
    if lethal {
        return 1000.0;
    }
    pressure * 1.5 - opp_blockers * 1.0
}

/// HeuristicAgent: greedily take the highest-value legal action, pass if nothing
/// scores above a small threshold (so it doesn't attack into bad trades).
pub struct HeuristicPolicy;

impl Policy for HeuristicPolicy {
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        let mut best = 0usize; // Pass
        let mut best_v = 0.01f32; // tiny threshold above Pass
        for (i, a) in actions.iter().enumerate() {
            let v = action_value(gs, pidx, a);
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best
    }

    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        // Toss cards costing > 3 (keep a playable early curve).
        gs.players[pidx]
            .hand
            .iter()
            .enumerate()
            .filter(|(_, c)| card_def(c.id).total_cost() > 3)
            .map(|(i, _)| i)
            .collect()
    }

    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        // Discard the cheapest cards (keep impactful ones).
        let mut idx: Vec<usize> = (0..gs.players[pidx].hand.len()).collect();
        idx.sort_by_key(|&i| card_def(gs.players[pidx].hand[i].id).total_cost());
        idx.into_iter().take(n).collect()
    }
}

/// LinearAgent: score the *resulting state* of each action with a weight vector.
/// This is the model class that fits the decoupled interface naturally. Stage 2
/// ships a feature-scoring stub; real weights are loaded in the LinearAgent stage.
pub struct LinearPolicy {
    pub weights: Vec<f32>,
}

impl Policy for LinearPolicy {
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        // For stage 2 we reuse the heuristic ordering; full one-step state
        // evaluation with clone+score is wired in the LinearAgent stage.
        let mut best = 0usize;
        let mut best_v = 0.01f32;
        for (i, a) in actions.iter().enumerate() {
            let v = action_value(gs, pidx, a) + self.weights.first().copied().unwrap_or(0.0) * 0.0;
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best
    }
}

#[allow(dead_code)]
fn _unused(gs: &GameState, pidx: usize) {
    let _ = legal_actions(gs, pidx);
}
