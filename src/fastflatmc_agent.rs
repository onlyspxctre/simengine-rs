//! FastFlatMC: FlatMC tuned to match the Python implementation closely.
//!
//! Differences from flatmc_agent::FlatMcPolicy that make it faster and more
//! faithful to Python's FlatMCAgent:
//!   - rollouts=12, top_k=3 (Python defaults), fewer playouts per decision.
//!   - the candidate pool is the heuristic-SCORE-ORDERED top_k (via
//!     agents::action_value), so rollouts are spent on genuinely good candidates
//!     rather than an arbitrary subset. This both matches Python's
//!     `candidates[:top_k]` on a score-sorted list AND avoids wasted playouts.
//!   - the heuristic's top candidate is the baseline; override only by margin.
//!
//! Same determinize + rollout-to-terminal core; this is purely a tuning/selection
//! refinement for cheaper, Python-faithful behavior.

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::{action_value, heuristic_block_plan, HeuristicPolicy};
use crate::engine::{apply_action_eval, play_out, play_out_after_pass};
use crate::registry::card_def;
use crate::state::{GameState, Rng};
use crate::types::*;

pub struct FastFlatMcPolicy {
    pub rollouts: u32,
    pub top_k: usize,
    pub margin: f32,
    pub linear_rollout: bool, // use LinearPolicy (vs HeuristicPolicy) for playouts
    pub seed: u64,
}

impl Default for FastFlatMcPolicy {
    fn default() -> Self {
        // Python FlatMCAgent defaults.
        FastFlatMcPolicy { rollouts: 12, top_k: 3, margin: 0.08, linear_rollout: false, seed: 0xFA57_11C0 }
    }
}

impl FastFlatMcPolicy {
    fn determinize(&self, gs: &mut GameState, root: usize, rng: &mut Rng) {
        let opp = 1 - root;
        let tokens: Vec<_> = gs.players[opp].hand.iter().filter(|c| card_def(c.id).is_token).cloned().collect();
        let nontok: Vec<_> = gs.players[opp].hand.iter().filter(|c| !card_def(c.id).is_token).cloned().collect();
        gs.players[opp].main_deck.extend(nontok.iter().cloned());
        let deck = &mut gs.players[opp].main_deck;
        rng.shuffle(deck);
        let redraw = nontok.len().min(gs.players[opp].main_deck.len());
        let mut new_hand = tokens;
        for _ in 0..redraw {
            new_hand.push(gs.players[opp].main_deck.remove(0));
        }
        gs.players[opp].hand = new_hand;
        let my_deck = &mut gs.players[root].main_deck;
        rng.shuffle(my_deck);
    }

    fn evaluate(&self, gs: &GameState, pidx: usize, action: Option<Action>, base_seed: u64) -> f32 {
        let h = HeuristicPolicy;
        let lin = crate::linear_agent::LinearPolicy::default();
        let mut rng = Rng::new(base_seed);
        let mut wins = 0u32;
        for _ in 0..self.rollouts {
            let mut sim = gs.clone();
            self.determinize(&mut sim, pidx, &mut rng);
            let winner = if let Some(act) = action {
                apply_action_eval(&mut sim, pidx, act);
                if let Some(w) = sim.winner {
                    w
                } else if self.linear_rollout {
                    play_out(&mut sim, &lin, &lin)
                } else {
                    play_out(&mut sim, &h, &h)
                }
            } else if self.linear_rollout {
                play_out_after_pass(&mut sim, pidx, &lin, &lin)
            } else {
                play_out_after_pass(&mut sim, pidx, &h, &h)
            };
            if winner == pidx {
                wins += 1;
            }
        }
        wins as f32 / self.rollouts as f32
    }

    fn choose_nonterminal_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let base_seed = self.seed
            ^ (gs.turn_number as u64).wrapping_mul(0x9E37)
            ^ ((pidx as u64) << 16)
            ^ (gs.players[pidx].available_total_mana() as u64).wrapping_mul(0x517C_C1B7);

        let mut scored: Vec<(usize, f32)> = actions
            .iter()
            .enumerate()
            .filter(|(_, a)| !matches!(a, Action::Pass))
            .map(|(i, a)| (i, action_value(gs, pidx, a)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(self.top_k.max(1));

        if scored.is_empty() {
            return 0;
        }

        let pass_i = actions.iter().position(|a| matches!(a, Action::Pass));
        // If heuristic wants to Pass (all non-Pass moves <= 0.01), make Pass the baseline!
        if scored[0].1 <= 0.01 {
            if let Some(pi) = pass_i {
                let mut best_i = pi;
                let mut best_wr = self.evaluate(gs, pidx, None, base_seed);
                for &(i, _) in &scored {
                    let wr = self.evaluate(gs, pidx, Some(actions[i]), base_seed);
                    if wr > best_wr + self.margin {
                        best_wr = wr;
                        best_i = i;
                    }
                }
                return best_i;
            }
        }

        let top_i = scored[0].0;
        let mut best_i = top_i;
        let mut best_wr = self.evaluate(gs, pidx, Some(actions[top_i]), base_seed);

        for &(i, _) in scored.iter().skip(1) {
            let wr = self.evaluate(gs, pidx, Some(actions[i]), base_seed);
            if wr > best_wr + self.margin {
                best_wr = wr;
                best_i = i;
            }
        }
        if let Some(pi) = pass_i {
            let wr = self.evaluate(gs, pidx, None, base_seed);
            if wr > best_wr + self.margin {
                best_i = pi;
            }
        }
        best_i
    }
}

impl Policy for FastFlatMcPolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        crate::agents::with_terminal_guard(gs, pidx, actions, |safe| self.choose_nonterminal_action(gs, pidx, safe))
    }

    fn outrider_pay(&self, gs: &GameState, pidx: usize, cost: i32) -> bool {
        crate::agents::heuristic_outrider_pay(gs, pidx, cost)
    }
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        heuristic_block_plan(gs, pidx, attackers)
    }
    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        crate::agents::heuristic_mulligan(gs, pidx)
    }
    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        crate::agents::heuristic_discards(gs, pidx, n)
    }
    fn sand_monster(&self, gs: &GameState, pidx: usize, spell_id: CardId) -> bool {
        crate::agents::heuristic_sand_monster(gs, pidx, spell_id)
    }
    fn cast_dispell(&self, gs: &GameState, pidx: usize, name: &str) -> bool {
        crate::agents::heuristic_cast_dispell(gs, pidx, name)
    }
    fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
        crate::agents::heuristic_respond_to_stack(gs, pidx)
    }
    fn predict(&self, gs: &GameState, pidx: usize, top: &[crate::state::CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) {
        crate::agents::heuristic_predict(gs, pidx, top, is_prophecy)
    }
    fn predict_opponent(&self, gs: &GameState, pidx: usize, opp_idx: usize, top: &[crate::state::CardInst]) -> (Vec<usize>, Vec<usize>) {
        crate::agents::heuristic_predict_opponent(gs, pidx, opp_idx, top)
    }
    fn scavenger_mode(&self, gs: &GameState, pidx: usize) -> bool {
        crate::agents::heuristic_scavenger_mode(gs, pidx)
    }
    fn sentinel_target(&self, gs: &GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> {
        crate::agents::heuristic_sentinel_target(gs, pidx, allow_sleeping)
    }
    fn chained_dragon_target(&self, gs: &GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) {
        crate::agents::heuristic_chained_dragon_target(gs, pidx, dmg)
    }
    fn lightning_option(&self, gs: &GameState, pidx: usize) -> u8 {
        crate::agents::heuristic_lightning_option(gs, pidx)
    }
}
