//! Flat Monte Carlo agent (depth-1 MCTS, uniform sampling).
//!
//! For each legal action: run K determinized rollouts (apply the action, then
//! finish the game with the heuristic rollout policy), average the win rate, and
//! pick the best. This is MCTS with a single tree level and no UCB selectivity,
//! so it's much cheaper than full MCTS while still evaluating lines by SIMULATING
//! TO OUTCOMES (not trusting a static eval), which is what makes it a robust,
//! cheap probe for whether a deck is genuinely favored.
//!
//! Includes a "finish now" (Pass) candidate so a control deck can choose to stop
//! committing resources, mirroring the Python FlatMC. Overrides the heuristic's
//! top choice only by a margin, so it degrades to the heuristic under noise.

use crate::action::Action;
use crate::agents::{HeuristicPolicy, MainPhasePolicy};
use crate::engine::{apply_action_eval, play_out, play_out_after_pass};
use crate::registry::card_def;
use crate::state::{GameState, Rng};

pub struct FlatMcPolicy {
    pub rollouts: u32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for FlatMcPolicy {
    fn default() -> Self {
        FlatMcPolicy { rollouts: 16, top_k: 4, seed: 0xF1A7_11C0 }
    }
}

impl FlatMcPolicy {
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

    /// Average win rate (0..1) for `pidx` of taking `action` (None = finish/pass).
    fn evaluate(&self, gs: &GameState, pidx: usize, action: Option<Action>, base_seed: u64) -> f32 {
        let h = HeuristicPolicy;
        let mut rng = Rng::new(base_seed);
        let mut wins = 0u32;
        for _ in 0..self.rollouts {
            let mut sim = gs.clone();
            self.determinize(&mut sim, pidx, &mut rng);
            let winner = if let Some(act) = action {
                apply_action_eval(&mut sim, pidx, act);
                if let Some(w) = sim.winner { w } else { play_out(&mut sim, &h, &h) }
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
        let top = crate::agents::heuristic_choice(gs, pidx, actions);
        let top_act = if matches!(actions[top], Action::Pass) { None } else { Some(actions[top]) };
        let top_wr = self.evaluate(gs, pidx, top_act, base_seed);
        let mut best_i = top;
        let mut best_wr = top_wr;
        let margin = 0.08f32;

        let mut scored: Vec<(usize, f32)> = actions
            .iter()
            .enumerate()
            .filter(|(i, a)| *i != top && !matches!(a, Action::Pass))
            .map(|(i, a)| (i, crate::agents::action_value(gs, pidx, a)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(self.top_k.max(1));

        for (i, _) in scored {
            let wr = self.evaluate(gs, pidx, Some(actions[i]), base_seed);
            if wr > best_wr + margin {
                best_wr = wr;
                best_i = i;
            }
        }
        if !matches!(actions[top], Action::Pass) {
            if let Some(pass_i) = actions.iter().position(|a| matches!(a, Action::Pass)) {
                let wr = self.evaluate(gs, pidx, None, base_seed);
                if wr > best_wr + margin {
                    best_i = pass_i;
                }
            }
        }
        best_i
    }
}

impl MainPhasePolicy for FlatMcPolicy {
    fn choose_main_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        crate::agents::with_terminal_guard(gs, pidx, actions, |safe| self.choose_nonterminal_action(gs, pidx, safe))
    }
}
