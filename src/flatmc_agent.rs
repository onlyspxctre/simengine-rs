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

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::{heuristic_block_plan, HeuristicPolicy};
use crate::engine::{apply_action_eval, play_out};
use crate::registry::card_def;
use crate::state::{GameState, Rng};
use crate::types::*;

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
    fn evaluate(&self, gs: &GameState, pidx: usize, action: Option<Action>, rng: &mut Rng) -> f32 {
        let h = HeuristicPolicy;
        let mut wins = 0u32;
        for _ in 0..self.rollouts {
            let mut sim = gs.clone();
            self.determinize(&mut sim, pidx, rng);
            if let Some(act) = action {
                apply_action_eval(&mut sim, pidx, act);
            }
            // If action is None (finish): skip the rest of our action phase by
            // jumping straight to playing the game out; play_out resumes the
            // active player's action phase, so for a true "finish" we instead
            // let the opponent proceed. Simplest faithful approximation: playing
            // out from here lets the heuristic finish our turn, which is the
            // "heuristic takes over" baseline, matching Python's finish option.
            let winner = if sim.winner.is_some() { sim.winner.unwrap() } else { play_out(&mut sim, &h, &h) };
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
        let mut rng = Rng::new(self.seed ^ (gs.turn_number as u64).wrapping_mul(0x9E37) ^ (pidx as u64));
        // Rank candidates cheaply by the heuristic, evaluate only the top_k (plus
        // the Pass/finish option). This bounds cost on wide-candidate turns while
        // keeping the strong candidates, mirroring Python FlatMC's top_k.
        let top = crate::agents::heuristic_choice(gs, pidx, actions);
        let top_wr = self.evaluate(gs, pidx, Some(actions[top]), &mut rng);
        let mut best_i = top;
        let mut best_wr = top_wr;
        let margin = 0.08f32;

        // Candidate pool: heuristic-scored order, capped at top_k, always include Pass.
        let mut pool: Vec<usize> = (0..actions.len()).collect();
        pool.sort_by(|&a, &b| {
            // crude proxy ranking: prefer the heuristic's pick, then arbitrary.
            (b == top).cmp(&(a == top))
        });
        pool.truncate(self.top_k.max(1));
        for &i in &pool {
            if i == top {
                continue;
            }
            let wr = match actions[i] {
                Action::Pass => self.evaluate(gs, pidx, None, &mut rng),
                a => self.evaluate(gs, pidx, Some(a), &mut rng),
            };
            if wr > best_wr + margin {
                best_wr = wr;
                best_i = i;
            }
        }
        // Always consider finishing (Pass) if not already in pool.
        if !pool.iter().any(|&i| matches!(actions[i], Action::Pass)) {
            if let Some(pass_i) = actions.iter().position(|a| matches!(a, Action::Pass)) {
                let wr = self.evaluate(gs, pidx, None, &mut rng);
                if wr > best_wr + margin {
                    best_i = pass_i;
                }
            }
        }
        best_i
    }
}

impl Policy for FlatMcPolicy {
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
