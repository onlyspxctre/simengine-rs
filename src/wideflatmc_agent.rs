//! WideFlatMC: FlatMC that considers EVERY legal play, made affordable with
//! successive halving.
//!
//! The weakness of FastFlatMc is that it only evaluates the heuristic's top_k
//! candidates, so the best move can be outside its menu and it mostly defers to
//! the heuristic. WideFlatMC removes that ceiling: it screens ALL legal actions
//! (plus Pass) at a small rollout budget, keeps the top fraction, re-evaluates
//! survivors at a larger budget, and repeats. This spends deep rollouts only on
//! contenders while never excluding a legal play up front, so it can find moves
//! the heuristic would never propose, which is what makes it a genuinely strong
//! (not merely independent) referee.
//!
//! It also uses a small override margin (it trusts its own deep estimates rather
//! than deferring to the heuristic), since the final rung has enough rollouts to
//! be low-noise.

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::{heuristic_block_plan, HeuristicPolicy};
use crate::engine::{apply_action_eval, play_out};
use crate::registry::card_def;
use crate::state::{GameState, Rng};
use crate::types::*;

pub struct WideFlatMcPolicy {
    /// Successive-halving rungs: (rollouts, keep_count). All candidates run at
    /// rung 0; the top keep_count advance to rung 1 with more rollouts; etc.
    pub rungs: Vec<(u32, usize)>,
    pub linear_rollout: bool,
    pub seed: u64,
}

impl Default for WideFlatMcPolicy {
    fn default() -> Self {
        // screen everything at 6 rollouts, keep best 6 -> 16 rollouts, keep best 3 -> 40.
        WideFlatMcPolicy {
            rungs: vec![(6, 6), (16, 3), (40, 1)],
            linear_rollout: false,
            seed: 0x1DE_F1A7,
        }
    }
}

impl WideFlatMcPolicy {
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

    fn evaluate(&self, gs: &GameState, pidx: usize, action: Action, rollouts: u32, rng: &mut Rng) -> f32 {
        let h = HeuristicPolicy;
        let lin = crate::linear_agent::LinearPolicy::default();
        let mut wins = 0u32;
        for _ in 0..rollouts {
            let mut sim = gs.clone();
            self.determinize(&mut sim, pidx, rng);
            if !matches!(action, Action::Pass) {
                apply_action_eval(&mut sim, pidx, action);
            }
            let winner = if sim.winner.is_some() {
                sim.winner.unwrap()
            } else if self.linear_rollout {
                play_out(&mut sim, &lin, &lin)
            } else {
                play_out(&mut sim, &h, &h)
            };
            if winner == pidx {
                wins += 1;
            }
        }
        wins as f32 / rollouts as f32
    }

    fn choose_nonterminal_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let mut rng = Rng::new(self.seed ^ (gs.turn_number as u64).wrapping_mul(0x9E37) ^ (pidx as u64));
        // Compare against the heuristic's best vetted move at the deepest rung.
        let top = crate::agents::heuristic_choice(gs, pidx, actions);

        // Candidate pool = ALL legal actions; screen via successive halving.
        let mut pool: Vec<usize> = (0..actions.len()).collect();
        let mut scores: Vec<(usize, f32)> = Vec::new();
        for (ri, &(rollouts, keep)) in self.rungs.iter().enumerate() {
            scores = pool
                .iter()
                .map(|&i| (i, self.evaluate(gs, pidx, actions[i], rollouts, &mut rng)))
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            if ri + 1 < self.rungs.len() {
                // Always keep the heuristic's top pick in the running so we have a
                // fair baseline to compare against at the final rung.
                let k = keep.min(scores.len()).max(1);
                let mut next: Vec<usize> = scores.iter().take(k).map(|&(i, _)| i).collect();
                if !next.contains(&top) {
                    next.push(top);
                }
                pool = next;
            }
        }
        // Deep-rung win rate of the heuristic's pick (baseline).
        let margin = 0.06f32;
        let top_wr = scores.iter().find(|&&(i, _)| i == top).map(|&(_, s)| s)
            .unwrap_or_else(|| self.evaluate(gs, pidx, actions[top], self.rungs.last().unwrap().0, &mut rng));
        // Best candidate only wins if it beats the baseline by the margin.
        if let Some(&(bi, bwr)) = scores.first() {
            if bi != top && bwr > top_wr + margin {
                return bi;
            }
        }
        top
    }
}

impl Policy for WideFlatMcPolicy {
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
