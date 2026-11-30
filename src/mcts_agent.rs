//! Determinized MCTS agent (ISMCTS-lite).
//!
//! Per decision: run `iterations` of [determinize -> UCT select -> expand ->
//! heuristic rollout to terminal -> backprop]. Determinization samples the
//! hidden information (acting player's own deck order + opponent's hidden hand
//! and deck) each iteration, so the search handles imperfect information the way
//! the FlatMC agent did, but with a UCT tree instead of flat sampling.
//!
//! Rollouts use the HeuristicPolicy (fast, decent default) exactly as a Monte
//! Carlo rollout policy. Rust's ~3 us heuristic playout makes this affordable.
//!
//! This is a stronger pilot than the greedy agents and, crucially, it evaluates
//! lines by SIMULATING TO OUTCOMES rather than trusting a static eval, so it
//! won't be fooled by board-stall states the way the linear agent may be. That
//! makes it a useful (if engine-bound) probe of whether a deck is genuinely
//! favored vs merely exploiting an eval.

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::{heuristic_block_plan, HeuristicPolicy};
use crate::engine::{apply_action_eval, legal_actions, play_out};
use crate::registry::card_def;
use crate::state::{GameState, Rng};
use crate::types::*;

pub struct MctsPolicy {
    pub iterations: u32,
    pub c_uct: f32,
    pub seed: u64,
}

impl Default for MctsPolicy {
    fn default() -> Self {
        MctsPolicy { iterations: 400, c_uct: 1.4, seed: 0x1234_5678 }
    }
}

struct Node {
    visits: f32,
    wins: f32,          // from the ROOT player's perspective
    action: Action,     // action that led here from parent
    children: Vec<usize>,
    expanded: bool,
    untried: Vec<Action>,
}

impl MctsPolicy {
    /// Determinize hidden info on a clone from `root`'s perspective: shuffle the
    /// opponent's hand back into their deck and redraw, and shuffle both decks.
    fn determinize(&self, gs: &mut GameState, root: usize, rng: &mut Rng) {
        let opp = 1 - root;
        // opponent hidden hand -> shuffle into their deck, redraw same count
        let hand_n = gs.players[opp].hand.len();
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
        let _ = hand_n;
        // shuffle own deck (we don't know our own future draw order either)
        let my_deck = &mut gs.players[root].main_deck;
        rng.shuffle(my_deck);
    }

    fn choose_nonterminal_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let mut rng = Rng::new(self.seed ^ (gs.turn_number as u64).wrapping_mul(0x9E37) ^ (pidx as u64));
        let h = HeuristicPolicy;

        // Tree stored in a flat arena; root = 0.
        let mut nodes: Vec<Node> = Vec::with_capacity(self.iterations as usize + 8);
        nodes.push(Node {
            visits: 0.0,
            wins: 0.0,
            action: Action::Pass,
            children: Vec::new(),
            expanded: true,
            untried: actions.to_vec(),
        });

        for _ in 0..self.iterations {
            // Fresh determinized world for this iteration.
            let mut sim = gs.clone();
            self.determinize(&mut sim, pidx, &mut rng);

            // --- Selection: descend fully-expanded nodes by UCT ---
            let mut path: Vec<usize> = vec![0];
            let mut cur = 0usize;
            loop {
                if !nodes[cur].untried.is_empty() || nodes[cur].children.is_empty() {
                    break;
                }
                // pick child with best UCT
                let parent_visits = nodes[cur].visits.max(1.0);
                let mut best = nodes[cur].children[0];
                let mut best_score = f32::NEG_INFINITY;
                for &ci in &nodes[cur].children {
                    let n = &nodes[ci];
                    let exploit = if n.visits > 0.0 { n.wins / n.visits } else { 0.0 };
                    let explore = self.c_uct * (parent_visits.ln() / n.visits.max(1.0)).sqrt();
                    let s = exploit + explore;
                    if s > best_score {
                        best_score = s;
                        best = ci;
                    }
                }
                // apply that action to sim
                apply_action_eval(&mut sim, pidx, nodes[best].action);
                path.push(best);
                cur = best;
                if sim.winner.is_some() {
                    break;
                }
            }

            // --- Expansion: try one untried action at `cur` ---
            if sim.winner.is_none() && !nodes[cur].untried.is_empty() {
                let idx = (rng.below(nodes[cur].untried.len())) as usize;
                let act = nodes[cur].untried.remove(idx);
                apply_action_eval(&mut sim, pidx, act);
                let child = nodes.len();
                nodes.push(Node {
                    visits: 0.0,
                    wins: 0.0,
                    action: act,
                    children: Vec::new(),
                    expanded: false,
                    untried: Vec::new(),
                });
                nodes[cur].children.push(child);
                path.push(child);
                cur = child;
            }

            // --- Rollout: finish the game with the heuristic policy ---
            let winner = if let Some(w) = sim.winner {
                w
            } else {
                play_out(&mut sim, &h, &h)
            };

            // --- Backprop: win = root player (pidx) won ---
            let reward = if winner == pidx { 1.0 } else { 0.0 };
            for &ni in &path {
                nodes[ni].visits += 1.0;
                nodes[ni].wins += reward;
            }
        }

        // Pick the root child with the most visits; map back to actions index.
        let mut best_action = Action::Pass;
        let mut best_visits = -1.0f32;
        for &ci in &nodes[0].children {
            if nodes[ci].visits > best_visits {
                best_visits = nodes[ci].visits;
                best_action = nodes[ci].action;
            }
        }
        actions.iter().position(|a| *a == best_action).unwrap_or(0)
    }
}

impl Policy for MctsPolicy {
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

#[allow(dead_code)]
fn _unused(gs: &GameState, pidx: usize) {
    let _ = legal_actions(gs, pidx);
}
