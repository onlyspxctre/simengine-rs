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
//! The default agent rolls out to terminal. The Linear variant shortlists with
//! Linear's tactical scorer (including mana setup), rolls out with Linear, and
//! scores unfinished six-turn playouts with its position evaluator.

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::{action_value, heuristic_block_plan, HeuristicPolicy};
use crate::engine::{apply_action_eval, play_out, play_out_after_pass, play_out_after_pass_until, play_out_until, MAX_TURNS};
use crate::linear_agent::{is_dominated_play, score_with, tactical_score_with, LinearPolicy};
use crate::nnue_agent::{nnue_eval, nnue_value, NnuePolicy};
use crate::registry::card_def;
use crate::state::{GameState, Rng};
use crate::types::*;

/// Horizon (in turns from root) for Linear-leaf rollouts in `FastFlatMC-lin`.
const LINEAR_ROLLOUT_HORIZON: i32 = 6;

#[inline]
pub(crate) fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

pub struct FastFlatMcPolicy {
    pub rollouts: u32,
    pub top_k: usize,
    pub margin: f32,
    pub linear_rollout: bool, // use LinearPolicy (vs HeuristicPolicy) for playouts
    pub nnue_rollout: bool,   // use NnuePolicy for shortlist, playouts, and val_head leaf eval
    pub nnue_shortlist: bool, // use NnuePolicy for root shortlist (paired with linear_rollout)
    pub nnue_weights: Option<std::sync::Arc<crate::nnue_weights::NnueWeights>>,
    pub seed: u64,
}

impl Default for FastFlatMcPolicy {
    fn default() -> Self {
        // Python FlatMCAgent defaults.
        FastFlatMcPolicy {
            rollouts: 12,
            top_k: 3,
            margin: 0.08,
            linear_rollout: false,
            nnue_rollout: false,
            nnue_shortlist: false,
            nnue_weights: None,
            seed: 0xFA57_11C0,
        }
    }
}

/// Redraw opponent hidden non-token hand cards and shuffle own library for
/// single-observer determinized search from `root`'s perspective.
pub(crate) fn determinize_world(gs: &mut GameState, root: usize, rng: &mut Rng) {
    let opp = 1 - root;
    let opp_hand = &mut gs.players[opp].hand;
    let opp_deck = &mut gs.players[opp].main_deck;
    let hand_len_before = opp_hand.len();
    // Preserve the input to the shuffle and the front-of-deck draw order.
    // Reordering either changes the hidden worlds for an existing seed.
    opp_hand.retain(|c| {
        if card_def(c.id).is_token {
            true
        } else {
            opp_deck.push(c.clone());
            false
        }
    });
    let redraw = hand_len_before - opp_hand.len();
    rng.shuffle(opp_deck);
    opp_hand.extend(opp_deck.drain(..redraw));
    rng.shuffle(&mut gs.players[root].main_deck);
}

impl FastFlatMcPolicy {
    fn determinize(&self, gs: &mut GameState, root: usize, rng: &mut Rng) {
        determinize_world(gs, root, rng);
    }

    fn build_worlds(&self, gs: &GameState, pidx: usize, base_seed: u64) -> Vec<GameState> {
        let mut rng = Rng::new(base_seed);
        let mut worlds = Vec::with_capacity(self.rollouts as usize);
        for _ in 0..self.rollouts {
            let mut w = gs.clone();
            self.determinize(&mut w, pidx, &mut rng);
            worlds.push(w);
        }
        worlds
    }

    #[inline]
    fn use_eval_rollout(&self) -> bool {
        self.linear_rollout || self.nnue_rollout
    }

    #[inline]
    fn rollout_value_with<P: Policy, F: Fn(&GameState, usize) -> f32>(
        &self,
        sim: &mut GameState,
        pidx: usize,
        action: Option<Action>,
        rollout_policy: &P,
        leaf_fn: &F,
    ) -> f32 {
        if self.use_eval_rollout() {
            let limit = (sim.turn_number + LINEAR_ROLLOUT_HORIZON).min(MAX_TURNS);
            let winner = if let Some(act) = action {
                apply_action_eval(sim, pidx, act);
                if let Some(w) = sim.winner {
                    Some(w)
                } else {
                    play_out_until(sim, rollout_policy, rollout_policy, limit)
                }
            } else {
                play_out_after_pass_until(sim, pidx, rollout_policy, rollout_policy, limit)
            };
            match winner {
                Some(w) => if w == pidx { 1.0 } else { 0.0 },
                // Squash the position score onto the same scale as a win/loss;
                // this is a leaf value, not a calibrated win probability.
                None => sigmoid(leaf_fn(sim, pidx)),
            }
        } else {
            let winner = if let Some(act) = action {
                apply_action_eval(sim, pidx, act);
                if let Some(w) = sim.winner {
                    w
                } else {
                    play_out(sim, rollout_policy, rollout_policy)
                }
            } else {
                play_out_after_pass(sim, pidx, rollout_policy, rollout_policy)
            };
            if winner == pidx { 1.0 } else { 0.0 }
        }
    }

    #[cfg(test)]
    fn rollout_value(
        &self,
        sim: &mut GameState,
        pidx: usize,
        action: Option<Action>,
        h: &HeuristicPolicy,
        lin: &LinearPolicy,
    ) -> f32 {
        if self.linear_rollout {
            self.rollout_value_with(sim, pidx, action, lin, &|s, p| score_with(&lin.weights, s, p))
        } else {
            self.rollout_value_with(sim, pidx, action, h, &|_, _| 0.0)
        }
    }

    fn evaluate_worlds<P: Policy, F: Fn(&GameState, usize) -> f32>(
        &self,
        worlds: &[GameState],
        pidx: usize,
        action: Option<Action>,
        cutoff: Option<f32>,
        rollout_policy: &P,
        leaf_fn: &F,
    ) -> f32 {
        let total = worlds.len();
        let total_f = total as f32;
        let mut sum_v = 0.0f32;
        let mut sim_buf: Option<GameState> = None;
        let eval_mode = self.use_eval_rollout();
        for (w, world) in worlds.iter().enumerate() {
            if let Some(thresh) = cutoff {
                let remaining = total - w;
                let max_sum = if eval_mode {
                    // Fractional leaves must use the same rounding as the actual
                    // sequential sum to give a strict upper bound.
                    (0..remaining).fold(sum_v, |acc, _| acc + 1.0)
                } else {
                    sum_v + remaining as f32
                };
                if max_sum / total_f <= thresh {
                    return -1.0;
                }
            }
            let sim = match sim_buf.as_mut() {
                Some(s) => {
                    s.copy_from(world);
                    s
                }
                None => sim_buf.insert(world.clone()),
            };
            sum_v += self.rollout_value_with(sim, pidx, action, rollout_policy, leaf_fn);
        }
        sum_v / total_f
    }

    fn shortlist_with<F: Fn(&GameState, usize) -> f32>(
        &self,
        gs: &GameState,
        pidx: usize,
        actions: &[Action],
        eval_fn: &F,
    ) -> Vec<(usize, f32)> {
        let eval_mode = self.use_eval_rollout();
        let mut scored: Vec<(usize, f32)> = actions
            .iter()
            .enumerate()
            .filter(|(_, a)| !matches!(a, Action::Pass) && !is_dominated_play(gs, pidx, **a))
            .map(|(i, a)| {
                let v = if eval_mode {
                    let mut sim = gs.clone();
                    apply_action_eval(&mut sim, pidx, *a);
                    tactical_score_with(eval_fn, gs, pidx, *a, &mut sim)
                } else {
                    action_value(gs, pidx, a)
                };
                (i, v)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(self.top_k.max(1));
        scored
    }

    #[cfg(test)]
    fn shortlist(
        &self,
        gs: &GameState,
        pidx: usize,
        actions: &[Action],
        lin: &LinearPolicy,
    ) -> Vec<(usize, f32)> {
        self.shortlist_with(gs, pidx, actions, &|s, p| score_with(&lin.weights, s, p))
    }

    fn eval_shortlist<P: Policy, F: Fn(&GameState, usize) -> f32>(
        &self,
        gs: &GameState,
        pidx: usize,
        actions: &[Action],
        scored: &[(usize, f32)],
        base_score: f32,
        rollout_policy: &P,
        leaf_fn: &F,
    ) -> usize {
        if scored.is_empty() {
            return 0;
        }
        let base_seed = self.seed
            ^ (gs.turn_number as u64).wrapping_mul(0x9E37)
            ^ ((pidx as u64) << 16)
            ^ (gs.players[pidx].available_total_mana() as u64).wrapping_mul(0x517C_C1B7);

        let worlds = self.build_worlds(gs, pidx, base_seed);
        let pass_i = actions.iter().position(|a| matches!(a, Action::Pass));

        // If baseline policy prefers Pass, make Pass the baseline.
        if scored[0].1 <= base_score {
            if let Some(pi) = pass_i {
                let mut best_i = pi;
                let mut best_wr = self.evaluate_worlds(&worlds, pidx, None, None, rollout_policy, leaf_fn);
                if best_wr + self.margin >= 1.0 {
                    return best_i;
                }
                for &(i, _) in scored {
                    let wr = self.evaluate_worlds(&worlds, pidx, Some(actions[i]), Some(best_wr + self.margin), rollout_policy, leaf_fn);
                    if wr > best_wr + self.margin {
                        best_wr = wr;
                        best_i = i;
                        if best_wr + self.margin >= 1.0 {
                            break;
                        }
                    }
                }
                return best_i;
            }
        }

        let top_i = scored[0].0;
        let mut best_i = top_i;
        let mut best_wr = self.evaluate_worlds(&worlds, pidx, Some(actions[top_i]), None, rollout_policy, leaf_fn);
        if best_wr + self.margin >= 1.0 {
            return best_i;
        }

        for &(i, _) in scored.iter().skip(1) {
            let wr = self.evaluate_worlds(&worlds, pidx, Some(actions[i]), Some(best_wr + self.margin), rollout_policy, leaf_fn);
            if wr > best_wr + self.margin {
                best_wr = wr;
                best_i = i;
                if best_wr + self.margin >= 1.0 {
                    break;
                }
            }
        }
        if let Some(pi) = pass_i {
            let wr = self.evaluate_worlds(&worlds, pidx, None, Some(best_wr + self.margin), rollout_policy, leaf_fn);
            if wr > best_wr + self.margin {
                best_i = pi;
            }
        }
        best_i
    }

    fn choose_eval_action<P: Policy, S: Fn(&GameState, usize) -> f32, L: Fn(&GameState, usize) -> f32>(
        &self,
        gs: &GameState,
        pidx: usize,
        actions: &[Action],
        rollout_policy: &P,
        shortlist_fn: &S,
        leaf_fn: &L,
    ) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let mut safe_count = 0usize;
        let mut first_safe = 0usize;
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(actions.len());
        let mut sim_buf: Option<GameState> = None;
        for (i, &act) in actions.iter().enumerate() {
            if act == Action::Pass {
                if safe_count == 0 {
                    first_safe = i;
                }
                safe_count += 1;
                continue;
            }
            let sim = match sim_buf.as_mut() {
                Some(s) => {
                    s.copy_from(gs);
                    s
                }
                None => sim_buf.insert(gs.clone()),
            };
            apply_action_eval(sim, pidx, act);
            match sim.winner {
                Some(winner) if winner == pidx => return i,
                Some(_) => continue,
                None => {}
            }
            if safe_count == 0 {
                first_safe = i;
            }
            safe_count += 1;
            if !is_dominated_play(gs, pidx, act) {
                let v = tactical_score_with(shortlist_fn, gs, pidx, act, sim);
                scored.push((i, v));
            }
        }
        if safe_count <= 1 || scored.is_empty() {
            return first_safe;
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(self.top_k.max(1));
        let base_score = shortlist_fn(gs, pidx);
        self.eval_shortlist(gs, pidx, actions, &scored, base_score, rollout_policy, leaf_fn)
    }

    fn choose_nonterminal_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let h = HeuristicPolicy;
        let scored = self.shortlist_with(gs, pidx, actions, &|_, _| 0.0);
        self.eval_shortlist(gs, pidx, actions, &scored, 0.01, &h, &|_, _| 0.0)
    }
}

impl Policy for FastFlatMcPolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        let mk_nnue = || match &self.nnue_weights {
            Some(w) => NnuePolicy::from_arc(std::sync::Arc::clone(w)),
            None => NnuePolicy::default(),
        };
        if self.nnue_rollout {
            let n = mk_nnue();
            self.choose_eval_action(gs, pidx, actions, &n, &|s, p| nnue_eval(&n.weights, s, p), &|s, p| nnue_value(&n.weights, s, p))
        } else if self.linear_rollout {
            let lin = LinearPolicy::default();
            if self.nnue_shortlist {
                let n = mk_nnue();
                self.choose_eval_action(gs, pidx, actions, &lin, &|s, p| nnue_eval(&n.weights, s, p), &|s, p| score_with(&lin.weights, s, p))
            } else {
                self.choose_eval_action(gs, pidx, actions, &lin, &|s, p| score_with(&lin.weights, s, p), &|s, p| score_with(&lin.weights, s, p))
            }
        } else {
            crate::agents::with_terminal_guard(gs, pidx, actions, |safe| self.choose_nonterminal_action(gs, pidx, safe))
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::new_game;
    use crate::registry::id_by_name;
    use crate::state::{CardInst, Flags};

    #[test]
    fn cached_worlds_preserve_reference_shuffle_and_draw_order() {
        let goblin = id_by_name("Greedy Goblin").unwrap();
        let crystal = id_by_name("Prismatic Crystal").unwrap();
        let mut gs = new_game(&[(goblin, 10)], Faction::Legion, &[(goblin, 10)], Faction::Arcadia, Flags::default(), 42);
        for root in 0..=1 {
            let opp = 1 - root;
            gs.draw_card(opp);
            let uid = gs.new_uid();
            gs.players[opp].hand.push(CardInst { uid, id: crystal, owner: opp, wither_penalty: 0 });
            gs.draw_card(opp);
            gs.draw_card(opp);

            let policy = FastFlatMcPolicy::default();
            let mut rng = Rng::new(17);
            let uids = |cards: &[CardInst]| cards.iter().map(|c| c.uid).collect::<Vec<_>>();
            for world in policy.build_worlds(&gs, root, 17) {
                let mut reference = gs.clone();
                let mut hand: Vec<_> = gs.players[opp].hand.iter().filter(|c| c.id == crystal).cloned().collect();
                let deck = &mut reference.players[opp].main_deck;
                deck.extend(gs.players[opp].hand.iter().filter(|c| c.id != crystal).cloned());
                let redraw = gs.players[opp].hand.len() - hand.len();
                rng.shuffle(deck);
                for _ in 0..redraw {
                    hand.push(deck.remove(0));
                }
                rng.shuffle(&mut reference.players[root].main_deck);
                assert_eq!(uids(&world.players[opp].hand), uids(&hand));
                for seat in 0..=1 {
                    assert_eq!(uids(&world.players[seat].main_deck), uids(&reference.players[seat].main_deck));
                }
            }
        }
    }

    #[test]
    fn linear_shortlist_credits_crystal_for_the_cast_it_unlocks() {
        use crate::engine::legal_actions;
        let beta = id_by_name("Beta Defender").unwrap();
        let mut gs = new_game(&[(beta, 20)], Faction::Arcadia, &[(beta, 20)], Faction::Arcadia, Flags::default(), 42);
        gs.players[0].sources_total = 1;
        let uid = gs.new_uid();
        let crystal = id_by_name("Prismatic Crystal").unwrap();
        gs.players[0].hand.push(CardInst { uid, id: crystal, owner: 0, wither_penalty: 0 });
        gs.draw_card(0);
        let actions = legal_actions(&gs, 0);
        assert_eq!(actions, [Action::Pass, Action::play(0)]);
        let lin = LinearPolicy::default();
        let base = score_with(&lin.weights, &gs, 0);
        let mut after = gs.clone();
        apply_action_eval(&mut after, 0, actions[1]);
        assert!(score_with(&lin.weights, &after, 0) < base);

        let fast_lin = FastFlatMcPolicy { linear_rollout: true, top_k: 1, ..Default::default() };
        let shortlisted = fast_lin.shortlist(&gs, 0, &actions, &lin);
        assert_eq!(shortlisted[0].0, 1);
        assert!(shortlisted[0].1 > base);
        assert_eq!(FastFlatMcPolicy::default().shortlist(&gs, 0, &actions, &lin), vec![(1, action_value(&gs, 0, &actions[1]))]);
    }

    #[test]
    fn linear_rollout_scores_a_live_horizon_and_keeps_terminal_results_exact() {
        let goblin = id_by_name("Greedy Goblin").unwrap();
        let mut gs = new_game(&[(goblin, 20)], Faction::Legion, &[(goblin, 20)], Faction::Arcadia, Flags::default(), 42);
        let policy = FastFlatMcPolicy { linear_rollout: true, ..Default::default() };
        let lin = LinearPolicy::default();
        let value = policy.rollout_value(&mut gs, 0, None, &HeuristicPolicy, &lin);
        assert_eq!(gs.turn_number, LINEAR_ROLLOUT_HORIZON);
        assert_eq!(gs.winner, None);
        assert_eq!(value, sigmoid(score_with(&lin.weights, &gs, 0)));
        for winner in 0..=1 {
            gs.winner = Some(winner);
            let expected = if winner == 0 { 1.0 } else { 0.0 };
            assert_eq!(policy.rollout_value(&mut gs, 0, None, &HeuristicPolicy, &lin), expected);
        }
    }
}
