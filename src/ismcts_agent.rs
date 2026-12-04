//! Information Set MCTS (`IsmctsPolicy`, agents 9 and 10).
//!
//! Combines single-observer ISMCTS across determinized hidden worlds with
//! AlphaZero-style PUCT selection and zero rollouts, parameterized over either
//! dual-head NNUE (`9`, `ISMCTS-NNUE`) or CardNet (`10`, `ISMCTS-CardNet`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::action::{Action, AttackerInfo, ExileCost, Policy};
use crate::agents::{
    heuristic_block_plan, heuristic_cast_dispell, heuristic_combat_play, heuristic_discards,
    heuristic_mulligan, heuristic_outrider_pay, heuristic_predict, heuristic_predict_opponent,
    heuristic_respond_to_stack, heuristic_sand_monster, heuristic_scavenger_mode,
    heuristic_sentinel_target, with_terminal_guard,
};
use crate::engine::{apply_action_eval, legal_actions_into, step_tree_action};
use crate::fastflatmc_agent::{determinize_world, sigmoid};
use crate::linear_agent::{is_dominated_play, tactical_score_with};
use crate::neural_agent::NeuralWeights;
use crate::nn_obs::{encode_actions, encode_state};
use crate::nnue_agent::{nnue_eval, nnue_value, NnueRef};
use crate::nnue_weights::{NnueWeights, DEFAULT_NNUE};
use crate::state::{GameState, Rng};
use crate::types::CardId;

const DEFAULT_WORLDS: usize = 16;
const DEFAULT_SIMS_PER_WORLD: usize = 14;
const CARDNET_WORLDS: usize = 8;
const CARDNET_SIMS_PER_WORLD: usize = 10;
const DEFAULT_C_PUCT: f32 = 1.25;
const DEFAULT_PRIOR_TEMP: f32 = 1.0;
const DEFAULT_MAX_DEPTH: u8 = 8;

/// Evaluator backend for `IsmctsPolicy`.
#[derive(Clone)]
pub enum IsmctsModel {
    Nnue(NnueRef),
    CardNet(Arc<NeuralWeights>),
}

/// Order-invariant edge identifier across determinized shuffles of hidden hands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeKey {
    Pass,
    PlayCard {
        card: Option<CardId>,
        target_uid: u32,
        target_pidx: i32,
        target_kind: u8,
        mode: u8,
        alt_mode: u8,
        exile: Option<ExileCost>,
    },
    PlayExile {
        card: Option<CardId>,
        target_uid: u32,
        target_pidx: i32,
        target_kind: u8,
        mode: u8,
        alt_mode: u8,
        exile: Option<ExileCost>,
    },
    PlayGraveyard {
        card: Option<CardId>,
    },
    PlayShackling {
        card: Option<CardId>,
        targets: [u32; 3],
    },
    Attack {
        attacker_set: u32,
    },
    HeroAttackPatron {
        target_uid: u32,
    },
    ActivateAbility {
        patron_uid: u32,
    },
}

#[inline]
fn edge_key(gs: &GameState, pidx: usize, act: Action) -> EdgeKey {
    let p = &gs.players[pidx];
    match act {
        Action::Pass => EdgeKey::Pass,
        Action::PlayCard {
            hand_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => EdgeKey::PlayCard {
            card: p.hand.get(hand_idx).map(|c| c.id),
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        },
        Action::PlayExile {
            exile_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => EdgeKey::PlayExile {
            card: p.playable_exile.get(exile_idx).map(|(c, _)| c.id),
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        },
        Action::PlayGraveyard { gy_idx } => EdgeKey::PlayGraveyard {
            card: p.graveyard.get(gy_idx).map(|c| c.id),
        },
        Action::PlayShackling { hand_idx, targets } => EdgeKey::PlayShackling {
            card: p.hand.get(hand_idx).map(|c| c.id),
            targets,
        },
        Action::Attack { attacker_set } => EdgeKey::Attack { attacker_set },
        Action::HeroAttackPatron { target_uid } => EdgeKey::HeroAttackPatron { target_uid },
        Action::ActivateAbility { patron_uid } => EdgeKey::ActivateAbility { patron_uid },
    }
}

struct Edge {
    key: EdgeKey,
    logit: f32,
    visits: u32,
    avail: u32,
    /// Sum of backed-up outcome estimates in `[0.0, 1.0]` from `root_pidx`'s perspective.
    value_sum: f32,
    child: Option<usize>,
}

struct Node {
    edges: Vec<Edge>,
}

/// Evaluate an unvisited/horizon leaf state from `root_pidx`'s perspective in `[0.0, 1.0]`.
#[inline]
fn evaluate_leaf_root(model: &IsmctsModel, gs: &GameState, root_pidx: usize) -> f32 {
    if let Some(w) = gs.winner {
        return if w == root_pidx { 1.0 } else { 0.0 };
    }
    let active = gs.active_player;
    let v_active = match model {
        IsmctsModel::Nnue(w) => sigmoid(nnue_value(w, gs, active)),
        IsmctsModel::CardNet(w) => {
            let s_obs = encode_state(gs, active);
            let (_, val) = w.forward_state(&s_obs);
            // CardNet value head predicts return in [-1, +1]; map to win probability [0, 1].
            (0.5 + 0.5 * val).clamp(0.0, 1.0)
        }
    };
    if active == root_pidx {
        v_active
    } else {
        1.0 - v_active
    }
}

/// Compute unnormalized policy-prior logit for `(gs, pidx, act)` under NNUE,
/// including 2-ply mana-setup lookahead for Crystal / mana dork activations.
fn nnue_action_logit(
    weights: &NnueWeights,
    gs: &GameState,
    pidx: usize,
    act: Action,
    base_eval: f32,
    probe_buf: &mut Option<GameState>,
) -> f32 {
    if act == Action::Pass {
        return base_eval;
    }
    let sim = match probe_buf.as_mut() {
        Some(s) => {
            s.copy_from(gs);
            s
        }
        None => probe_buf.insert(gs.clone()),
    };
    apply_action_eval(sim, pidx, act);
    match sim.winner {
        Some(w) if w == pidx => 30.0,
        Some(_) => -30.0,
        None => {
            if is_dominated_play(gs, pidx, act) {
                nnue_eval(weights, sim, pidx) - 6.0
            } else {
                let v = tactical_score_with(&|s, p| nnue_eval(weights, s, p), gs, pidx, act, sim);
                if v.is_infinite() {
                    if v.is_sign_positive() { 30.0 } else { -30.0 }
                } else {
                    v
                }
            }
        }
    }
}

/// Compute policy logits for `actions` using `model` in a single pass per node.
fn score_actions_logits(
    model: &IsmctsModel,
    gs: &GameState,
    pidx: usize,
    actions: &[Action],
    probe_buf: &mut Option<GameState>,
    out: &mut Vec<f32>,
) {
    out.clear();
    if actions.is_empty() {
        return;
    }
    if actions.len() == 1 {
        out.push(0.0);
        return;
    }
    match model {
        IsmctsModel::Nnue(w) => {
            let base = nnue_eval(w, gs, pidx);
            for &act in actions {
                out.push(nnue_action_logit(w, gs, pidx, act, base, probe_buf));
            }
        }
        IsmctsModel::CardNet(w) => {
            let s_obs = encode_state(gs, pidx);
            let (s_vec, _) = w.forward_state(&s_obs);
            let a_obs = encode_actions(gs, pidx, actions);
            for (i, ao) in a_obs.iter().enumerate() {
                let mut l = w.score_action(&s_vec, ao);
                if actions[i] != Action::Pass && is_dominated_play(gs, pidx, actions[i]) {
                    l -= 6.0;
                }
                out.push(l);
            }
        }
    }
}

/// Compute temperature-scaled softmax priors over `logits`, returning total legal visits.
fn normalize_priors(logits: &[f32], temp: f32, out: &mut Vec<f32>) {
    out.clear();
    if logits.is_empty() {
        return;
    }
    let inv_t = 1.0 / temp.max(0.05);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &l in logits {
        let p = ((l - max_l) * inv_t).clamp(-20.0, 20.0).exp();
        out.push(p);
        sum += p;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 / logits.len() as f32 };
    for p in out.iter_mut() {
        *p = (*p * inv_sum).max(1e-4);
    }
}

/// Ensure all legal actions at an internal node have edges, and gather matching `(edge_idx, Action)`.
#[allow(clippy::too_many_arguments)]
fn gather_legal_edges(
    node: &mut Node,
    model: &IsmctsModel,
    gs: &GameState,
    pidx: usize,
    actions: &[Action],
    probe_buf: &mut Option<GameState>,
    missing_acts: &mut Vec<Action>,
    missing_logits: &mut Vec<f32>,
    matched: &mut Vec<(usize, Action)>,
) {
    matched.clear();
    missing_acts.clear();

    for &act in actions {
        let key = edge_key(gs, pidx, act);
        if let Some(pos) = node.edges.iter().position(|e| e.key == key) {
            if !matched.iter().any(|&(idx, _)| idx == pos) {
                matched.push((pos, act));
            }
        } else {
            missing_acts.push(act);
        }
    }
    if missing_acts.is_empty() {
        return;
    }

    score_actions_logits(model, gs, pidx, missing_acts, probe_buf, missing_logits);
    for (&act, &logit) in missing_acts.iter().zip(missing_logits.iter()) {
        let key = edge_key(gs, pidx, act);
        // Avoid adding duplicate EdgeKeys if `missing_acts` held identical hand copies.
        if let Some(pos) = node.edges.iter().position(|e| e.key == key) {
            if !matched.iter().any(|&(idx, _)| idx == pos) {
                matched.push((pos, act));
            }
            continue;
        }
        let pos = node.edges.len();
        node.edges.push(Edge {
            key,
            logit,
            visits: 0,
            avail: 0,
            value_sum: 0.0,
            child: None,
        });
        matched.push((pos, act));
    }
}

/// Pick the best edge using PUCT from `node_pidx`'s perspective over the legal `candidates` subset.
fn select_puct(
    edges: &mut [Edge],
    candidates: &[(usize, Action)],
    node_pidx: usize,
    root_pidx: usize,
    c_puct: f32,
    prior_temp: f32,
    logits_buf: &mut Vec<f32>,
    priors_buf: &mut Vec<f32>,
) -> (usize, Action) {
    debug_assert!(!candidates.is_empty());
    if candidates.len() == 1 {
        let (e_idx, act) = candidates[0];
        edges[e_idx].avail += 1;
        return (e_idx, act);
    }

    logits_buf.clear();
    let mut legal_visits = 0u32;
    let mut legal_val_sum = 0.0f32;
    for &(e_idx, _) in candidates {
        let e = &mut edges[e_idx];
        e.avail += 1;
        logits_buf.push(e.logit);
        legal_visits += e.visits;
        legal_val_sum += e.value_sum;
    }
    normalize_priors(logits_buf, prior_temp, priors_buf);

    let same_side = node_pidx == root_pidx;
    let fpu = if legal_visits > 0 {
        let avg_root = legal_val_sum / legal_visits as f32;
        let avg_me = if same_side { avg_root } else { 1.0 - avg_root };
        (avg_me - 0.10).clamp(0.10, 0.90)
    } else {
        0.5
    };
    let sqrt_n = (legal_visits.max(1) as f32).sqrt();

    let mut best_pos = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (k, &(e_idx, _)) in candidates.iter().enumerate() {
        let e = &edges[e_idx];
        let q = if e.visits == 0 {
            fpu
        } else {
            let root_q = e.value_sum / e.visits as f32;
            if same_side { root_q } else { 1.0 - root_q }
        };
        let u = c_puct * priors_buf[k] * sqrt_n / (1.0 + e.visits as f32);
        let score = q + u;
        if score > best_score {
            best_score = score;
            best_pos = k;
        }
    }
    candidates[best_pos]
}

/// Single-observer Information Set MCTS guided by dual-head NNUE or CardNet priors and leaf values.
pub struct IsmctsPolicy {
    pub model: IsmctsModel,
    pub worlds: usize,
    pub sims_per_world: usize,
    pub c_puct: f32,
    pub prior_temp: f32,
    pub max_depth: u8,
    pub seed: u64,
    counter: AtomicU64,
}

impl Default for IsmctsPolicy {
    fn default() -> Self {
        IsmctsPolicy {
            model: IsmctsModel::Nnue(NnueRef::Static(&DEFAULT_NNUE)),
            worlds: DEFAULT_WORLDS,
            sims_per_world: DEFAULT_SIMS_PER_WORLD,
            c_puct: DEFAULT_C_PUCT,
            prior_temp: DEFAULT_PRIOR_TEMP,
            max_depth: DEFAULT_MAX_DEPTH,
            seed: 1,
            counter: AtomicU64::new(0),
        }
    }
}

impl IsmctsPolicy {
    pub fn with_seed(seed: u64) -> Self {
        Self { seed, ..Self::default() }
    }

    pub fn with_nnue(weights: Arc<NnueWeights>, seed: u64) -> Self {
        Self {
            model: IsmctsModel::Nnue(NnueRef::Owned(weights)),
            seed,
            ..Self::default()
        }
    }

    pub fn with_cardnet(weights: Arc<NeuralWeights>, seed: u64) -> Self {
        Self {
            model: IsmctsModel::CardNet(weights),
            worlds: CARDNET_WORLDS,
            sims_per_world: CARDNET_SIMS_PER_WORLD,
            seed,
            ..Self::default()
        }
    }

    fn next_seed(&self, gs: &GameState, pidx: usize) -> u64 {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        self.seed
            ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gs.turn_number as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ ((pidx as u64) << 56)
    }

    /// Run grouped SO-ISMCTS over `safe_actions` (size >= 2) and return `(best_idx, root_visits)`.
    pub(crate) fn search_nonterminal_visits(
        &self,
        gs: &GameState,
        root_pidx: usize,
        safe_actions: &[Action],
    ) -> (usize, Vec<u32>) {
        if safe_actions.len() <= 1 {
            return (0, vec![1; safe_actions.len()]);
        }

        let mut probe_buf: Option<GameState> = None;
        let mut logits_buf = Vec::with_capacity(safe_actions.len().max(24));
        score_actions_logits(&self.model, gs, root_pidx, safe_actions, &mut probe_buf, &mut logits_buf);

        let mut root_edges = Vec::with_capacity(safe_actions.len());
        let mut root_candidates = Vec::with_capacity(safe_actions.len());
        for (i, (&act, &logit)) in safe_actions.iter().zip(logits_buf.iter()).enumerate() {
            root_edges.push(Edge {
                key: edge_key(gs, root_pidx, act),
                logit,
                visits: 0,
                avail: 0,
                value_sum: 0.0,
                child: None,
            });
            root_candidates.push((i, act));
        }

        let n_worlds = self.worlds.max(1);
        let n_sims = self.sims_per_world.max(1);
        let mut nodes = Vec::with_capacity(n_worlds * n_sims + 1);
        nodes.push(Node { edges: root_edges });

        let mut rng = Rng::new(self.next_seed(gs, root_pidx));
        let mut worlds_gs: Vec<GameState> = Vec::with_capacity(n_worlds);
        for _ in 0..n_worlds {
            let mut w = gs.clone();
            determinize_world(&mut w, root_pidx, &mut rng);
            worlds_gs.push(w);
        }
        let mut sim_gs = gs.clone();
        let mut actions_buf = Vec::with_capacity(24);
        let mut missing_acts = Vec::with_capacity(24);
        let mut missing_logits = Vec::with_capacity(24);
        let mut matched_buf = Vec::with_capacity(24);
        let mut priors_buf = Vec::with_capacity(24);
        let mut path: Vec<(usize, usize)> = Vec::with_capacity(self.max_depth as usize + 1);

        // Interleave simulation rounds across all determinized worlds so root and
        // internal nodes get paired CRN comparisons instead of world-order lock-in.
        for _ in 0..n_sims {
            for world_gs in &worlds_gs {
                sim_gs.copy_from(world_gs);
                path.clear();
                let mut node_idx = 0usize;
                let mut leaf_val = 0.5f32;

                for depth in 0..self.max_depth {
                    let node_pidx = sim_gs.active_player;
                    let (e_idx, act) = if depth == 0 {
                        select_puct(
                            &mut nodes[0].edges,
                            &root_candidates,
                            node_pidx,
                            root_pidx,
                            self.c_puct,
                            self.prior_temp,
                            &mut logits_buf,
                            &mut priors_buf,
                        )
                    } else {
                        legal_actions_into(&sim_gs, node_pidx, &mut actions_buf);
                        gather_legal_edges(
                            &mut nodes[node_idx],
                            &self.model,
                            &sim_gs,
                            node_pidx,
                            &actions_buf,
                            &mut probe_buf,
                            &mut missing_acts,
                            &mut missing_logits,
                            &mut matched_buf,
                        );
                        select_puct(
                            &mut nodes[node_idx].edges,
                            &matched_buf,
                            node_pidx,
                            root_pidx,
                            self.c_puct,
                            self.prior_temp,
                            &mut logits_buf,
                            &mut priors_buf,
                        )
                    };

                    path.push((node_idx, e_idx));
                    step_tree_action(&mut sim_gs, node_pidx, act);

                    if let Some(w) = sim_gs.winner {
                        leaf_val = if w == root_pidx { 1.0 } else { 0.0 };
                        break;
                    }

                    let edge_child = nodes[node_idx].edges[e_idx].child;
                    let edge_visits = nodes[node_idx].edges[e_idx].visits;
                    if (edge_child.is_none() && edge_visits == 0) || depth + 1 >= self.max_depth {
                        leaf_val = evaluate_leaf_root(&self.model, &sim_gs, root_pidx);
                        break;
                    }

                    node_idx = match edge_child {
                        Some(idx) => idx,
                        None => {
                            let idx = nodes.len();
                            nodes.push(Node { edges: Vec::new() });
                            nodes[node_idx].edges[e_idx].child = Some(idx);
                            idx
                        }
                    };
                }

                for &(n_idx, e_idx) in &path {
                    let e = &mut nodes[n_idx].edges[e_idx];
                    e.visits += 1;
                    e.value_sum += leaf_val;
                }
            }
        }

        // Select the root edge with the most visits, breaking ties by mean value then prior logit.
        let mut best_i = 0usize;
        let mut best_key = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, e) in nodes[0].edges.iter().enumerate() {
            let mean_q = if e.visits > 0 { e.value_sum / e.visits as f32 } else { 0.0 };
            let key = (e.visits, mean_q, e.logit);
            if key.0 > best_key.0
                || (key.0 == best_key.0
                    && (key.1 > best_key.1 || (key.1 == best_key.1 && key.2 > best_key.2)))
            {
                best_key = key;
                best_i = i;
            }
        }
        let visits: Vec<u32> = nodes[0].edges.iter().map(|e| e.visits).collect();
        (best_i, visits)
    }

    /// Run grouped SO-ISMCTS over `safe_actions` (size >= 2) and return chosen index.
    pub(crate) fn search_nonterminal(&self, gs: &GameState, root_pidx: usize, safe_actions: &[Action]) -> usize {
        self.search_nonterminal_visits(gs, root_pidx, safe_actions).0
    }
}

impl Policy for IsmctsPolicy {
    fn choose_combat_play(
        &self,
        gs: &GameState,
        pidx: usize,
        attackers: &[AttackerInfo],
        before_blockers: bool,
        actions: &[Action],
    ) -> usize {
        heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        with_terminal_guard(gs, pidx, actions, |safe| self.search_nonterminal(gs, pidx, safe))
    }

    fn outrider_pay(&self, gs: &GameState, pidx: usize, cost: i32) -> bool {
        heuristic_outrider_pay(gs, pidx, cost)
    }
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        heuristic_block_plan(gs, pidx, attackers)
    }
    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        heuristic_mulligan(gs, pidx)
    }
    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        heuristic_discards(gs, pidx, n)
    }
    fn sand_monster(&self, gs: &GameState, pidx: usize, spell_id: CardId) -> bool {
        heuristic_sand_monster(gs, pidx, spell_id)
    }
    fn cast_dispell(&self, gs: &GameState, pidx: usize, name: &str) -> bool {
        heuristic_cast_dispell(gs, pidx, name)
    }
    fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
        heuristic_respond_to_stack(gs, pidx)
    }
    fn predict(
        &self,
        gs: &GameState,
        pidx: usize,
        top: &[crate::state::CardInst],
        is_prophecy: bool,
    ) -> (Vec<usize>, Vec<usize>) {
        heuristic_predict(gs, pidx, top, is_prophecy)
    }
    fn predict_opponent(
        &self,
        gs: &GameState,
        pidx: usize,
        opp_idx: usize,
        top: &[crate::state::CardInst],
    ) -> (Vec<usize>, Vec<usize>) {
        heuristic_predict_opponent(gs, pidx, opp_idx, top)
    }
    fn scavenger_mode(&self, gs: &GameState, pidx: usize) -> bool {
        heuristic_scavenger_mode(gs, pidx)
    }
    fn sentinel_target(
        &self,
        gs: &GameState,
        pidx: usize,
        allow_sleeping: bool,
    ) -> Option<(usize, u32, i32)> {
        heuristic_sentinel_target(gs, pidx, allow_sleeping)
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
    use crate::engine::{legal_actions, new_game, play_out_setup_for_test};
    use crate::registry::id_by_name;
    use crate::state::{CardInst, Flags, Patron};
    use crate::types::Faction;

    #[test]
    fn ismcts_finds_immediate_lethal_and_handles_multi_ply_tree() {
        let spear = id_by_name("Flame Spear").unwrap();
        let defender = id_by_name("Beta Defender").unwrap();
        let mut gs = new_game(
            &[(defender, 20)],
            Faction::Arcadia,
            &[(defender, 20)],
            Faction::Arcadia,
            Flags::default(),
            7,
        );
        play_out_setup_for_test(&mut gs);
        gs.players[0].vitality = 20;
        gs.players[1].vitality = 2;
        gs.players[0].sources_total = 3;
        let pat_uid = gs.new_uid();
        gs.players[0].board.push(Patron {
            uid: pat_uid,
            id: defender,
            owner: 0,
            controller: 0,
            base_attack: 2,
            max_vitality: 1,
            vitality: 1,
            plus_counters: 0,
            shackle_counters: 0,
            slumber_counters: 0,
            summoning_sick: false,
            tapped: false,
            attacked_this_turn: 0,
            temp_keywords: 0,
            kw_add: 0,
            kw_remove: 0,
            exile_on_destroy: false,
        });
        let uid = gs.new_uid();
        gs.players[0].hand.push(CardInst { uid, id: spear, owner: 0, wither_penalty: 0 });
        let actions = legal_actions(&gs, 0);
        let policy = IsmctsPolicy::default();
        let chosen = policy.choose_action(&gs, 0, &actions);
        let mut after = gs.clone();
        apply_action_eval(&mut after, 0, actions[chosen]);
        assert_eq!(after.winner, Some(0));
    }

    #[test]
    fn ismcts_search_nonterminal_explores_tree_without_mutating_root() {
        let defender = id_by_name("Beta Defender").unwrap();
        let mut gs = new_game(
            &[(defender, 20)],
            Faction::Arcadia,
            &[(defender, 20)],
            Faction::Arcadia,
            Flags::default(),
            19,
        );
        play_out_setup_for_test(&mut gs);
        gs.players[0].sources_total = 3;
        let opp_hand_uids: Vec<u32> = gs.players[1].hand.iter().map(|c| c.uid).collect();
        let actions = legal_actions(&gs, 0);
        assert!(actions.len() > 1);
        let chosen = IsmctsPolicy::with_seed(99).search_nonterminal(&gs, 0, &actions);
        assert!(chosen < actions.len());
        let after_uids: Vec<u32> = gs.players[1].hand.iter().map(|c| c.uid).collect();
        assert_eq!(opp_hand_uids, after_uids);
    }

    #[test]
    fn step_tree_action_pass_switches_active_player_and_advances_turn() {
        let defender = id_by_name("Beta Defender").unwrap();
        let mut gs = new_game(
            &[(defender, 20)],
            Faction::Arcadia,
            &[(defender, 20)],
            Faction::Arcadia,
            Flags::default(),
            11,
        );
        play_out_setup_for_test(&mut gs);
        let turn_before = gs.turn_number;
        let hand_before_p1 = gs.players[1].hand.len();
        step_tree_action(&mut gs, 0, Action::Pass);
        assert_eq!(gs.active_player, 1);
        assert_eq!(gs.turn_number, turn_before + 1);
        assert_eq!(gs.players[1].hand.len(), hand_before_p1 + 1);
    }

    #[test]
    fn ismcts_cardnet_explores_tree_without_mutating_root() {
        let vocab = crate::nn_obs::card_vocab_size();
        let data = vec![0.02f32; NeuralWeights::expected_len(vocab)];
        let w = Arc::new(NeuralWeights::from_f32_slice(&data, vocab).unwrap());
        let defender = id_by_name("Beta Defender").unwrap();
        let mut gs = new_game(
            &[(defender, 20)],
            Faction::Arcadia,
            &[(defender, 20)],
            Faction::Arcadia,
            Flags::default(),
            23,
        );
        play_out_setup_for_test(&mut gs);
        gs.players[0].sources_total = 3;
        let opp_hand_uids: Vec<u32> = gs.players[1].hand.iter().map(|c| c.uid).collect();
        let actions = legal_actions(&gs, 0);
        let policy = IsmctsPolicy::with_cardnet(w, 17);
        let chosen = policy.choose_action(&gs, 0, &actions);
        assert!(chosen < actions.len());
        let after_uids: Vec<u32> = gs.players[1].hand.iter().map(|c| c.uid).collect();
        assert_eq!(opp_hand_uids, after_uids);
    }
}
