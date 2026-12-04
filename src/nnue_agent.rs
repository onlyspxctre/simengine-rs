//! NNUE-style sparse+dense evaluator policy (`NnuePolicy`, agent 8).
//!
//! Combines sparse `card × zone` embeddings (8 zone buckets × 68 cards = 544
//! binary/count features) with the 21 dense game-state scalars into a tiny
//! `32 -> 16 -> 1` clipped-ReLU MLP trained via Bradley-Terry distillation on
//! `FastFlatMC-lin` move rankings.

use crate::action::{Action, AttackerInfo, Policy};
use crate::linear_agent::{choose_scored_action, extract_features};
use crate::nnue_weights::{NnueWeights, DEFAULT_NNUE, H1, H2, N_CARDS, N_DENSE, N_SPARSE};
use crate::state::GameState;
use crate::types::CardId;

/// Populate `out` with active sparse feature IDs in `0..N_SPARSE` from `pidx`'s perspective.
pub(crate) fn extract_sparse_into(gs: &GameState, pidx: usize, out: &mut Vec<u16>) {
    out.clear();
    let opp = 1 - pidx;
    let me = &gs.players[pidx];
    let ov = &gs.players[opp];

    let push = |out: &mut Vec<u16>, zone: usize, id: CardId| {
        let idx = zone * N_CARDS + (id as usize);
        if idx < N_SPARSE {
            out.push(idx as u16);
        }
    };

    // 0: cards in my hand (lets the network pair mana/reactions with what is held)
    for c in &me.hand {
        push(out, 0, c.id);
    }
    // 1 / 2: my awake vs sleeping patrons
    for pt in &me.board {
        push(out, if pt.is_asleep() { 2 } else { 1 }, pt.id);
    }
    // 3 / 4: opponent awake vs sleeping patrons
    for pt in &ov.board {
        push(out, if pt.is_asleep() { 4 } else { 3 }, pt.id);
    }
    // 5: my weapon, nodes, runes, and owned arena
    if let Some(w) = &me.weapon {
        push(out, 5, w.id);
    }
    for n in &me.nodes {
        push(out, 5, n.id);
    }
    for r in &me.runes {
        push(out, 5, r.id);
    }
    if let Some(a) = &gs.arena {
        push(out, if a.owner == pidx { 5 } else { 6 }, a.id);
    }
    // 6: opponent weapon, nodes, runes
    if let Some(w) = &ov.weapon {
        push(out, 6, w.id);
    }
    for n in &ov.nodes {
        push(out, 6, n.id);
    }
    for r in &ov.runes {
        push(out, 6, r.id);
    }
    // 7: my graveyard cards (Slumber / Junk Golem / Reversal payoffs)
    for c in &me.graveyard {
        push(out, 7, c.id);
    }
}

/// Compute shared hidden layer `h2` (`H2 = 16`) from `pidx`'s perspective.
/// Allocation-free via thread-local scratch buffer.
#[inline]
fn nnue_trunk(w: &NnueWeights, gs: &GameState, pidx: usize) -> [f32; H2] {
    std::thread_local! {
        static SPARSE_BUF: std::cell::RefCell<Vec<u16>> = std::cell::RefCell::new(Vec::with_capacity(64));
    }
    let dense = extract_features(gs, pidx);
    let mut acc = w.b1;
    SPARSE_BUF.with(|cell| {
        let mut sparse = cell.borrow_mut();
        extract_sparse_into(gs, pidx, &mut sparse);
        for &idx in sparse.iter() {
            let row = &w.emb[idx as usize];
            for h in 0..H1 {
                acc[h] += row[h];
            }
        }
    });
    for k in 0..N_DENSE {
        let d = dense[k];
        if d != 0.0 {
            let row = &w.dense1[k];
            for h in 0..H1 {
                acc[h] += d * row[h];
            }
        }
    }
    for h in 0..H1 {
        acc[h] = acc[h].clamp(0.0, 1.0);
    }

    let mut h2 = [0.0f32; H2];
    for j in 0..H2 {
        let mut z = w.b2[j];
        let row = &w.w2[j];
        for h in 0..H1 {
            z += row[h] * acc[h];
        }
        h2[j] = z.clamp(0.0, 1.0);
    }
    h2
}

#[inline]
fn dot_head(w_head: &[f32; H2], bias: f32, h2: &[f32; H2]) -> f32 {
    let mut out = bias;
    for j in 0..H2 {
        out += w_head[j] * h2[j];
    }
    out
}

/// Ranking score (`rank_head`) for move ordering and 1-ply action selection.
pub fn nnue_eval(w: &NnueWeights, gs: &GameState, pidx: usize) -> f32 {
    let h2 = nnue_trunk(w, gs, pidx);
    dot_head(&w.w3, w.b3, &h2)
}

/// Calibrated win-probability logit (`val_head`) for 6-turn rollout leaves / ISMCTS.
pub fn nnue_value(w: &NnueWeights, gs: &GameState, pidx: usize) -> f32 {
    let h2 = nnue_trunk(w, gs, pidx);
    dot_head(&w.w_val, w.b_val, &h2)
}

#[derive(Clone, Copy)]
pub struct NnuePolicy {
    pub weights: &'static NnueWeights,
}

impl Default for NnuePolicy {
    fn default() -> Self {
        NnuePolicy { weights: &DEFAULT_NNUE }
    }
}

impl Policy for NnuePolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        choose_scored_action(&|s, p| nnue_eval(self.weights, s, p), gs, pidx, actions)
    }

    fn outrider_pay(&self, gs: &GameState, pidx: usize, cost: i32) -> bool {
        crate::agents::heuristic_outrider_pay(gs, pidx, cost)
    }
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        crate::agents::heuristic_block_plan(gs, pidx, attackers)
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
