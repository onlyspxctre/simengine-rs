//! Linear-evaluation agent (Rust port of Python's LinearAgent).
//!
//! Scores each candidate action by the learned value of the state it produces:
//! clone the state, apply the action, and rank the resulting 21-feature vector
//! with the learned weights plus a bounded Heuristic preference. Heuristic
//! advises the main-phase ranking, but does not narrow the legal action set.
//! For mana setup, also score one cast the extra mana makes legal immediately.
//!
//! Guardrail (per design): the candidate set comes from legal_actions, which is
//! broad for card plays/targets; the heuristic's attack *selectivity* lives in
//! combat, not here, so LinearAgent is not pruned by the heuristic's greedy
//! attack choices at the card level. (Attack granularity is still a single
//! all-or-nothing action in the engine; noted as a known limitation.)

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::action_value;
use crate::engine::{apply_action_eval, legal_actions_into};
use crate::state::GameState;
use crate::types::*;

/// The default LinearAgent weights live in the generated weights.rs module
/// (fit on Rust self-play), mirroring Python's weights.py. Re-exported as WEIGHTS
/// for the existing call sites.
pub use crate::weights::DEFAULT_WEIGHTS as WEIGHTS;

const KW_RELEVANT_MASK: u16 = Keywords::CLEAVING
    | Keywords::FIRST_STRIKE
    | Keywords::VINDICATOR
    | Keywords::SPELLGUARD
    | Keywords::MENACING;

#[inline]
fn board_stats(gs: &GameState, pidx: usize) -> (i32, i32, i32, i32, f32, i32) {
    let mut awake = 0i32;
    let mut atk_sum = 0i32;
    let mut vit_sum = 0i32;
    let mut sleep_atk = 0i32;
    let mut threat = 0.0f32;
    let mut kw = 0i32;

    for p in &gs.players[pidx].board {
        if p.is_asleep() {
            sleep_atk += p.base_attack;
        } else {
            awake += 1;
            let atk = p.current_attack(gs);
            atk_sum += atk;
            vit_sum += p.vitality;
            threat += atk as f32 * 2.2 + p.vitality as f32 * 0.9;
            kw += (p.keyword_mask() & KW_RELEVANT_MASK).count_ones() as i32;
        }
    }
    (awake, atk_sum, vit_sum, sleep_atk, threat, kw)
}

/// The 21-feature vector from pidx's view (matches Python extract_features[:21]).
pub fn extract_features(gs: &GameState, pidx: usize) -> [f32; 21] {
    let opp = 1 - pidx;
    let me = &gs.players[pidx];
    let ov = &gs.players[opp];

    let (my_awake, my_atk, my_vit, my_sleep, my_threat, my_kw) = board_stats(gs, pidx);
    let (op_awake, op_atk, op_vit, op_sleep, op_threat, op_kw) = board_stats(gs, opp);

    [
        1.0,
        (me.vitality - ov.vitality) as f32 / 30.0,
        me.vitality as f32 / 30.0,
        (my_atk - op_atk) as f32 / 10.0,
        (my_vit - op_vit) as f32 / 10.0,
        (my_awake as f32 - op_awake as f32) / 5.0,
        (my_threat - op_threat) / 20.0,
        (me.hand.len() as f32 - ov.hand.len() as f32) / 7.0,
        me.hand.len() as f32 / 10.0,
        (me.sources_total - ov.sources_total) as f32 / 10.0,
        me.available_total_mana() as f32 / 10.0,
        (me.main_deck.len() as f32 - ov.main_deck.len() as f32) / 20.0,
        me.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
        ov.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
        my_sleep as f32 / 10.0,
        op_sleep as f32 / 10.0,
        my_kw as f32 / 6.0,
        op_kw as f32 / 6.0,
        me.nodes.len() as f32 / 3.0,
        ov.nodes.len() as f32 / 3.0,
        (me.graveyard.len() as f32 - ov.graveyard.len() as f32) / 20.0,
    ]
}

pub(crate) fn score_with(w: &[f32; 21], gs: &GameState, pidx: usize) -> f32 {
    extract_features(gs, pidx)
        .iter()
        .zip(w.iter())
        .map(|(f, wi)| f * wi)
        .sum()
}

pub fn is_dominated_play(gs: &GameState, pidx: usize, act: Action) -> bool {
    if let Action::PlayCard { hand_idx, .. } = act {
        if gs.players[pidx].hand[hand_idx].id == Card::EclipseTheSun {
            return !gs.players[pidx].board.iter().any(|pt| pt.is_asleep());
        }
    }
    false
}

/// True when `b` plays an identical copy (same card, owner and wither) of the
/// card `a` plays, with the same targets, modes and extra cost. The resulting
/// states differ only in hand order (which copy's UID remains where), so a
/// scorer that ignores hand order gives both bit-identical scores and the
/// caller can keep the earlier index and skip the copy.
#[inline]
pub(crate) fn is_duplicate_play(gs: &GameState, pidx: usize, a: Action, b: Action) -> bool {
    match (a, b) {
        (
            Action::PlayCard { hand_idx: ia, target_uid: ta, target_pidx: pa, target_kind: ka, mode: ma, alt_mode: aa, exile: ea },
            Action::PlayCard { hand_idx: ib, target_uid: tb, target_pidx: pb, target_kind: kb, mode: mb, alt_mode: ab, exile: eb },
        ) => {
            let hand = &gs.players[pidx].hand;
            let (ca, cb) = (&hand[ia], &hand[ib]);
            ia != ib
                && ca.id == cb.id
                && ca.owner == cb.owner
                && ca.wither_penalty == cb.wither_penalty
                && (ta, pa, ka, ma, aa, ea) == (tb, pb, kb, mb, ab, eb)
        }
        _ => false,
    }
}

/// Translate hand-tuned priorities to the learned score's scale. The bound
/// prevents even a huge heuristic score (e.g. apparent lethal) from acting as
/// a veto or overwhelming a materially better simulated outcome.
pub(crate) fn heuristic_prior(gs: &GameState, pidx: usize, action: Action) -> f32 {
    if matches!(action, Action::Pass) {
        return 0.0;
    }
    const MAX_PRIOR: f32 = 0.12;
    const HALF_SATURATION: f32 = 8.0;
    let value = action_value(gs, pidx, &action);
    MAX_PRIOR * value / (HALF_SATURATION + value.abs())
}

/// Shared tactical scorer: evaluates `after` with `score_fn`, adds the bounded
/// heuristic prior, and runs a 2-ply follow-up check for mana-setup plays.
pub(crate) fn tactical_score_with<F: Fn(&GameState, usize) -> f32>(
    score_fn: &F,
    gs: &GameState,
    pidx: usize,
    act: Action,
    after: &mut GameState,
) -> f32 {
    if let Some(winner) = after.winner {
        return if winner == pidx { f32::INFINITY } else { f32::NEG_INFINITY };
    }
    let position = score_fn(after, pidx);
    let prior = heuristic_prior(gs, pidx, act);
    let is_setup = match act {
        Action::PlayCard { hand_idx, .. } => {
            gs.players[pidx].hand[hand_idx].id == Card::PrismaticCrystal
        }
        Action::ActivateAbility { .. } => true,
        _ => false,
    };
    let mana_before = &gs.players[pidx];
    if !is_setup || after.players[pidx].available_total_mana() <= mana_before.available_total_mana() {
        return position + prior;
    }
    // A positive setup prior anticipates a follow-up. Don't award it for
    // floating mana alone, or for a cast that can't resolve to a live position.
    let mut best = position + prior.min(0.0);

    std::thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<Action>, Vec<Action>, Option<GameState>)> =
            std::cell::RefCell::new((Vec::with_capacity(24), Vec::with_capacity(24), None));
    }
    SCRATCH.with(|cell| {
        let (casts_buf, without_buf, next_buf) = &mut *cell.borrow_mut();
        legal_actions_into(after, pidx, casts_buf);
        casts_buf.retain(|&action| {
            let is_cast = match action {
                Action::PlayCard { hand_idx, .. } | Action::PlayShackling { hand_idx, .. } => {
                    !after.players[pidx].hand[hand_idx].def().is_token
                }
                Action::PlayExile { .. } | Action::PlayGraveyard { .. } => true,
                _ => false,
            };
            is_cast && !is_dominated_play(after, pidx, action)
        });
        if casts_buf.is_empty() {
            return best;
        }

        // Compare legal moves on the same post-setup board and hand, so hand
        // indices, exile costs and targets stay comparable after spending Crystal.
        let p = &mut after.players[pidx];
        let boosted = (p.floating_colored, p.floating_neutral);
        (p.floating_colored, p.floating_neutral) =
            (mana_before.floating_colored, mana_before.floating_neutral);
        legal_actions_into(after, pidx, without_buf);
        let p = &mut after.players[pidx];
        (p.floating_colored, p.floating_neutral) = boosted;

        let mut i = 0;
        while i < casts_buf.len() {
            let cast = casts_buf[i];
            i += 1;
            if without_buf.contains(&cast) {
                continue;
            }
            let next = match next_buf.as_mut() {
                Some(s) => {
                    s.copy_from(after);
                    s
                }
                None => next_buf.insert(after.clone()),
            };
            apply_action_eval(next, pidx, cast);
            match next.winner {
                Some(winner) if winner == pidx => return f32::INFINITY,
                Some(_) => {} // Never give a setup move credit for a losing follow-up.
                None => {
                    // Keep the entire line's heuristic adjustment within the same
                    // bound as a single move, rather than rewarding extra actions.
                    let line_prior = (prior + heuristic_prior(after, pidx, cast)) * 0.5;
                    best = best.max(score_fn(next, pidx) + line_prior);
                }
            }
        }
        best
    })
}

/// Shared by Linear and the FastFlatMC-lin shortlist. The caller has already
/// applied `act` with the one-step evaluator; only mana setup gets a second ply.
pub(crate) fn tactical_score(
    w: &[f32; 21],
    gs: &GameState,
    pidx: usize,
    act: Action,
    after: &mut GameState,
) -> f32 {
    tactical_score_with(&|s, p| score_with(w, s, p), gs, pidx, act, after)
}

/// Choose the highest-scoring legal action using a position evaluator `score_fn`.
pub(crate) fn choose_scored_action<F: Fn(&GameState, usize) -> f32>(
    score_fn: &F,
    gs: &GameState,
    pidx: usize,
    actions: &[Action],
    skip_duplicates: bool,
) -> usize {
    std::thread_local! {
        static LIN_SIM: std::cell::RefCell<Option<GameState>> = std::cell::RefCell::new(None);
    }
    let base = score_fn(gs, pidx);
    LIN_SIM.with(|cell| {
        let mut sim_opt = cell.borrow_mut();
        let mut best_i = 0usize;
        let mut best_v = base;
        for (i, act) in actions.iter().enumerate() {
            if matches!(act, Action::Pass) || is_dominated_play(gs, pidx, *act) {
                continue;
            }
            // An identical copy scores exactly like the earlier one, and only a
            // strictly better score replaces `best_i`. Only valid for scorers
            // that ignore hand order: the remaining hand is permuted.
            if skip_duplicates && actions[..i].iter().any(|&prev| is_duplicate_play(gs, pidx, prev, *act)) {
                continue;
            }
            let sim = match sim_opt.as_mut() {
                Some(s) => {
                    s.copy_from(gs);
                    s
                }
                None => sim_opt.insert(gs.clone()),
            };
            apply_action_eval(sim, pidx, *act);
            match sim.winner {
                Some(winner) if winner == pidx => return i,
                Some(_) => continue,
                None => {}
            }
            let v = tactical_score_with(score_fn, gs, pidx, *act, sim);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    })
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
        // Linear features count the hand but never read its order, so playing
        // either identical copy yields bit-identical scores.
        choose_scored_action(&|s, p| score_with(&self.weights, s, p), gs, pidx, actions, true)
    }

    // Reuse the heuristic's competent blocking + interrupt behavior as the
    // non-action-phase policy (these aren't the main-phase decision LinearAgent
    // improves, and a learned blocker is out of scope here).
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
