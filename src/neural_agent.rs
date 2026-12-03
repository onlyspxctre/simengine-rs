//! Pure-Rust `NeuralPolicy` (CardNet: learned card embeddings + dynamic action scoring)
//! and `rayon`-parallel PPO rollout collector.
//!
//! Matches `CardNet` in `python/train_ppo.py` bit-for-bit so weights trained on
//! GPU in PyTorch can be run in pure Rust for both fast inference (`play_batch`)
//! and fast zero-PCIe-roundtrip PPO rollouts.

use std::sync::Arc;

use crate::action::{Action, AttackerInfo, Policy};
use crate::agents::with_terminal_guard;
use crate::engine::{new_game, play_game};
use crate::fastflatmc_agent::FastFlatMcPolicy;
use crate::linear_agent::LinearPolicy;
use crate::agents::HeuristicPolicy;
use crate::nn_obs::{
    encode_actions, encode_state, ActionObs, StateObs, MAX_BOARD, MAX_HAND, N_ACTION_FEATS,
    N_BOARD_FEATS, N_HAND_FEATS, N_SCALARS, STATE_TOKS_LEN,
};
use crate::state::{CardOverride, Flags, GameState, Rng};
use crate::types::{CardId, Faction};

pub struct DeckSpec {
    pub cards: Vec<(CardId, i32)>,
    pub color: Faction,
}

pub const EMB_DIM: usize = 32;
pub const KIND_EMB_DIM: usize = 8;
pub const HIDDEN: usize = 128;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[derive(Clone)]
pub struct NeuralWeights {
    pub vocab_size: usize,
    pub card_emb: Vec<f32>,   // [vocab_size * 32]
    pub kind_emb: Vec<f32>,   // [8 * 8]
    pub hand_w: Vec<f32>,     // [32 * 36]
    pub hand_b: Vec<f32>,     // [32]
    pub board_w: Vec<f32>,    // [32 * 41]
    pub board_b: Vec<f32>,    // [32]
    pub s0_w: Vec<f32>,       // [192 * 404]
    pub s0_b: Vec<f32>,       // [192]
    pub s1_w: Vec<f32>,       // [128 * 192]
    pub s1_b: Vec<f32>,       // [128]
    pub v0_w: Vec<f32>,       // [64 * 128]
    pub v0_b: Vec<f32>,       // [64]
    pub v1_w: Vec<f32>,       // [64]
    pub v1_b: f32,            // [1]
    pub a0_w: Vec<f32>,       // [128 * 116]
    pub a0_b: Vec<f32>,       // [128]
    pub ab_w: Vec<f32>,       // [128]
    pub ab_b: f32,            // [1]
}

impl NeuralWeights {
    pub fn expected_len(vocab_size: usize) -> usize {
        vocab_size * 32
            + 8 * 8
            + 32 * 36 + 32
            + 32 * 41 + 32
            + 192 * 404 + 192
            + 128 * 192 + 128
            + 64 * 128 + 64
            + 64 + 1
            + 128 * 116 + 128
            + 128 + 1
    }

    pub fn from_f32_slice(data: &[f32], vocab_size: usize) -> Result<Self, String> {
        let exp = Self::expected_len(vocab_size);
        if data.len() != exp {
            return Err(format!("NeuralWeights len mismatch: got {}, expected {}", data.len(), exp));
        }
        let mut off = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = data[off..off + n].to_vec();
            off += n;
            v
        };
        let card_emb = take(vocab_size * 32);
        let kind_emb = take(8 * 8);
        let hand_w = take(32 * 36);
        let hand_b = take(32);
        let board_w = take(32 * 41);
        let board_b = take(32);
        let s0_w = take(192 * 404);
        let s0_b = take(192);
        let s1_w = take(128 * 192);
        let s1_b = take(128);
        let v0_w = take(64 * 128);
        let v0_b = take(64);
        let v1_w = take(64);
        let v1_b = take(1)[0];
        let a0_w = take(128 * 116);
        let a0_b = take(128);
        let ab_w = take(128);
        let ab_b = take(1)[0];
        Ok(Self {
            vocab_size,
            card_emb,
            kind_emb,
            hand_w,
            hand_b,
            board_w,
            board_b,
            s0_w,
            s0_b,
            s1_w,
            s1_b,
            v0_w,
            v0_b,
            v1_w,
            v1_b,
            a0_w,
            a0_b,
            ab_w,
            ab_b,
        })
    }

    #[inline]
    fn emb(&self, tok: u16) -> &[f32] {
        let idx = (tok as usize).min(self.vocab_size - 1);
        &self.card_emb[idx * 32..(idx + 1) * 32]
    }

    fn encode_board_pool(&self, toks: &[u16; MAX_BOARD], feats: &[[f32; N_BOARD_FEATS]; MAX_BOARD], out: &mut [f32; 64]) {
        let mut mean = [0.0f32; 32];
        let mut mx = [f32::NEG_INFINITY; 32];
        let mut cnt = 0usize;
        let mut inp = [0.0f32; 41];
        for slot in 0..MAX_BOARD {
            if toks[slot] == 0 {
                continue;
            }
            cnt += 1;
            inp[..32].copy_from_slice(self.emb(toks[slot]));
            inp[32..41].copy_from_slice(&feats[slot]);
            for j in 0..32 {
                let row = &self.board_w[j * 41..(j + 1) * 41];
                let act = silu(dot(row, &inp) + self.board_b[j]);
                mean[j] += act;
                if act > mx[j] {
                    mx[j] = act;
                }
            }
        }
        if cnt == 0 {
            out.fill(0.0);
        } else {
            let inv = 1.0 / cnt as f32;
            for j in 0..32 {
                out[j] = mean[j] * inv;
                out[32 + j] = mx[j];
            }
        }
    }

    fn encode_tok_mean(&self, toks: &[u16], out: &mut [f32; 32]) {
        out.fill(0.0);
        let mut cnt = 0usize;
        for &t in toks {
            if t == 0 {
                continue;
            }
            cnt += 1;
            let e = self.emb(t);
            for j in 0..32 {
                out[j] += e[j];
            }
        }
        if cnt > 0 {
            let inv = 1.0 / cnt as f32;
            for j in 0..32 {
                out[j] *= inv;
            }
        }
    }

    pub fn forward_state(&self, s: &StateObs) -> ([f32; HIDDEN], f32) {
        let mut cat = [0.0f32; 404];
        cat[0..20].copy_from_slice(&s.scalars);
        cat[20..52].copy_from_slice(self.emb(s.my_weapon_tok));
        cat[52..84].copy_from_slice(self.emb(s.opp_weapon_tok));
        cat[84..116].copy_from_slice(self.emb(s.arena_tok));

        // Hand mean+max pool -> cat[116..180]
        {
            let mut mean = [0.0f32; 32];
            let mut mx = [f32::NEG_INFINITY; 32];
            let mut cnt = 0usize;
            let mut inp = [0.0f32; 36];
            for slot in 0..MAX_HAND {
                if s.hand_toks[slot] == 0 {
                    continue;
                }
                cnt += 1;
                inp[..32].copy_from_slice(self.emb(s.hand_toks[slot]));
                inp[32..36].copy_from_slice(&s.hand_feats[slot]);
                for j in 0..32 {
                    let row = &self.hand_w[j * 36..(j + 1) * 36];
                    let act = silu(dot(row, &inp) + self.hand_b[j]);
                    mean[j] += act;
                    if act > mx[j] {
                        mx[j] = act;
                    }
                }
            }
            if cnt > 0 {
                let inv = 1.0 / cnt as f32;
                for j in 0..32 {
                    cat[116 + j] = mean[j] * inv;
                    cat[148 + j] = mx[j];
                }
            }
        }

        let mut bp = [0.0f32; 64];
        self.encode_board_pool(&s.my_board_toks, &s.my_board_feats, &mut bp);
        cat[180..244].copy_from_slice(&bp);
        self.encode_board_pool(&s.opp_board_toks, &s.opp_board_feats, &mut bp);
        cat[244..308].copy_from_slice(&bp);

        let mut tp = [0.0f32; 32];
        self.encode_tok_mean(&s.exile_toks, &mut tp);
        cat[308..340].copy_from_slice(&tp);
        self.encode_tok_mean(&s.gy_toks, &mut tp);
        cat[340..372].copy_from_slice(&tp);
        self.encode_tok_mean(&s.node_toks, &mut tp);
        cat[372..404].copy_from_slice(&tp);

        let mut h0 = [0.0f32; 192];
        for j in 0..192 {
            let row = &self.s0_w[j * 404..(j + 1) * 404];
            h0[j] = silu(dot(row, &cat) + self.s0_b[j]);
        }

        let mut s_vec = [0.0f32; HIDDEN];
        for j in 0..HIDDEN {
            let row = &self.s1_w[j * 192..(j + 1) * 192];
            s_vec[j] = silu(dot(row, &h0) + self.s1_b[j]);
        }

        let mut vh = [0.0f32; 64];
        for j in 0..64 {
            let row = &self.v0_w[j * HIDDEN..(j + 1) * HIDDEN];
            vh[j] = silu(dot(row, &s_vec) + self.v0_b[j]);
        }
        let val = dot(&self.v1_w, &vh) + self.v1_b;
        (s_vec, val)
    }

    pub fn score_action(&self, s_vec: &[f32; HIDDEN], a: &ActionObs) -> f32 {
        let mut a_in = [0.0f32; 116];
        let k_idx = (a.kind as usize).min(7);
        a_in[0..8].copy_from_slice(&self.kind_emb[k_idx * 8..(k_idx + 1) * 8]);
        a_in[8..40].copy_from_slice(self.emb(a.card_tok));
        a_in[40..72].copy_from_slice(self.emb(a.target_tok));
        a_in[72..104].copy_from_slice(self.emb(a.exile_tok));
        a_in[104..116].copy_from_slice(&a.feats);

        let scale = 1.0 / (HIDDEN as f32).sqrt();
        let mut score = self.ab_b;
        for j in 0..HIDDEN {
            let row = &self.a0_w[j * 116..(j + 1) * 116];
            let a_j = silu(dot(row, &a_in) + self.a0_b[j]);
            score += a_j * (s_vec[j] * scale + self.ab_w[j]);
        }
        score
    }
}

pub struct NeuralPolicy {
    pub weights: Arc<NeuralWeights>,
}

impl NeuralPolicy {
    fn pick(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let s_obs = encode_state(gs, pidx);
        let (s_vec, _) = self.weights.forward_state(&s_obs);
        let a_obs = encode_actions(gs, pidx, actions);
        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (i, ao) in a_obs.iter().enumerate() {
            let sc = self.weights.score_action(&s_vec, ao);
            if sc > best_s {
                best_s = sc;
                best_i = i;
            }
        }
        best_i
    }
}

impl Policy for NeuralPolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        with_terminal_guard(gs, pidx, actions, |safe| self.pick(gs, pidx, safe))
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

struct RecordedStep {
    state: StateObs,
    actions: Vec<ActionObs>,
    chosen: usize,
    old_logp: f32,
    val: f32,
}

struct SamplingNeuralPolicy {
    weights: Arc<NeuralWeights>,
    rng: std::cell::RefCell<Rng>,
    steps: std::cell::RefCell<Vec<RecordedStep>>,
}

impl SamplingNeuralPolicy {
    fn new(weights: Arc<NeuralWeights>, seed: u64) -> Self {
        Self {
            weights,
            rng: std::cell::RefCell::new(Rng::new(seed)),
            steps: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn decide(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        if actions.len() <= 1 {
            return 0;
        }
        let s_obs = encode_state(gs, pidx);
        let (s_vec, val) = self.weights.forward_state(&s_obs);
        let a_obs = encode_actions(gs, pidx, actions);
        let mut logits = Vec::with_capacity(a_obs.len());
        let mut max_l = f32::NEG_INFINITY;
        for ao in &a_obs {
            let l = self.weights.score_action(&s_vec, ao);
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut sum_exp = 0.0f32;
        let mut probs = Vec::with_capacity(logits.len());
        for &l in &logits {
            let e = (l - max_l).exp();
            sum_exp += e;
            probs.push(e);
        }
        let inv = 1.0 / sum_exp;
        for p in &mut probs {
            *p *= inv;
        }
        let u = (self.rng.borrow_mut().next_u64() >> 11) as f32 / ((1u64 << 53) as f32);
        let mut acc = 0.0f32;
        let mut chosen = probs.len() - 1;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if u <= acc {
                chosen = i;
                break;
            }
        }
        let old_logp = probs[chosen].max(1e-12).ln();
        self.steps.borrow_mut().push(RecordedStep {
            state: s_obs,
            actions: a_obs,
            chosen,
            old_logp,
            val,
        });
        chosen
    }
}

impl Policy for SamplingNeuralPolicy {
    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        crate::agents::heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        with_terminal_guard(gs, pidx, actions, |safe| self.decide(gs, pidx, safe))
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

pub struct RolloutBatch {
    pub scalars: Vec<f32>,
    pub toks: Vec<u16>,
    pub hand_feats: Vec<f32>,
    pub my_board_feats: Vec<f32>,
    pub opp_board_feats: Vec<f32>,
    pub act_toks: Vec<u16>,
    pub act_feats: Vec<f32>,
    pub act_counts: Vec<u32>,
    pub chosen: Vec<u32>,
    pub old_logp: Vec<f32>,
    pub rets: Vec<f32>,
    pub advs: Vec<f32>,
    pub n_steps: usize,
    pub ppo_wins: usize,
    pub n_games: usize,
}

/// Run `n_games` end-to-end in `rayon` using pure-Rust `SamplingNeuralPolicy`,
/// compute GAE returns/advantages, and pack one flat batch for GPU backprop.
pub fn collect_ppo_rollout(
    weights: Arc<NeuralWeights>,
    decks: &[DeckSpec],
    flags: Flags,
    overrides: &std::collections::HashMap<CardId, CardOverride>,
    n_games: usize,
    opp_mode: u8,
    base_seed: u64,
    gamma: f32,
    gae_lam: f32,
) -> RolloutBatch {
    use rayon::prelude::*;
    let m = decks.len().max(1);
    let tasks: Vec<(usize, usize, usize, u64)> = (0..n_games)
        .map(|g| {
            let i = g % m;
            let j = (g / m) % m;
            let ppo_seat = g % 2;
            (i, j, ppo_seat, base_seed.wrapping_add(g as u64 + 1))
        })
        .collect();

    let per_game: Vec<(Vec<(RecordedStep, f32, f32)>, usize)> = tasks
        .par_iter()
        .map(|&(i, j, ppo_seat, seed)| {
            let mut gs = new_game(
                &decks[i].cards,
                decks[i].color,
                &decks[j].cards,
                decks[j].color,
                flags,
                seed,
            );
            gs.overrides = overrides.clone().into();
            let mut out_steps = Vec::new();
            let mut ppo_win = 0usize;

            let push_ep = |steps: Vec<RecordedStep>, won: bool, out: &mut Vec<(RecordedStep, f32, f32)>| {
                let term_r = if won { 1.0f32 } else { -1.0f32 };
                let mut gae = 0.0f32;
                let mut next_val = 0.0f32;
                let n = steps.len();
                let mut rev = Vec::with_capacity(n);
                for (rev_i, st) in steps.into_iter().rev().enumerate() {
                    let r = if rev_i == 0 { term_r } else { 0.0 };
                    let delta = r + gamma * next_val - st.val;
                    gae = delta + gamma * gae_lam * gae;
                    let ret = gae + st.val;
                    next_val = st.val;
                    rev.push((st, ret, gae));
                }
                rev.reverse();
                out.extend(rev);
            };

            if opp_mode == 99 {
                let p0 = SamplingNeuralPolicy::new(Arc::clone(&weights), seed.wrapping_mul(7));
                let p1 = SamplingNeuralPolicy::new(Arc::clone(&weights), seed.wrapping_mul(7).wrapping_add(1));
                let w = play_game(&mut gs, &p0, &p1);
                push_ep(p0.steps.into_inner(), w == 0, &mut out_steps);
                push_ep(p1.steps.into_inner(), w == 1, &mut out_steps);
                if w == 0 {
                    ppo_win = 1;
                }
            } else {
                let p_nn = SamplingNeuralPolicy::new(Arc::clone(&weights), seed.wrapping_mul(7));
                let opp = match opp_mode {
                    1 => crate::AgentPolicy::Linear(LinearPolicy::default()),
                    5 => crate::AgentPolicy::FastFlatMc(FastFlatMcPolicy {
                        linear_rollout: true,
                        seed: seed.wrapping_mul(13),
                        ..Default::default()
                    }),
                    _ => crate::AgentPolicy::Heuristic(HeuristicPolicy),
                };
                let w = if ppo_seat == 0 {
                    play_game(&mut gs, &p_nn, &opp)
                } else {
                    play_game(&mut gs, &opp, &p_nn)
                };
                let won = w == ppo_seat;
                if won {
                    ppo_win = 1;
                }
                push_ep(p_nn.steps.into_inner(), won, &mut out_steps);
            }
            (out_steps, ppo_win)
        })
        .collect();

    let n_steps: usize = per_game.iter().map(|(v, _)| v.len()).sum();
    let ppo_wins: usize = per_game.iter().map(|(_, w)| *w).sum();

    let mut scalars = Vec::with_capacity(n_steps * N_SCALARS);
    let mut toks = Vec::with_capacity(n_steps * STATE_TOKS_LEN);
    let mut hand_feats = Vec::with_capacity(n_steps * MAX_HAND * N_HAND_FEATS);
    let mut my_board_feats = Vec::with_capacity(n_steps * MAX_BOARD * N_BOARD_FEATS);
    let mut opp_board_feats = Vec::with_capacity(n_steps * MAX_BOARD * N_BOARD_FEATS);
    let mut act_toks = Vec::with_capacity(n_steps * 6 * 4);
    let mut act_feats = Vec::with_capacity(n_steps * 6 * N_ACTION_FEATS);
    let mut act_counts = Vec::with_capacity(n_steps);
    let mut chosen = Vec::with_capacity(n_steps);
    let mut old_logp = Vec::with_capacity(n_steps);
    let mut rets = Vec::with_capacity(n_steps);
    let mut advs = Vec::with_capacity(n_steps);

    for (game_steps, _) in per_game {
        for (st, ret, adv) in game_steps {
            let s = &st.state;
            scalars.extend_from_slice(&s.scalars);
            toks.push(s.my_weapon_tok);
            toks.push(s.opp_weapon_tok);
            toks.push(s.arena_tok);
            toks.extend_from_slice(&s.hand_toks);
            toks.extend_from_slice(&s.my_board_toks);
            toks.extend_from_slice(&s.opp_board_toks);
            toks.extend_from_slice(&s.exile_toks);
            toks.extend_from_slice(&s.gy_toks);
            toks.extend_from_slice(&s.node_toks);
            for row in &s.hand_feats {
                hand_feats.extend_from_slice(row);
            }
            for row in &s.my_board_feats {
                my_board_feats.extend_from_slice(row);
            }
            for row in &s.opp_board_feats {
                opp_board_feats.extend_from_slice(row);
            }
            act_counts.push(st.actions.len() as u32);
            for a in &st.actions {
                act_toks.push(a.kind as u16);
                act_toks.push(a.card_tok);
                act_toks.push(a.target_tok);
                act_toks.push(a.exile_tok);
                act_feats.extend_from_slice(&a.feats);
            }
            chosen.push(st.chosen as u32);
            old_logp.push(st.old_logp);
            rets.push(ret);
            advs.push(adv);
        }
    }

    RolloutBatch {
        scalars,
        toks,
        hand_feats,
        my_board_feats,
        opp_board_feats,
        act_toks,
        act_feats,
        act_counts,
        chosen,
        old_logp,
        rets,
        advs,
        n_steps,
        ppo_wins,
        n_games,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn_obs::{card_vocab_size, MAX_EXILE, MAX_GY, MAX_NODES};

    #[test]
    fn neural_weights_parse_and_forward_smoke() {
        let vocab = card_vocab_size();
        let len = NeuralWeights::expected_len(vocab);
        let data = vec![0.01f32; len];
        let w = NeuralWeights::from_f32_slice(&data, vocab).unwrap();
        let s = StateObs {
            scalars: [0.5; N_SCALARS],
            my_weapon_tok: 0,
            opp_weapon_tok: 0,
            arena_tok: 0,
            hand_toks: [0; MAX_HAND],
            hand_feats: [[0.0; N_HAND_FEATS]; MAX_HAND],
            my_board_toks: [0; MAX_BOARD],
            my_board_feats: [[0.0; N_BOARD_FEATS]; MAX_BOARD],
            opp_board_toks: [0; MAX_BOARD],
            opp_board_feats: [[0.0; N_BOARD_FEATS]; MAX_BOARD],
            exile_toks: [0; MAX_EXILE],
            gy_toks: [0; MAX_GY],
            node_toks: [0; MAX_NODES],
        };
        let (sv, val) = w.forward_state(&s);
        assert!(val.is_finite());
        let a = ActionObs {
            kind: 0,
            card_tok: 0,
            target_tok: 0,
            exile_tok: 0,
            feats: [0.0; N_ACTION_FEATS],
        };
        let sc = w.score_action(&sv, &a);
        assert!(sc.is_finite());
    }
}
