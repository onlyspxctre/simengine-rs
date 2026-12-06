//! Engine driver: setup, turn loop, mana, summoning, damage/death, combat.
//!
//! Engine-driven (not agent-driven): the turn loop enumerates legal actions and
//! asks the Policy to pick one. Card behavior is dispatched through the registry
//! hooks (trait-based), never by name-matching in the control flow.

use crate::action::{Action, AttackerInfo, ExileCost, Policy};
use crate::registry::{card_def, card_hooks, TargetInfo};
use crate::state::*;
use crate::types::*;

pub const MAX_TURNS: i32 = 70;

/// Build a fresh game from two deck specs (lists of card ids with counts).
pub fn new_game(
    deck0: &[(CardId, i32)],
    color0: Faction,
    deck1: &[(CardId, i32)],
    color1: Faction,
    flags: Flags,
    seed: u64,
) -> GameState {
    let mut rng = Rng::new(seed);
    let mut next_uid = 1u32;

    let build_player = |idx: usize, color: Faction, spec: &[(CardId, i32)], rng: &mut Rng, next_uid: &mut u32| -> Player {
        let mut names: Vec<CardId> = Vec::new();
        for &(id, cnt) in spec {
            for _ in 0..cnt {
                names.push(id);
            }
        }
        rng.shuffle(&mut names);
        let main_deck = names
            .into_iter()
            .map(|id| {
                let u = *next_uid;
                *next_uid += 1;
                CardInst { uid: u, id, owner: idx, wither_penalty: 0 }
            })
            .collect();
        Player {
            idx,
            color,
            vitality: 30,
            main_deck,
            source_deck_remaining: 20,
            ..Default::default()
        }
    };

    let p0 = build_player(0, color0, deck0, &mut rng, &mut next_uid);
    let p1 = build_player(1, color1, deck1, &mut rng, &mut next_uid);

    GameState {
        players: [p0, p1],
        flags,
        rng,
        next_uid,
        active_player: 0,
        turn_number: 0,
        in_attack_step: false,
        winner: None,
        arena: None,
        grim_reaper_bonus: 0,
        skip_opponent_turn_owner: None,
        stack: Vec::new(),
        resolving_cast_speed: 0,
        overrides: std::sync::Arc::new(crate::state::OverrideMap::default()),
    }
}

impl GameState {
    // --- Zone movement ---
    pub fn move_to_graveyard(&mut self, pidx: usize, c: CardInst) {
        self.players[pidx].graveyard.push(c);
    }
    pub fn move_to_exile(&mut self, pidx: usize, c: CardInst) {
        self.players[pidx].exile.push(c);
    }

    pub fn draw_card(&mut self, pidx: usize) -> Option<u32> {
        if let Some(c) = self.players[pidx].main_deck.first().cloned() {
            self.players[pidx].main_deck.remove(0);
            let uid = c.uid;
            self.players[pidx].hand.push(c);
            Some(uid)
        } else {
            // Deck-out: opponent summons The Grim Reaper.
            self.summon_grim_reaper(1 - pidx);
            None
        }
    }

    pub fn summon_grim_reaper(&mut self, pidx: usize) {
        self.grim_reaper_bonus += 1;
        let bonus = self.grim_reaper_bonus - 1;
        let id = Card::TheGrimReaper;
        let uid = self.new_uid();
        let d = card_def(id);
        self.players[pidx].board.push(Patron {
            uid,
            id,
            owner: pidx,
            controller: pidx,
            base_attack: d.attack + bonus,
            max_vitality: d.vitality,
            vitality: d.vitality,
            plus_counters: 0,
            shackle_counters: 0,
            slumber_counters: 0,
            summoning_sick: false, // Haste
            tapped: false,
            attacked_this_turn: 0,
            temp_keywords: 0,
            kw_add: 0,
            kw_remove: 0,
            exile_on_destroy: false,
        });
    }

    // --- Mana ---
    pub fn printed_card_cost(&self, id: CardId) -> (i32, i32) {
        let d = card_def(id);
        let o = self.overrides.get(&id).copied().unwrap_or_default();
        (o.colored_cost.unwrap_or(d.colored_cost), o.gray_cost.unwrap_or(d.gray_cost))
    }

    pub fn printed_total_cost(&self, id: CardId) -> i32 {
        let (colored, gray) = self.printed_card_cost(id);
        colored + gray
    }

    pub fn card_cost(&self, pidx: usize, id: CardId) -> (i32, i32) {
        let printed = self.printed_card_cost(id);
        card_hooks(id).cost_override(self, pidx, printed).unwrap_or(printed)
    }
    pub fn can_pay(&self, pidx: usize, colored: i32, gray: i32) -> bool {
        let p = &self.players[pidx];
        let col = p.available_colored_mana();
        let tot = p.available_total_mana();
        col >= colored && tot >= colored + gray
    }
    pub(crate) fn can_pay_extra(&self, pidx: usize, colored: i32, gray: i32, extra_tap: i32) -> bool {
        if extra_tap <= 0 {
            return self.can_pay(pidx, colored, gray);
        }
        let p = &self.players[pidx];
        let avail_src = p.untapped_sources();
        if avail_src < extra_tap {
            return false;
        }
        let rem_src = avail_src - extra_tap;
        let col = rem_src + p.floating_colored;
        let tot = rem_src + p.floating_colored + p.floating_neutral;
        col >= colored && tot >= colored + gray
    }
    pub fn pay_cost(&mut self, pidx: usize, colored: i32, gray: i32) {
        // Spend floating first, then tap sources. Mirror Python's effect: we only
        // track totals, so decrement floating then sources_tapped.
        let p = &mut self.players[pidx];
        let mut need_col = colored;
        let mut need_gray = gray;
        // colored from floating_colored then sources
        let use_fc = need_col.min(p.floating_colored);
        p.floating_colored -= use_fc;
        need_col -= use_fc;
        p.sources_tapped += need_col; // tap sources for remaining colored
        // gray from floating_neutral, then floating_colored, then sources
        let use_fn_ = need_gray.min(p.floating_neutral);
        p.floating_neutral -= use_fn_;
        need_gray -= use_fn_;
        let use_fc2 = need_gray.min(p.floating_colored);
        p.floating_colored -= use_fc2;
        need_gray -= use_fc2;
        p.sources_tapped += need_gray;
    }
    pub(crate) fn pay_cost_extra(&mut self, pidx: usize, colored: i32, gray: i32, extra_tap: i32) {
        if extra_tap > 0 {
            self.players[pidx].sources_tapped += extra_tap;
        }
        self.pay_cost(pidx, colored, gray);
    }

    // --- Damage & death ---
    pub fn heal_hero(&mut self, pidx: usize, amount: i32) -> i32 {
        let cap = self.flags.hero_heal_cap;
        let old = self.players[pidx].vitality;
        self.players[pidx].vitality = (old + amount).min(cap);
        self.players[pidx].vitality - old
    }

    pub fn apply_hero_damage(&mut self, target: usize, raw: i32) -> i32 {
        self.apply_hero_damage_with(target, raw, &NullPolicy, &NullPolicy)
    }

    pub(crate) fn apply_hero_damage_with<P0: Policy, P1: Policy>(&mut self, target: usize, raw: i32, a0: &P0, a1: &P1) -> i32 {
        if raw <= 0 || self.winner.is_some() {
            return 0;
        }
        let h = self.hardened_amount();
        let dmg = (raw - h).max(0);
        if dmg <= 0 {
            return 0;
        }
        if self.players[target].vitality <= dmg && reveal_death_ward(self, target, dmg, a0, a1) {
            return 0;
        }
        if self.winner.is_some() { return 0; }
        self.players[target].vitality -= dmg;
        if self.players[target].vitality <= 0 && self.winner.is_none() {
            self.winner = Some(1 - target);
        }
        dmg
    }

    pub fn apply_patron_damage(&mut self, pidx: usize, board_i: usize, raw: i32, dtype_fire_or_lightning: bool) {
        self.apply_patron_damage_with(pidx, board_i, raw, dtype_fire_or_lightning, &NullPolicy, &NullPolicy);
    }

    pub(crate) fn apply_patron_damage_with(
        &mut self,
        pidx: usize,
        board_i: usize,
        raw: i32,
        dtype_fire_or_lightning: bool,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        if self.winner.is_some() {
            return;
        }
        let h = self.hardened_amount();
        let actual;
        {
            let pt = &mut self.players[pidx].board[board_i];
            if pt.is_asleep() || pt.vitality <= 0 {
                return;
            }
            let dmg = (raw - h).max(0);
            actual = dmg;
            pt.vitality -= dmg;
        }
        // Enrage trigger, then fire/lightning shackle-copy to other shackled patrons.
        let (uid, id, enrage, shackled) = {
            let pt = &self.players[pidx].board[board_i];
            (pt.uid, pt.id, pt.has_keyword(Keywords::ENRAGE), pt.shackle_counters > 0)
        };
        if enrage && (actual > 0 || h > 0) {
            card_hooks(id).on_enrage(self, pidx, uid, actual, a0, a1);
        }
        if dtype_fire_or_lightning && actual > 0 && shackled {
            // Copy this damage once to each OTHER shackled patron (no further copy).
            let targets: Vec<(usize, u32)> = (0..2)
                .flat_map(|op| {
                    self.players[op]
                        .board
                        .iter()
                        .filter(|p| p.uid != uid && p.shackle_counters > 0 && !p.is_asleep())
                        .map(move |p| (op, p.uid))
                        .collect::<Vec<_>>()
                })
                .collect();
            for (_op, tuid) in targets {
                if let Some((p, i)) = self.find_patron(tuid) {
                    // copied damage cannot copy again (pass false) and ignores hero.
                    self.apply_patron_damage_with(p, i, actual + h, false, a0, a1);
                }
            }
        }
        self.check_deaths();
    }

    pub fn destroy_patron(&mut self, pidx: usize, board_i: usize) {
        self.remove_patron(pidx, board_i, false);
    }

    pub(crate) fn obliterate_patron(&mut self, pidx: usize, board_i: usize) {
        self.remove_patron(pidx, board_i, true);
    }

    fn remove_patron(&mut self, pidx: usize, board_i: usize, obliterate: bool) {
        let Some(pt) = self.players[pidx].board.get(board_i) else { return };
        if obliterate && pt.def().immune_exile_obliterate { return; }
        let pt = self.players[pidx].board.remove(board_i);
        let c = CardInst { uid: pt.uid, id: pt.id, owner: pt.owner, wither_penalty: 0 };
        if !pt.def().is_token {
            if (pt.id == Card::OmegaDefender || pt.exile_on_destroy) && !obliterate {
                self.move_to_exile(pt.owner, c);
            } else {
                self.move_to_graveyard(pt.owner, c);
            }
        }
    }

    pub fn check_deaths(&mut self) {
        for pidx in 0..2 {
            if self.players[pidx].vitality <= 0 && self.winner.is_none() {
                self.winner = Some(1 - pidx);
            }
        }
        for pidx in 0..2 {
            loop {
                let dead = self.players[pidx]
                    .board
                    .iter()
                    .position(|p| !p.is_asleep() && p.vitality <= 0);
                match dead {
                    Some(i) => self.destroy_patron(pidx, i),
                    None => break,
                }
            }
        }
    }

    // --- Summoning a patron with its bloom hook ---
    pub fn summon_patron(&mut self, pidx: usize, id: CardId) -> u32 {
        self.summon_patron_with(pidx, id, &NullPolicy)
    }

    pub(crate) fn summon_patron_with(&mut self, pidx: usize, id: CardId, policy: &dyn Policy) -> u32 {
        let d = card_def(id);
        let uid = self.new_uid();
        let ov = self.overrides.get(&id).copied().unwrap_or_default();
        let atk = ov.attack.unwrap_or(d.attack);
        let vit = ov.vitality.unwrap_or(d.vitality);
        self.players[pidx].board.push(Patron {
            uid,
            id,
            owner: pidx,
            controller: pidx,
            base_attack: atk,
            max_vitality: vit,
            vitality: vit,
            plus_counters: 0,
            shackle_counters: 0,
            slumber_counters: 0,
            summoning_sick: true,
            tapped: false,
            attacked_this_turn: 0,
            temp_keywords: 0,
            kw_add: ov.kw_add,
            kw_remove: ov.kw_remove,
            exile_on_destroy: false,
        });
        card_hooks(id).on_bloom(self, pidx, uid, policy);
        uid
    }

    pub fn grant_slumber(&mut self, pidx: usize, uid: u32, counters: i32) {
        let mut fruit_heal = false;
        if let Some(pt) = self.players[pidx].board.iter_mut().find(|p| p.uid == uid) {
            let was_awake = pt.slumber_counters == 0;
            pt.slumber_counters += counters;
            if was_awake && pt.id == Card::FruitOfEternality {
                fruit_heal = true;
            }
        }
        if fruit_heal {
            self.heal_hero(pidx, 3);
        }
    }
}

pub(crate) fn resolve_predict(
    gs: &mut GameState,
    pidx: usize,
    count: usize,
    is_prophecy: bool,
    policy: &dyn Policy,
) -> i32 {
    let n = count.min(gs.players[pidx].main_deck.len());
    if n == 0 {
        return 0;
    }
    let top: Vec<CardInst> = gs.players[pidx].main_deck.drain(..n).collect();
    let (keep_idx, bot_idx) = policy.predict(gs, pidx, &top, is_prophecy);
    let mut seen = vec![false; n];
    let mut keep = Vec::with_capacity(n);
    let mut bot = Vec::with_capacity(n);
    for i in keep_idx {
        if i < n && !seen[i] {
            seen[i] = true;
            keep.push(top[i].clone());
        }
    }
    for i in bot_idx {
        if i < n && !seen[i] {
            seen[i] = true;
            bot.push(top[i].clone());
        }
    }
    for (i, c) in top.into_iter().enumerate() {
        if !seen[i] {
            keep.push(c);
        }
    }
    let n_bot = bot.len() as i32;
    let mut rest = keep;
    rest.append(&mut gs.players[pidx].main_deck);
    rest.append(&mut bot);
    gs.players[pidx].main_deck = rest.into();
    n_bot
}

pub(crate) fn resolve_predict_opponent(
    gs: &mut GameState,
    caster_idx: usize,
    opp_idx: usize,
    count: usize,
    policy: &dyn Policy,
) -> i32 {
    let n = count.min(gs.players[opp_idx].main_deck.len());
    if n == 0 {
        return 0;
    }
    let top: Vec<CardInst> = gs.players[opp_idx].main_deck.drain(..n).collect();
    let (keep_idx, bot_idx) = policy.predict_opponent(gs, caster_idx, opp_idx, &top);
    let mut seen = vec![false; n];
    let mut keep = Vec::with_capacity(n);
    let mut bot = Vec::with_capacity(n);
    for i in keep_idx {
        if i < n && !seen[i] {
            seen[i] = true;
            keep.push(top[i].clone());
        }
    }
    for i in bot_idx {
        if i < n && !seen[i] {
            seen[i] = true;
            bot.push(top[i].clone());
        }
    }
    for (i, c) in top.into_iter().enumerate() {
        if !seen[i] {
            keep.push(c);
        }
    }
    let n_bot = bot.len() as i32;
    let mut rest = keep;
    rest.append(&mut gs.players[opp_idx].main_deck);
    rest.append(&mut bot);
    gs.players[opp_idx].main_deck = rest.into();
    n_bot
}

// --- Turn loop (engine-driven; policy only picks actions) ---

/// Play a full game between two policies; return the winning seat (0/1).
pub fn play_game<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) -> usize {
    setup_mulligan(gs, a0, a1);
    gs.active_player = 0;
    continue_loop(gs, a0, a1, true);
    finalize(gs);
    gs.winner.unwrap()
}

/// Play a game, snapshotting player-0's feature vector after the action phase of
/// each turn in `sample_turns`. Returns (snapshots, p0_won). Used for refitting
/// linear weights on Rust self-play.
pub fn play_game_collecting(
    gs: &mut GameState,
    a0: &dyn Policy,
    a1: &dyn Policy,
    sample_turns: &[i32],
) -> (Vec<[f32; 21]>, bool) {
    setup_mulligan(gs, &a0, &a1);
    gs.active_player = 0;
    let mut snaps: Vec<[f32; 21]> = Vec::new();
    while gs.winner.is_none() && gs.turn_number < MAX_TURNS {
        gs.turn_number += 1;
        let pidx = gs.active_player;
        draw_phase(gs, pidx, &a0, &a1);
        if gs.winner.is_some() {
            break;
        }
        action_phase(gs, pidx, &a0, &a1);
        if sample_turns.contains(&gs.turn_number) {
            snaps.push(crate::linear_agent::extract_features(gs, 0));
        }
        if gs.winner.is_some() {
            break;
        }
        end_phase(gs, pidx, &a0, &a1);
        if gs.skip_opponent_turn_owner == Some(pidx) {
            gs.skip_opponent_turn_owner = None;
            gs.active_player = pidx;
        } else {
            gs.active_player = 1 - pidx;
        }
    }
    finalize(gs);
    (snaps, gs.winner == Some(0))
}

/// Finish a game already in progress (used by MCTS rollouts). The active player
/// finishes their current action phase, then normal turns continue to the end.
pub fn play_out<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) -> usize {
    play_out_until(gs, a0, a1, MAX_TURNS).unwrap()
}

/// Finish a game after the active player explicitly chose `Action::Pass`
/// (ends the current action phase immediately instead of letting the rollout
/// policy play more actions this turn).
pub fn play_out_after_pass<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, a0: &P0, a1: &P1) -> usize {
    play_out_after_pass_until(gs, pidx, a0, a1, MAX_TURNS).unwrap()
}

/// Horizon-limited rollout from the current action phase; returns `Some(winner)`
/// if the game ended or reached `MAX_TURNS`, or `None` at an earlier horizon.
pub(crate) fn play_out_until<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1, turn_limit: i32) -> Option<usize> {
    if gs.winner.is_none() {
        let pidx = gs.active_player;
        action_phase(gs, pidx, a0, a1);
        if gs.winner.is_none() {
            end_phase(gs, pidx, a0, a1);
            if gs.skip_opponent_turn_owner == Some(pidx) {
                gs.skip_opponent_turn_owner = None;
                gs.active_player = pidx;
            } else {
                gs.active_player = 1 - pidx;
            }
        }
    }
    continue_loop_until(gs, a0, a1, turn_limit.min(MAX_TURNS));
    if gs.turn_number >= MAX_TURNS && gs.winner.is_none() {
        finalize(gs);
    }
    gs.winner
}

/// Horizon-limited rollout after `Action::Pass`; returns `Some(winner)` if the
/// game ended or reached `MAX_TURNS`, or `None` at an earlier horizon.
pub(crate) fn play_out_after_pass_until<P0: Policy, P1: Policy>(
    gs: &mut GameState,
    pidx: usize,
    a0: &P0,
    a1: &P1,
    turn_limit: i32,
) -> Option<usize> {
    if gs.winner.is_none() {
        end_phase(gs, pidx, a0, a1);
        if gs.skip_opponent_turn_owner == Some(pidx) {
            gs.skip_opponent_turn_owner = None;
            gs.active_player = pidx;
        } else {
            gs.active_player = 1 - pidx;
        }
    }
    continue_loop_until(gs, a0, a1, turn_limit.min(MAX_TURNS));
    if gs.turn_number >= MAX_TURNS && gs.winner.is_none() {
        finalize(gs);
    }
    gs.winner
}

/// Advance one tree-search step from `(gs, pidx)` taking `act`.
/// Non-Pass actions call `apply_action_eval`; `Action::Pass` runs `end_phase`,
/// hands priority to the next active player (honoring extra turns), increments
/// `turn_number` (finalizing at `MAX_TURNS`), and runs the next `draw_phase`.
pub(crate) fn step_tree_action(gs: &mut GameState, pidx: usize, act: Action) {
    if act != Action::Pass {
        apply_action_eval(gs, pidx, act);
        return;
    }
    if gs.winner.is_some() {
        return;
    }
    let hp = crate::agents::HeuristicPolicy;
    end_phase(gs, pidx, &hp, &hp);
    if gs.winner.is_some() {
        return;
    }
    if gs.skip_opponent_turn_owner == Some(pidx) {
        gs.skip_opponent_turn_owner = None;
        gs.active_player = pidx;
    } else {
        gs.active_player = 1 - pidx;
    }
    if gs.turn_number >= MAX_TURNS {
        finalize(gs);
        return;
    }
    gs.turn_number += 1;
    let next = gs.active_player;
    draw_phase(gs, next, &hp, &hp);
}

#[inline]
fn continue_loop<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1, _fresh: bool) {
    continue_loop_until(gs, a0, a1, MAX_TURNS);
}

fn continue_loop_until<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1, turn_limit: i32) {
    while gs.winner.is_none() && gs.turn_number < turn_limit {
        gs.turn_number += 1;
        let pidx = gs.active_player;
        draw_phase(gs, pidx, a0, a1);
        if gs.winner.is_some() {
            break;
        }
        action_phase(gs, pidx, a0, a1);
        if gs.winner.is_some() {
            break;
        }
        end_phase(gs, pidx, a0, a1);
        if gs.skip_opponent_turn_owner == Some(pidx) {
            gs.skip_opponent_turn_owner = None;
            gs.active_player = pidx;
        } else {
            gs.active_player = 1 - pidx;
        }
    }
}

fn finalize(gs: &mut GameState) {
    if gs.winner.is_none() {
        gs.winner = Some(if gs.players[0].vitality > gs.players[1].vitality {
            0
        } else if gs.players[1].vitality > gs.players[0].vitality {
            1
        } else if gs.players[0].main_deck.len() >= gs.players[1].main_deck.len() {
            0
        } else {
            1
        });
    }
}

/// Test-only helper: run just the mulligan/setup (grants P2 Prismatic Crystal).
#[doc(hidden)]
pub fn play_out_setup_for_test(gs: &mut GameState) {
    struct Keep;
    impl Policy for Keep {
        fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
    }
    setup_mulligan(gs, &Keep, &Keep);
}

fn setup_mulligan<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) {
    for (pidx, count) in [(0usize, 5usize), (1usize, 6usize)] {
        for _ in 0..count {
            if let Some(c) = gs.players[pidx].main_deck.first().cloned() {
                gs.players[pidx].main_deck.remove(0);
                gs.players[pidx].hand.push(c);
            }
        }
        let toss: Vec<usize> = if pidx == 0 {
            a0.mulligan(gs, pidx)
        } else {
            a1.mulligan(gs, pidx)
        };
        if !toss.is_empty() {
            let mut tossed: Vec<CardInst> = Vec::new();
            let mut kept: Vec<CardInst> = Vec::new();
            let tset: std::collections::HashSet<usize> = toss.into_iter().collect();
            for (i, c) in gs.players[pidx].hand.drain(..).enumerate() {
                if tset.contains(&i) {
                    tossed.push(c);
                } else {
                    kept.push(c);
                }
            }
            let n = tossed.len();
            gs.players[pidx].main_deck.extend(tossed);
            let deck = &mut gs.players[pidx].main_deck;
            gs.rng.shuffle(deck);
            for _ in 0..n {
                if let Some(c) = gs.players[pidx].main_deck.first().cloned() {
                    gs.players[pidx].main_deck.remove(0);
                    kept.push(c);
                }
            }
            gs.players[pidx].hand = kept;
        }
    }
    // v9+ going-second Prismatic Crystal token.
    if gs.flags.p2_prismatic_crystal {
        let id = Card::PrismaticCrystal;
        let uid = gs.new_uid();
        gs.players[1].hand.push(CardInst { uid, id, owner: 1, wither_penalty: 0 });
    }
}

pub(crate) fn draw_phase<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, a0: &P0, a1: &P1) {
    {
        let p = &mut gs.players[pidx];
        p.floating_colored = 0;
        p.floating_neutral = 0;
        p.sources_tapped = 0;
        p.hero_tapped = false;
        p.hero_attacks_this_turn = 0;
        for pt in p.board.iter_mut() {
            pt.tapped = false;
            pt.attacked_this_turn = 0;
            if !pt.is_asleep() {
                pt.summoning_sick = false;
            }
        }
        for pt in p.board.iter_mut() {
            if pt.slumber_counters > 0 {
                pt.slumber_counters -= 1;
                if pt.slumber_counters == 0 {
                    pt.summoning_sick = true;
                }
            }
        }
    }
    if gs.players[pidx].skip_next_draw {
        gs.players[pidx].skip_next_draw = false;
    } else {
        gs.draw_card(pidx);
        if gs.winner.is_some() {
            return;
        }
    }
    let p = &mut gs.players[pidx];
    if p.source_deck_remaining > 0 && p.sources_total < 10 {
        p.source_deck_remaining -= 1;
        p.sources_total += 1;
    }
    // Lightning Arena: draw-phase damage/pay/destroy choice.
    if gs.arena.as_ref().map(|a| a.id == Card::Lightning).unwrap_or(false) && gs.winner.is_none() {
        let opt = if pidx == 0 {
            a0.lightning_option(gs, pidx)
        } else {
            a1.lightning_option(gs, pidx)
        };
        match opt {
            1 if gs.can_pay(pidx, 0, 2) => {
                gs.pay_cost(pidx, 0, 2);
            }
            2 => {
                gs.apply_hero_damage_with(pidx, 12, a0, a1);
                if gs.winner.is_none() {
                    if let Some(old) = gs.arena.take() {
                        let uid = gs.new_uid();
                        gs.move_to_graveyard(
                            old.owner,
                            CardInst {
                                uid,
                                id: old.id,
                                owner: old.owner,
                                wither_penalty: 0,
                            },
                        );
                    }
                }
            }
            _ => {
                gs.apply_hero_damage_with(pidx, 2, a0, a1);
            }
        }
    }
}

fn action_phase<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, a0: &P0, a1: &P1) {
    let mut actions = Vec::with_capacity(24);
    for _ in 0..40 {
        if gs.winner.is_some() {
            return;
        }
        legal_actions_into(gs, pidx, &mut actions);
        if actions.len() == 1 {
            // Only Pass available.
            return;
        }
        let choice = if pidx == 0 {
            a0.choose_action(gs, pidx, &actions)
        } else {
            a1.choose_action(gs, pidx, &actions)
        };
        let act = actions[choice.min(actions.len() - 1)];
        if act == Action::Pass {
            return;
        }
        apply_action(gs, pidx, act, a0, a1);
    }
}

fn end_phase<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, a0: &P0, a1: &P1) {
    // Evanescent patrons die.
    loop {
        let i = gs.players[pidx]
            .board
            .iter()
            .position(|p| p.has_keyword(Keywords::EVANESCENT));
        match i {
            Some(i) => gs.destroy_patron(pidx, i),
            None => break,
        }
    }
    for pt in gs.players[pidx].board.iter_mut() {
        pt.temp_keywords = 0;
    }
    let tn = gs.turn_number;
    gs.players[pidx].playable_exile.retain(|(_, t)| *t > tn);
    // Tick own nodes.
    let mut expired: Vec<CardId> = Vec::new();
    gs.players[pidx].nodes.retain_mut(|n| {
        if n.duration > 0 {
            n.duration -= 1;
            if n.duration == 0 {
                expired.push(n.id);
                return false;
            }
        }
        true
    });
    for id in expired {
        let uid = gs.new_uid();
        gs.move_to_graveyard(pidx, CardInst { uid, id, owner: pidx, wither_penalty: 0 });
    }
    // Hand size enforcement.
    // Hand size: 10 normally, or #sources under Warped Reality arena.
    let max_hand = if gs.arena.as_ref().map(|a| a.id == Card::WarpedReality).unwrap_or(false) {
        gs.players[pidx].sources_total as usize
    } else {
        10
    };
    if gs.players[pidx].hand.len() > max_hand {
        let n = gs.players[pidx].hand.len() - max_hand;
        let disc = if pidx == 0 {
            a0.discards(gs, pidx, n)
        } else {
            a1.discards(gs, pidx, n)
        };
        let dset: std::collections::HashSet<usize> = disc.into_iter().take(n).collect();
        let mut removed: Vec<CardInst> = Vec::new();
        let mut kept: Vec<CardInst> = Vec::new();
        for (i, c) in gs.players[pidx].hand.drain(..).enumerate() {
            if dset.contains(&i) {
                removed.push(c);
            } else {
                kept.push(c);
            }
        }
        gs.players[pidx].hand = kept;
        for c in removed {
            gs.move_to_graveyard(pidx, c);
        }
    }
}

/// Add one action per legal choice of card to exile for a cast.
fn exile_cast_actions(gs: &GameState, pidx: usize, idx: usize, id: CardId, from_exile: bool, out: &mut Vec<Action>) {
    let p = &gs.players[pidx];
    let make = |ex: ExileCost| {
        if from_exile {
            Action::PlayExile { exile_idx: idx, target_uid: 0, target_pidx: -1, target_kind: 0, mode: 0, alt_mode: 0, exile: Some(ex) }
        } else {
            Action::play_with_cost(idx, Some(ex))
        }
    };
    for (i, card) in p.hand.iter().enumerate() {
        if from_exile || i != idx {
            out.push(make(ExileCost::Hand(card.uid)));
        }
    }
    if id != Card::AlphaDefender {
        return;
    }
    let board_uids = p.board.iter().filter(|pt| !pt.def().immune_exile_obliterate).map(|pt| pt.uid)
        .chain(p.weapon.iter().map(|w| w.uid))
        .chain(p.nodes.iter().chain(&p.runes).map(|pm| pm.uid))
        .chain(gs.arena.iter().filter(|a| a.owner == pidx).map(|a| a.uid));
    out.extend(board_uids.map(|uid| make(ExileCost::Board(uid))));
}

/// Pay a board exile cost. A patron's controller can pay with it, but the
/// exiled card goes to its owner. A token leaves play without becoming a card.
pub(crate) fn exile_from_board(gs: &mut GameState, pidx: usize, uid: u32) -> bool {
    let p = &mut gs.players[pidx];
    let (id, owner, wither_penalty) = if let Some(i) = p.board.iter().position(|pt| pt.uid == uid) {
        if p.board[i].def().immune_exile_obliterate {
            return false;
        }
        let pt = p.board.remove(i);
        (pt.id, pt.owner, 0)
    } else if p.weapon.as_ref().is_some_and(|w| w.uid == uid) {
        let w = p.weapon.take().unwrap();
        (w.id, w.owner, w.wither_penalty)
    } else {
        let perm = if let Some(i) = p.nodes.iter().position(|n| n.uid == uid) {
            p.nodes.remove(i)
        } else if let Some(i) = p.runes.iter().position(|r| r.uid == uid) {
            p.runes.remove(i)
        } else if gs.arena.as_ref().is_some_and(|a| a.uid == uid && a.owner == pidx) {
            gs.arena.take().unwrap()
        } else {
            return false;
        };
        (perm.id, perm.owner, 0)
    };
    if !card_def(id).is_token {
        gs.move_to_exile(owner, CardInst { uid, id, owner, wither_penalty });
    }
    true
}

/// Validate and pay at cast time, in both the main and response paths. A
/// failed cast leaves mana and zones unchanged; a countered cast keeps its costs paid.
fn pay_card_cast(
    gs: &mut GameState, pidx: usize, mut hand_idx: usize, exile: Option<ExileCost>, alt_mode: u8,
) -> Option<CardInst> {
    let c = gs.players[pidx].hand.get(hand_idx)?;
    let (col, gray) = hand_cast_cost(gs, pidx, c.id, alt_mode)?;
    if !gs.can_pay(pidx, col, gray) {
        return None;
    }
    match (c.id, exile) {
        (Card::Repress, Some(ExileCost::Hand(_))) => {}
        (Card::AlphaDefender, Some(_)) if gs.in_attack_step => {}
        (Card::Repress | Card::AlphaDefender, _) | (_, Some(_)) => return None,
        (_, None) => {}
    }
    match exile {
        Some(ExileCost::Hand(uid)) => {
            let i = gs.players[pidx].hand.iter().enumerate()
                .position(|(i, c)| i != hand_idx && c.uid == uid)?;
            let cost = gs.players[pidx].hand.remove(i);
            if !cost.def().is_token {
                gs.move_to_exile(cost.owner, cost);
            }
            hand_idx -= usize::from(i < hand_idx);
        }
        Some(ExileCost::Board(uid)) if !exile_from_board(gs, pidx, uid) => return None,
        _ => {}
    }
    gs.pay_cost(pidx, col, gray);
    Some(gs.players[pidx].hand.remove(hand_idx))
}

fn main_window(gs: &GameState, pidx: usize) -> bool {
    !gs.in_attack_step && gs.stack.is_empty() && gs.active_player == pidx
}

/// Timing for a proposed cast, including card-specific overrides. Only spells
/// are affected by Shifting Entropy; Timeline Remnant covers all plays.
pub(crate) fn legal_cast_speed(gs: &GameState, pidx: usize, id: CardId) -> Option<u8> {
    if gs.winner.is_some() {
        return None;
    }
    let d = card_def(id);
    let base = gs.overrides.get(&id).and_then(|o| o.speed).unwrap_or_else(|| {
        if id == Card::FlashOfKnowledge && pidx != gs.active_player {
            2
        } else {
            speed_code(d.speed)
        }
    });
    let speed = if d.kind == Kind::Spell {
        gs.effective_speed(pidx, base)
    } else if gs.has_timeline_remnant(1 - pidx) {
        0
    } else {
        base
    };
    if (id == Card::AlphaDefender && (!gs.in_attack_step || speed != 2))
        || (id == Card::SandMonster && (pidx == gs.active_player || speed != 2))
        || (speed != 2 && instant_pending(gs))
    {
        return None;
    }
    let legal = match speed {
        0 => main_window(gs, pidx),
        1 => pidx == gs.active_player || gs.in_attack_step || !gs.stack.is_empty(),
        2 => pidx == gs.active_player || gs.in_attack_step || !gs.stack.is_empty(),
        _ => false,
    };
    legal.then_some(speed)
}

pub(crate) fn hand_cast_cost(gs: &GameState, pidx: usize, id: CardId, alt_mode: u8) -> Option<(i32, i32)> {
    let cost = gs.card_cost(pidx, id);
    match (id, alt_mode) {
        (Card::DisplacedWarrior, 1) => Some((1, 0)),
        (Card::GreedyGoblin, 2) => Some((cost.0, cost.1 + 1)),
        (Card::FlashOfKnowledge, 0) if pidx != gs.active_player => Some((1, 0)),
        (_, 0) => Some(cost),
        _ => None,
    }
}

fn valid_target(gs: &GameState, caster: usize, id: CardId, t: TargetInfo) -> bool {
    if id == Card::Dispell {
        return t.kind == STACK_PERMANENT_TARGET && gs.stack.iter().any(|item| item.uid == t.uid && is_dispell_target(item));
    }
    if id == Card::SandMonster {
        return t.kind == STACK_SPELL_TARGET && gs.stack.iter().any(|item| {
            item.uid == t.uid && item.is_spell && !item.negated
        });
    }
    if id == Card::TimePassage {
        if (gs.players[caster].main_deck.len() as i32) < gs.flags.time_passage_min_deck {
            return false;
        }
        if t.mode == 0 { return t.kind == 0; }
        if t.mode != 1 { return false; }
        if t.kind == 2 { return matches!(t.pidx, 0 | 1); }
    }
    if id == Card::Retrospection {
        return t.kind == 7
            && gs.players[caster]
                .graveyard
                .iter()
                .any(|c| c.uid == t.uid && c.def().kind == Kind::Spell);
    }
    if id == Card::ShacklingChains {
        if t.kind != 1 {
            return false;
        }
        let targets = [t.uid, t.extra[0], t.extra[1]];
        if targets[0] == targets[1] || targets[0] == targets[2] || targets[1] == targets[2] {
            return false;
        }
        return targets.iter().all(|&uid| {
            gs.find_patron(uid)
                .is_some_and(|(p, i)| gs.players[p].board[i].can_be_targeted_by_spell(false))
        });
    }
    if id == Card::Banish && t.kind != 1 {
        let Some(p) = usize::try_from(t.pidx).ok().and_then(|i| gs.players.get(i)) else { return false };
        return match t.kind {
            3 => p.weapon.as_ref().is_some_and(|w| w.uid == t.uid),
            4 => p.nodes.iter().any(|n| n.uid == t.uid),
            5 => gs.arena.as_ref().is_some_and(|a| a.uid == t.uid && a.owner == p.idx),
            6 => p.runes.iter().any(|r| r.uid == t.uid),
            _ => false,
        };
    }
    if !matches!(
        id,
        Card::Scorn
            | Card::FlameSpear
            | Card::Decapitate
            | Card::ManaSlice
            | Card::Banish
            | Card::AncientProphecy
            | Card::TimePassage
            | Card::Fossilize
    ) {
        return true;
    }
    let Some((p, i)) = gs.find_patron(t.uid).filter(|_| t.kind == 1) else { return false };
    let pt = &gs.players[p].board[i];
    pt.can_be_targeted_by_spell(id == Card::Fossilize) && match id {
        Card::Scorn => p == caster,
        Card::Decapitate => pt.is_damaged() && !pt.def().immune_exile_obliterate,
        Card::Banish => !pt.def().immune_exile_obliterate,
        Card::Fossilize => pt.is_asleep(),
        _ => true,
    }
}

fn junk_golem_gy_cost(gs: &GameState) -> (i32, i32, i32) {
    match gs.flags.junk_golem_gy_cost {
        5 => (0, 4, 1),
        4 => (0, 4, 0),
        _ => (0, 0, 0),
    }
}

fn push_card_plays(gs: &GameState, pidx: usize, idx: usize, id: CardId, from_exile: bool, out: &mut Vec<Action>) {
    if legal_cast_speed(gs, pidx, id).is_none() {
        return;
    }
    let p = &gs.players[pidx];
    let make_plain = |target_uid: u32, target_pidx: i32, target_kind: u8, mode: u8, alt_mode: u8| {
        if from_exile {
            Action::PlayExile { exile_idx: idx, target_uid, target_pidx, target_kind, mode, alt_mode, exile: None }
        } else {
            Action::PlayCard { hand_idx: idx, target_uid, target_pidx, target_kind, mode, alt_mode, exile: None }
        }
    };
    let alt = match id { Card::DisplacedWarrior => 1, Card::GreedyGoblin => 2, _ => 0 };
    if alt != 0 && hand_cast_cost(gs, pidx, id, alt).is_some_and(|(col, gray)| gs.can_pay(pidx, col, gray)) {
        out.push(make_plain(0, -1, 0, 0, alt));
    }
    let (col, gray) = hand_cast_cost(gs, pidx, id, 0).unwrap();
    if !gs.can_pay(pidx, col, gray) {
        return;
    }
    match id {
        Card::Dispell => {
            for item in gs.stack.iter().rev().filter(|item| is_dispell_target(item)) {
                out.push(make_plain(item.uid, item.controller as i32, STACK_PERMANENT_TARGET, 0, 0));
            }
        }
        Card::SandMonster => {
            for item in gs.stack.iter().rev().filter(|item| item.is_spell && !item.negated) {
                out.push(make_plain(item.uid, item.controller as i32, STACK_SPELL_TARGET, 0, 0));
            }
        }
        Card::AlphaDefender | Card::Repress => exile_cast_actions(gs, pidx, idx, id, from_exile, out),
        Card::Retrospection => {
            let mut seen_ids = Vec::new();
            for sp in &p.graveyard {
                if sp.def().kind == Kind::Spell && sp.id != Card::Retrospection && !seen_ids.contains(&sp.id) {
                    seen_ids.push(sp.id);
                    out.push(make_plain(sp.uid, pidx as i32, 7, 0, 0));
                }
            }
        }
        Card::ShacklingChains if !from_exile => {
            // Collect spell-targetable patrons (own Chained Dragon first, then enemy patrons, then other friendly).
            let mut cands: Vec<u32> = Vec::new();
            for pt in &p.board {
                if pt.id == Card::ChainedDragon && pt.can_be_targeted_by_spell(false) {
                    cands.push(pt.uid);
                }
            }
            for pt in &gs.players[1 - pidx].board {
                if pt.can_be_targeted_by_spell(false) {
                    cands.push(pt.uid);
                }
            }
            for pt in &p.board {
                if pt.can_be_targeted_by_spell(false) && !cands.contains(&pt.uid) {
                    cands.push(pt.uid);
                }
            }
            if cands.len() >= 3 {
                cands.truncate(7);
                for a in 0..cands.len() {
                    for b in (a + 1)..cands.len() {
                        for c in (b + 1)..cands.len() {
                            out.push(Action::PlayShackling {
                                hand_idx: idx,
                                targets: [cands[a], cands[b], cands[c]],
                            });
                        }
                    }
                }
            }
        }
        Card::Scorn | Card::FlameSpear | Card::Decapitate | Card::ManaSlice | Card::Banish | Card::AncientProphecy | Card::TimePassage | Card::Fossilize => {
            let mode = u8::from(id == Card::TimePassage);
            for side in [1 - pidx, pidx] {
                let target = &gs.players[side];
                for pt in &target.board {
                    let ti = TargetInfo { uid: pt.uid, pidx: side as i32, kind: 1, mode, extra: [0, 0] };
                    if valid_target(gs, pidx, id, ti) {
                        out.push(make_plain(pt.uid, if mode == 1 { side as i32 } else { -1 }, 1, mode, 0));
                    }
                }
                if id == Card::TimePassage && (p.main_deck.len() as i32) >= gs.flags.time_passage_min_deck {
                    out.push(make_plain(0, side as i32, 2, 1, 0));
                } else if id == Card::Banish {
                    for (uid, kind) in target.weapon.iter().map(|w| (w.uid, 3))
                        .chain(target.nodes.iter().map(|n| (n.uid, 4)))
                        .chain(gs.arena.iter().filter(|a| a.owner == side).map(|a| (a.uid, 5)))
                        .chain(target.runes.iter().map(|r| (r.uid, 6))) {
                        out.push(make_plain(uid, side as i32, kind, 0, 0));
                    }
                }
            }
            if id == Card::TimePassage && valid_target(gs, pidx, id, TargetInfo::default()) {
                out.push(make_plain(0, -1, 0, 0, 0));
            }
        }
        _ => out.push(make_plain(0, -1, 0, 0, 0)),
    }
}

fn card_actions(gs: &GameState, pidx: usize, out: &mut Vec<Action>) {
    let p = &gs.players[pidx];
    for (i, c) in p.hand.iter().enumerate() {
        push_card_plays(gs, pidx, i, c.id, false, out);
    }
    for (i, (c, exp_turn)) in p.playable_exile.iter().enumerate() {
        if *exp_turn >= gs.turn_number {
            push_card_plays(gs, pidx, i, c.id, true, out);
        }
    }
    if main_window(gs, pidx) {
        if let Some(gy_idx) = p.graveyard.iter().position(|c| c.id == Card::JunkGolem) {
            let (col, gray, extra_tap) = junk_golem_gy_cost(gs);
            if gs.can_pay_extra(pidx, col, gray, extra_tap) {
                out.push(Action::PlayGraveyard { gy_idx });
            }
        }
    }
}

/// Enumerate legal main-phase actions into `out` (reusing caller storage; Pass is always index 0).
pub fn legal_actions_into(gs: &GameState, pidx: usize, out: &mut Vec<Action>) {
    out.clear();
    out.push(Action::Pass);
    if gs.winner.is_some() || !main_window(gs, pidx) { return; }
    card_actions(gs, pidx, out);
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let any_attacker = p.board.iter().any(|pt| pt.can_attack() && pt.current_attack(gs) > 0);
    let can_hero = p.weapon.as_ref().map(|w| w.id == Card::Kingslayer || p.hero_attacks_this_turn == 0).unwrap_or(false);
    if any_attacker || can_hero {
        out.push(Action::Attack { attacker_set: 0 });
    }
    // Sand Spear / Vindicator weapon: hero can solo-attack a specific enemy patron.
    if can_hero {
        let w = p.weapon.as_ref().unwrap();
        if w.has_keyword(Keywords::VINDICATOR) {
            for et in gs.players[opp].board.iter() {
                if et.can_be_forced_to_block() {
                    out.push(Action::HeroAttackPatron { target_uid: et.uid });
                }
            }
        }
    }
    // Activated tap abilities (mana dorks + Fruit tap-heal).
    for pt in p.board.iter() {
        if pt.is_asleep() || pt.tapped {
            continue;
        }
        match pt.id {
            Card::ScarletDefect | Card::FarmerOfThePrairie | Card::ChromaticGolem => {
                out.push(Action::ActivateAbility { patron_uid: pt.uid });
            }
            Card::FruitOfEternality => {
                if gs.players[pidx].vitality < gs.flags.hero_heal_cap {
                    out.push(Action::ActivateAbility { patron_uid: pt.uid });
                }
            }
            _ => {}
        }
    }
}

/// Enumerate legal main-phase actions (Pass is always index 0).
pub fn legal_actions(gs: &GameState, pidx: usize) -> Vec<Action> {
    let mut out = Vec::with_capacity(24);
    legal_actions_into(gs, pidx, &mut out);
    out
}

/// Apply a chosen action, mutating state. Card effects dispatch via hooks.
pub fn apply_action(gs: &mut GameState, pidx: usize, act: Action, a0: &dyn Policy, a1: &dyn Policy) {
    apply_action_mono(gs, pidx, act, &a0, &a1);
}

#[inline]
fn apply_action_mono<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, act: Action, a0: &P0, a1: &P1) {
    match act {
        Action::Pass => {}
        Action::PlayCard { .. } => { cast_hand_card(gs, pidx, act, false, a0, a1); }
        Action::PlayExile { .. } => { cast_exile_card(gs, pidx, act, false, a0, a1); }
        Action::PlayGraveyard { gy_idx } => { cast_graveyard_card(gs, pidx, gy_idx, a0, a1); }
        Action::PlayShackling { hand_idx, targets } => { cast_shackling_card(gs, pidx, hand_idx, targets, false, a0, a1); }
        _ if !main_window(gs, pidx) || gs.winner.is_some() => {}
        Action::Attack { .. } => {
            run_attack_step(gs, pidx, a0, a1);
        }
        Action::HeroAttackPatron { target_uid } => {
            hero_attack_patron(gs, pidx, target_uid, a0, a1);
        }
        Action::ActivateAbility { patron_uid } => {
            activate_ability(gs, pidx, patron_uid, false, a0, a1);
        }
    }
}

/// Hero solo-attacks an enemy patron via a Vindicator weapon (Sand Spear).
/// First Strike / Slumber-on-hit (Sand Spear) apply. Spends 1 durability.
fn hero_attack_patron<P0: Policy, P1: Policy>(
    gs: &mut GameState, atk: usize, target_uid: u32, a0: &P0, a1: &P1,
) {
    if gs.winner.is_some() || gs.players[atk].weapon.is_none() || gs.players[atk].hero_attacks_this_turn != 0 {
        return;
    }
    let def = 1 - atk;
    let (tp, _ti) = match gs.find_patron(target_uid) {
        Some(x) if x.0 == def => x,
        _ => return,
    };
    let w = gs.players[atk].weapon.as_ref().unwrap();
    let (w_atk, w_fs, is_sand_spear) = (w.attack, w.has_keyword(Keywords::FIRST_STRIKE), w.id == Card::SandSpear);
    let info = AttackerInfo { uid: 0, is_hero: true, attack: w_atk, keywords: w.def().keywords.0, vitality: 0, blocker_uid: Some(target_uid) };
    gs.players[atk].hero_attacks_this_turn += 1;
    gs.in_attack_step = true;
    // The solo action already chose its Vindicator blocker. A response can
    // remove that blocker, but cannot add another one to this attack.
    combat_window(gs, atk, &[info], false, a0, a1);
    resolve_stack(gs, a0, a1);
    if gs.players[atk].weapon.is_none() || gs.winner.is_some() {
        gs.in_attack_step = false;
        return;
    }
    if gs.find_patron(target_uid).is_none_or(|(p, i)| p != def || gs.players[p].board[i].is_asleep()) {
        gs.apply_hero_damage_with(def, w_atk, a0, a1);
        spend_weapon_durability(gs, atk);
        gs.in_attack_step = false;
        return;
    }
    let blk_dmg = gs.find_patron(target_uid).map(|(p, i)| gs.players[p].board[i].current_attack(gs)).unwrap_or(0);
    if w_fs {
        combat_damage_to_patron(gs, tp, target_uid, w_atk, atk, false, a0, a1);
        // Sand Spear procs Slumber(2) immediately on strike, before retaliation.
        if is_sand_spear {
            let alive = gs.find_patron(target_uid).map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep()).unwrap_or(false);
            if alive {
                gs.grant_slumber(def, target_uid, 2);
            }
        }
        let alive = gs.find_patron(target_uid).map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep()).unwrap_or(false);
        if alive && gs.winner.is_none() {
            gs.apply_hero_damage_with(atk, blk_dmg, a0, a1);
        }
    } else {
        combat_damage_to_patron(gs, tp, target_uid, w_atk, atk, false, a0, a1);
        if is_sand_spear {
            let alive = gs.find_patron(target_uid).map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep()).unwrap_or(false);
            if alive {
                gs.grant_slumber(def, target_uid, 2);
            }
        }
        if gs.winner.is_none() {
            gs.apply_hero_damage_with(atk, blk_dmg, a0, a1);
        }
    }
    // Durability.
    spend_weapon_durability(gs, atk);
    gs.check_deaths();
    gs.in_attack_step = false;
}

/// Activated tap abilities: mana dorks and Fruit of Eternality's heal.
fn ability_speed(gs: &GameState, pidx: usize, id: CardId) -> Option<u8> {
    match id {
        Card::ScarletDefect | Card::FarmerOfThePrairie => {
            if gs.has_timeline_remnant(1 - pidx) {
                main_window(gs, pidx).then_some(0)
            } else {
                (gs.active_player == pidx || gs.in_attack_step || !gs.stack.is_empty()).then_some(2)
            }
        }
        Card::ChromaticGolem | Card::FruitOfEternality if main_window(gs, pidx) => Some(0),
        _ => None,
    }
}

fn activate_ability<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, uid: u32, responding: bool, a0: &P0, a1: &P1) -> bool {
    let Some((p, i)) = gs.find_patron(uid) else { return false };
    let patron = &gs.players[p].board[i];
    if p != pidx || patron.is_asleep() || patron.tapped { return false; }
    let id = patron.id;
    let Some(speed) = ability_speed(gs, pidx, id) else { return false };
    gs.players[p].board[i].tapped = true;
    let item = StackItem {
        uid: gs.new_uid(), controller: pidx, is_spell: false, negated: false,
        kind: StackKind::Ability(id, uid), card: None, target_uid: 0, target_pidx: -1,
        target_kind: 0, mode: 0, alt_mode: 0, cast_speed: speed, extra_targets: [0, 0],
    };
    if responding { gs.stack.push(item); }
    else { push_card_and_maybe_resolve(gs, pidx, item, a0, a1); }
    true
}

/// Optional attack-step plays. Fast plays stay pending until damage; Instants
/// can change which patrons exist before blockers are assigned.
fn combat_window<P0: Policy, P1: Policy>(
    gs: &mut GameState, atk: usize, attackers: &[AttackerInfo], before_blockers: bool, a0: &P0, a1: &P1,
) -> bool {
    if !a0.allows_interrupts() && !a1.allows_interrupts() {
        return false;
    }
    let mut acted = false;
    let def = 1 - atk;
    let mut actions = Vec::new();
    let mut next = if before_blockers { atk } else { def };
    let mut passes = 0;
    for _ in 0..40 {
        if passes == 2 || gs.winner.is_some() { break; }
        let pidx = next;
        next = 1 - pidx;
        actions.clear();
        actions.push(Action::Pass);
        card_actions(gs, pidx, &mut actions);
        actions.extend(gs.players[pidx].board.iter().filter(|p| {
            !p.is_asleep() && !p.tapped && ability_speed(gs, pidx, p.id) == Some(2)
        }).map(|p| Action::ActivateAbility { patron_uid: p.uid }));
        let live_attackers;
        let visible = if acted {
            live_attackers = attackers.iter().copied().filter(|a| {
                if a.is_hero { gs.players[atk].weapon.is_some() } else {
                    gs.find_patron(a.uid).is_some_and(|(p, i)| p == atk && !gs.players[p].board[i].is_asleep())
                }
            }).collect::<Vec<_>>();
            live_attackers.as_slice()
        } else { attackers };
        let policy: &dyn Policy = if pidx == 0 { a0 } else { a1 };
        let dispell = dispell_response(gs, pidx, policy);
        let choice = if actions.len() == 1 || dispell.is_some() { 0 }
        else if pidx == 0 { a0.choose_combat_play(gs, pidx, visible, before_blockers, &actions) }
        else { a1.choose_combat_play(gs, pidx, visible, before_blockers, &actions) };
        if dispell.or_else(|| actions.get(choice).copied()).is_some_and(|act| response_action(gs, pidx, act, a0, a1)) {
            acted = true;
            passes = 0;
        } else if instant_pending(gs) {
            next = resolve_instant_stack(gs, 0, a0, a1);
            passes = 0;
        } else if before_blockers {
            // Only ordinary passes count. Leave any Fast plays pending for
            // the post-blocker window, even after two consecutive passes.
            passes += 1;
        } else if gs.stack.is_empty() {
            if pidx == def { break; }
        } else {
            passes += 1;
        }
    }
    acted
}

/// Faithful combat. Attacker sends all profitable ready attackers + armed hero;
/// Vindicator/Feeble forced blocks are assigned by the attacker, remaining
/// blocks by the defender's policy. Damage resolves left-to-right with First
/// Strike, simultaneous damage, Cleaving (both directions), Enrage triggers,
/// weapon durability, and Sand Spear's post-attack Slumber.
fn run_attack_step<P0: Policy, P1: Policy>(gs: &mut GameState, atk: usize, a0: &P0, a1: &P1) {
    if gs.winner.is_some() {
        return;
    }
    let def = 1 - atk;
    gs.in_attack_step = true;

    // --- Declare attackers (by uid), sending only PROFITABLE attackers ---
    // Mirrors Python's _try_attack_step selectivity: evasive bodies always swing;
    // otherwise only attack if unblocked damage lands, we trade up, or we can go
    // wide past their blockers. Defensive/utility bodies are held when we're the
    // deck under pressure (control / tempo decks don't throw away blockers).
    let h0 = gs.hardened_amount();
    let opp_ready_atk: i32 = gs.players[def].board.iter()
        .filter(|p| !p.is_asleep()).map(|p| (p.current_attack(gs) - h0).max(0)).sum();
    let be_cautious = gs.players[atk].vitality <= opp_ready_atk + 4;
    let n_blockers = gs.players[def].board.iter().filter(|p| p.can_block()).count();
    let n_ready = gs.players[atk].board.iter().filter(|p| p.can_attack() && p.current_attack(gs) > 0).count();
    let ready_uids: Vec<u32> = gs.players[atk]
        .board
        .iter()
        .filter(|p| p.can_attack() && p.current_attack(gs) > 0)
        .filter(|p| should_send_attacker(gs, atk, def, p, be_cautious, n_blockers, n_ready, h0))
        .map(|p| p.uid)
        .collect();

    // attacker entries: (is_hero, uid)
    let mut attackers: Vec<(bool, u32)> = Vec::new();
    for uid in ready_uids {
        // tap + mark attacked
        if let Some((p, i)) = gs.find_patron(uid) {
            gs.players[p].board[i].tapped = true;
            gs.players[p].board[i].attacked_this_turn += 1;
        }
        // Scarlet Outrider on-attack trigger.
        if gs.find_patron(uid).is_some_and(|(p, i)| gs.players[p].board[i].id == Card::ScarletOutrider) {
            let drawn = gs.draw_card(atk);
            if drawn.is_some() && gs.winner.is_none() {
                let cost = if gs.flags.outrider_cost_is_drawn {
                    gs.players[atk].hand.last().map(|c| gs.printed_total_cost(c.id)).unwrap_or(4)
                } else {
                    4
                };
                let pay = if atk == 0 { a0.outrider_pay(gs, atk, cost) } else { a1.outrider_pay(gs, atk, cost) };
                if pay {
                    let dealt = gs.apply_hero_damage_with(atk, cost, a0, a1);
                    if gs.winner.is_none() && (dealt > 0 || cost == 0 || gs.hardened_amount() > 0) {
                        if let Some((p, i)) = gs.find_patron(uid) {
                            gs.players[p].board[i].temp_keywords |= Keywords::FIRST_STRIKE;
                            if gs.flags.outrider_bonus_cleaving {
                                gs.players[p].board[i].temp_keywords |= Keywords::CLEAVING;
                            }
                        }
                    }
                }
            }
        }
        attackers.push((false, uid));
    }
    let hero_can = gs.players[atk].weapon.as_ref().map(|w| w.id == Card::Kingslayer || gs.players[atk].hero_attacks_this_turn == 0).unwrap_or(false);
    if hero_can {
        // Crimson Stained Axe self-damage to attack.
        if gs.players[atk].weapon.as_ref().unwrap().id == Card::CrimsonStainedAxe {
            gs.apply_hero_damage_with(atk, gs.flags.axe_self_dmg, a0, a1);
            if gs.winner.is_some() {
                gs.in_attack_step = false;
                return;
            }
        }
        gs.players[atk].hero_attacks_this_turn += 1;
        attackers.push((true, 0));
    }
    if attackers.is_empty() || gs.winner.is_some() {
        gs.in_attack_step = false;
        return;
    }

    // --- Build attacker descriptors for the defender ---
    let descr = |gs: &GameState, &(is_hero, uid): &(bool, u32)| -> AttackerInfo {
        if is_hero {
            let w = gs.players[atk].weapon.as_ref().unwrap();
            AttackerInfo { uid: 0, is_hero: true, attack: w.attack, keywords: w.def().keywords.0, vitality: 0, blocker_uid: None }
        } else {
            let (p, i) = gs.find_patron(uid).unwrap();
            let pt = &gs.players[p].board[i];
            AttackerInfo {
                uid,
                is_hero: false,
                attack: pt.current_attack(gs),
                keywords: pt.def().keywords.0 | pt.temp_keywords,
                vitality: pt.vitality,
                blocker_uid: None,
            }
        }
    };
    let mut infos: Vec<AttackerInfo> = attackers.iter().map(|a| descr(gs, a)).collect();
    // --- Forced blocks: Vindicator attacker or Feeble blocker ---
    // assignments[attacker_index] = Some(blocker_uid)
    let mut assignments: Vec<Option<u32>> = vec![None; attackers.len()];
    let mut used_blockers: std::collections::HashSet<u32> = std::collections::HashSet::new();
    // Simple attacker policy for forced blocks:
    // 1) Each Vindicator attacker forces the highest-threat legal enemy patron.
    // 2) Feeble blockers may be pulled onto any non-Menacing patron attacker
    //    that kills them safely and survives (matching Python's choose_forced_blocks).
    for (k, info) in infos.iter().enumerate() {
        let is_vind = info.keywords & Keywords::VINDICATOR != 0;
        let is_men = info.keywords & Keywords::MENACING != 0;
        if is_vind && !is_men {
            // choose best forced target
            let cand = gs.players[def]
                .board
                .iter()
                .filter(|p| p.can_be_forced_to_block() && !used_blockers.contains(&p.uid))
                .max_by_key(|p| p.current_attack(gs) * 2 + p.vitality);
            if let Some(c) = cand {
                assignments[k] = Some(c.uid);
                used_blockers.insert(c.uid);
            }
        }
    }
    let has_feeble = gs.players[def]
        .board
        .iter()
        .any(|p| p.can_be_forced_to_block() && p.has_keyword(Keywords::FEEBLE) && !used_blockers.contains(&p.uid));
    if has_feeble {
        let h_pre = gs.hardened_amount();
        for (k, info) in infos.iter().enumerate() {
            if assignments[k].is_some() || info.is_hero || (info.keywords & Keywords::MENACING != 0) {
                continue;
            }
            let Some((ap, ai)) = gs.find_patron(info.uid) else {
                continue;
            };
            let atk_vit = gs.players[ap].board[ai].vitality;
            let atk_dmg = info.attack;
            let atk_fs = info.keywords & Keywords::FIRST_STRIKE != 0;
            let cand = gs.players[def]
                .board
                .iter()
                .filter(|p| {
                    p.can_be_forced_to_block()
                        && p.has_keyword(Keywords::FEEBLE)
                        && !used_blockers.contains(&p.uid)
                        && p.vitality <= (atk_dmg - h_pre).max(0)
                        && (atk_fs || p.current_attack(gs) < atk_vit + h_pre)
                })
                .max_by_key(|p| p.current_attack(gs) * 2 + p.vitality);
            if let Some(c) = cand {
                assignments[k] = Some(c.uid);
                used_blockers.insert(c.uid);
            }
        }
    }

    for (info, &blocker) in infos.iter_mut().zip(&assignments) {
        info.blocker_uid = blocker;
    }
    if combat_window(gs, atk, &infos, true, a0, a1) {
        // A response can remove a declared attacker, but cannot redeclare it.
        for k in (0..attackers.len()).rev() {
            let (hero, uid) = attackers[k];
            if if hero { gs.players[atk].weapon.is_none() } else {
                !gs.find_patron(uid).is_some_and(|(p, i)| p == atk && !gs.players[p].board[i].is_asleep())
            } {
                attackers.remove(k);
                assignments.remove(k);
            }
        }
        if gs.winner.is_some() {
            gs.in_attack_step = false;
            return;
        }
        used_blockers.clear();
        infos = attackers.iter().map(|a| descr(gs, a)).collect();
        for (info, blocker) in infos.iter_mut().zip(&mut assignments) {
            if let Some(uid) = *blocker {
                if gs.find_patron(uid).is_some_and(|(p, i)| p == def && !gs.players[p].board[i].is_asleep()) {
                    used_blockers.insert(uid);
                    info.blocker_uid = Some(uid);
                } else {
                    *blocker = None;
                }
            }
        }
    }

    // --- Defender's remaining blocks via policy ---
    let def_blocks = if def == 0 { a0.choose_blocks(gs, def, &infos) } else { a1.choose_blocks(gs, def, &infos) };
    for (k, maybe) in def_blocks.into_iter().enumerate() {
        if k >= assignments.len() || assignments[k].is_some() {
            continue;
        }
        if infos[k].keywords & Keywords::MENACING != 0 {
            continue; // can't be blocked
        }
        if let Some(buid) = maybe {
            if used_blockers.contains(&buid) {
                continue;
            }
            if let Some((p, i)) = gs.find_patron(buid) {
                if p == def && gs.players[p].board[i].can_block() {
                    assignments[k] = Some(buid);
                    used_blockers.insert(buid);
                }
            }
        }
    }

    for (info, &blocker) in infos.iter_mut().zip(&assignments) {
        info.blocker_uid = blocker;
    }
    combat_window(gs, atk, &infos, false, a0, a1);
    resolve_stack(gs, a0, a1);
    let h = gs.hardened_amount();
    // --- Resolve combat damage left to right ---
    for k in 0..attackers.len() {
        if gs.winner.is_some() {
            break;
        }
        let (is_hero, a_uid) = attackers[k];
        // The attacking hero can also lose its weapon to an exile cost.
        if is_hero && gs.players[atk].weapon.is_none() {
            continue;
        }
        // Attacker may have died earlier this step.
        if !is_hero && gs.find_patron(a_uid).map(|(p, _)| p != atk).unwrap_or(true) {
            continue;
        }
        if !is_hero && gs.find_patron(a_uid).map(|(p, i)| gs.players[p].board[i].is_asleep()).unwrap_or(true) {
            continue;
        }
        let (atk_dmg, atk_fs, atk_cl) = if is_hero {
            let w = gs.players[atk].weapon.as_ref().unwrap();
            (w.attack, w.has_keyword(Keywords::FIRST_STRIKE), w.has_keyword(Keywords::CLEAVING))
        } else {
            let (p, i) = gs.find_patron(a_uid).unwrap();
            let pt = &gs.players[p].board[i];
            (pt.current_attack(gs), pt.has_keyword(Keywords::FIRST_STRIKE), pt.has_keyword(Keywords::CLEAVING))
        };
        let b_uid = assignments[k];
        let blocker_valid = b_uid
            .and_then(|u| gs.find_patron(u))
            .map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep())
            .unwrap_or(false);

        if !blocker_valid {
            // unblocked -> hero
            gs.apply_hero_damage_with(def, atk_dmg, a0, a1);
        } else {
            let b_uid = b_uid.unwrap();
            let (bp, bi) = gs.find_patron(b_uid).unwrap();
            let blk_dmg = gs.players[bp].board[bi].current_attack(gs);
            if atk_fs {
                // First strike: attacker hits first.
                combat_damage_to_patron(gs, def, b_uid, atk_dmg, atk, atk_cl, a0, a1);
                if is_hero && gs.players[atk].weapon.as_ref().map(|w| w.id == Card::SandSpear).unwrap_or(false) {
                    let alive = gs
                        .find_patron(b_uid)
                        .map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep())
                        .unwrap_or(false);
                    if alive {
                        gs.grant_slumber(def, b_uid, 2);
                    }
                }
                let blocker_alive = gs
                    .find_patron(b_uid)
                    .map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep())
                    .unwrap_or(false);
                if blocker_alive && gs.winner.is_none() {
                    if is_hero {
                        gs.apply_hero_damage_with(atk, blk_dmg, a0, a1);
                    } else {
                        combat_damage_to_patron(gs, atk, a_uid, blk_dmg, def, false, a0, a1);
                    }
                }
            } else {
                // Simultaneous: compute both, apply, then triggers.
                let blk_vit = gs.players[bp].board[bi].vitality;
                let act_to_blk = (atk_dmg - h).max(0);
                let exc_def_hero = if atk_cl { (atk_dmg - (blk_vit + h)).max(0) } else { 0 };
                if is_hero {
                    // hero attacker: blocker takes damage, hero takes retaliation
                    combat_damage_to_patron(gs, def, b_uid, atk_dmg, atk, atk_cl, a0, a1);
                    if gs.players[atk].weapon.as_ref().map(|w| w.id == Card::SandSpear).unwrap_or(false) {
                        let alive = gs
                            .find_patron(b_uid)
                            .map(|(p, i)| p == def && !gs.players[p].board[i].is_asleep())
                            .unwrap_or(false);
                        if alive {
                            gs.grant_slumber(def, b_uid, 2);
                        }
                    }
                    if gs.winner.is_none() {
                        gs.apply_hero_damage_with(atk, blk_dmg, a0, a1);
                    }
                } else {
                    let atk_vit = gs.find_patron(a_uid).map(|(p, i)| gs.players[p].board[i].vitality).unwrap_or(0);
                    let act_to_atk = (blk_dmg - h).max(0);
                    let exc_atk_hero = 0; // blockers don't cleave in this card pool
                    // apply both vitalities first
                    if let Some((p, i)) = gs.find_patron(b_uid) {
                        gs.players[p].board[i].vitality -= act_to_blk;
                    }
                    if let Some((p, i)) = gs.find_patron(a_uid) {
                        gs.players[p].board[i].vitality -= act_to_atk;
                    }
                    // Enrage triggers (blocker then attacker).
                    if atk_dmg > 0 {
                        maybe_enrage(gs, def, b_uid, act_to_blk, a0, a1);
                    }
                    if blk_dmg > 0 {
                        maybe_enrage(gs, atk, a_uid, act_to_atk, a0, a1);
                    }
                    if exc_def_hero > 0 {
                        gs.apply_hero_damage_with(def, exc_def_hero + h, a0, a1);
                    }
                    let _ = (atk_vit, exc_atk_hero);
                    gs.check_deaths();
                }
            }
        }
        // Weapon durability after a hero swing.
        if is_hero {
            spend_weapon_durability(gs, atk);
        }
    }
    gs.check_deaths();
    gs.in_attack_step = false;
}

/// Apply combat damage to a patron (by uid), with Cleaving excess to the
/// controller's opponent hero, and Enrage trigger.
fn combat_damage_to_patron<P0: Policy, P1: Policy>(
    gs: &mut GameState,
    tp: usize,
    uid: u32,
    raw: i32,
    source: usize,
    cleave: bool,
    a0: &P0,
    a1: &P1,
) {
    let h = gs.hardened_amount();
    let (vit_before, is_asleep) = match gs.find_patron(uid) {
        Some((p, i)) => (gs.players[p].board[i].vitality, gs.players[p].board[i].is_asleep()),
        None => return,
    };
    if is_asleep {
        return;
    }
    let actual = (raw - h).max(0);
    if let Some((p, i)) = gs.find_patron(uid) {
        gs.players[p].board[i].vitality -= actual;
    }
    if cleave {
        let excess = (raw - (vit_before + h)).max(0);
        if excess > 0 {
            gs.apply_hero_damage_with(1 - source, excess, a0, a1);
        }
    }
    if actual > 0 || h > 0 {
        maybe_enrage(gs, tp, uid, actual, a0, a1);
    }
    gs.check_deaths();
}

fn maybe_enrage<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, uid: u32, dmg: i32, a0: &P0, a1: &P1) {
    let trig = gs
        .find_patron(uid)
        .map(|(p, i)| p == pidx && gs.players[p].board[i].has_keyword(Keywords::ENRAGE))
        .unwrap_or(false);
    if trig {
        let id = gs.find_patron(uid).map(|(p, i)| gs.players[p].board[i].id).unwrap();
        card_hooks(id).on_enrage(gs, pidx, uid, dmg, a0, a1);
    }
}

/// A revealed Rune pauses the damage event, not just its enclosing spell.
/// Its pending stack entry prevents a second reveal while it stays in play.
fn reveal_death_ward<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, dmg: i32, a0: &P0, a1: &P1) -> bool {
    let Some(rune) = gs.players[pidx].runes.iter().find(|r| {
        r.id == Card::DeathWard && !gs.stack.iter().any(|item| item.kind == StackKind::RevealRune(r.uid))
    }).cloned() else { return false };
    let policy: &dyn Policy = if pidx == 0 { a0 } else { a1 };
    if !policy.reveal_death_ward(gs, pidx, dmg) { return false; }
    let floor = gs.stack.len();
    let item = StackItem {
        uid: gs.new_uid(), controller: pidx, is_spell: false, negated: false,
        kind: StackKind::RevealRune(rune.uid), card: Some(CardInst { uid: rune.uid, id: rune.id, owner: rune.owner, wither_penalty: 0 }),
        target_uid: 0, target_pidx: -1, target_kind: 0, mode: 0, alt_mode: 0, cast_speed: 0, extra_targets: [0, 0],
    };
    gs.stack.push(item);
    if a0.allows_interrupts() || a1.allows_interrupts() {
        open_response_window(gs, pidx, floor + 1, a0, a1);
    }
    while gs.stack.len() > floor + 1 && gs.winner.is_none() {
        resolve_top(gs, a0, a1);
    }
    let prevented = !gs.stack[floor].negated;
    gs.stack.truncate(floor);
    if let Some(pos) = gs.players[pidx].runes.iter().position(|r| r.uid == rune.uid) {
        gs.players[pidx].runes.remove(pos);
        gs.move_to_graveyard(rune.owner, CardInst { uid: rune.uid, id: rune.id, owner: rune.owner, wither_penalty: 0 });
    }
    prevented
}

fn spend_weapon_durability(gs: &mut GameState, pidx: usize) {
    if let Some(w) = gs.players[pidx].weapon.as_mut() {
        w.durability -= 1;
        if w.durability <= 0 { destroy_weapon(gs, pidx); }
    }
}

/// Breakage and replacement are both destruction; exile bypasses this path.
fn destroy_weapon(gs: &mut GameState, pidx: usize) {
    let Some(w) = gs.players[pidx].weapon.take() else { return };
    let mut card = CardInst { uid: w.uid, id: w.id, owner: w.owner, wither_penalty: w.wither_penalty };
    if w.has_keyword(Keywords::WITHER) {
        card.wither_penalty += 1;
        if w.attack <= 1 {
            gs.move_to_exile(w.owner, card);
        } else {
            gs.players[w.owner].hand.push(card);
        }
    } else {
        gs.move_to_graveyard(w.owner, card);
    }
}

// ===================== Stack subsystem =====================
// The main stack resolves as a batch. Instants occupy a suffix that resolves
// on one pass, returning priority to the player who opened it.

use crate::state::{StackItem, StackKind};

/// Push a card onto the stack as a PlayCard item (cost already paid, card already
/// removed from its zone by the caller). Then open a response window and, if this
/// began from an empty stack on the initiator's turn outside combat, resolve.
fn push_card_and_maybe_resolve<P0: Policy, P1: Policy>(
    gs: &mut GameState,
    pidx: usize,
    item: StackItem,
    a0: &P0,
    a1: &P1,
) {
    let both_silent = !a0.allows_interrupts() && !a1.allows_interrupts();
    let was_empty = gs.stack.is_empty();
    if was_empty && !gs.in_attack_step && both_silent {
        resolve_stack_item(gs, item, a0, a1);
        gs.check_deaths();
        return;
    }
    gs.stack.push(item);
    if !both_silent {
        open_response_window(gs, pidx, 0, a0, a1);
    }
    if was_empty && !gs.in_attack_step {
        resolve_stack(gs, a0, a1);
    }
}

const STACK_SPELL_TARGET: u8 = 8;
const STACK_PERMANENT_TARGET: u8 = 9;

fn is_dispell_target(item: &StackItem) -> bool {
    !item.negated && item.card.as_ref().is_some_and(|c| {
        matches!(c.def().spell_subtype, SpellSubtype::Node | SpellSubtype::Arena | SpellSubtype::Rune)
    })
}

fn instant_pending(gs: &GameState) -> bool {
    gs.stack.last().is_some_and(|item| item.cast_speed == 2)
}

/// One pass resolves the Instant suffix, never the underlying main stack.
/// Capture the opener before resolving: it might be negated or voided.
fn resolve_instant_stack<P0: Policy, P1: Policy>(gs: &mut GameState, floor: usize, a0: &P0, a1: &P1) -> usize {
    let first = gs.stack.iter().rposition(|item| item.cast_speed != 2).map_or(0, |i| i + 1).max(floor);
    let opener = gs.stack[first].controller;
    while gs.stack.len() > first && gs.winner.is_none() {
        resolve_top(gs, a0, a1);
    }
    opener
}

fn dispell_response(gs: &GameState, pidx: usize, policy: &dyn Policy) -> Option<Action> {
    if !policy.allows_interrupts() { return None; }
    let top = gs.stack.last()?;
    if top.controller == pidx || !is_dispell_target(top) { return None; }
    let hand_idx = gs.players[pidx].hand.iter().position(|c| c.id == Card::Dispell)?;
    legal_cast_speed(gs, pidx, Card::Dispell)?;
    let (col, gray) = hand_cast_cost(gs, pidx, Card::Dispell, 0)?;
    (gs.can_pay(pidx, col, gray) && policy.cast_dispell(gs, pidx, top.card.as_ref()?.id))
        .then(|| Action::play_at(hand_idx, top.uid, top.controller as i32, STACK_PERMANENT_TARGET, 0))
}

/// Give the policy a chance to reopen priority immediately before a spell
/// resolves. Keep the interrupted spell below the new Instant response window.
fn offer_sand_interrupt<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) {
    let Some(top) = gs.stack.last() else { return };
    if top.negated || !top.is_spell { return; }
    let Some(spell) = top.card.as_ref() else { return };
    let pidx = 1 - top.controller;
    let policy: &dyn Policy = if pidx == 0 { a0 } else { a1 };
    if !policy.allows_interrupts() || gs.has_timeline_remnant(top.controller) { return; }
    let Some(hand_idx) = gs.players[pidx].hand.iter().position(|c| c.id == Card::SandMonster) else { return };
    let (col, gray) = gs.card_cost(pidx, Card::SandMonster);
    if !gs.can_pay(pidx, col, gray) || !policy.sand_monster(gs, pidx, spell.id) { return; }
    let (target_uid, target_pidx) = (top.uid, top.controller as i32);
    let floor = gs.stack.len();
    let Some(card) = pay_card_cast(gs, pidx, hand_idx, None, 0) else { return };
    let target = TargetInfo { uid: target_uid, pidx: target_pidx, kind: STACK_SPELL_TARGET, ..Default::default() };
    finish_card_cast(gs, pidx, card, 2, target, 0, true, a0, a1);
    open_response_window(gs, pidx, floor, a0, a1);
    while gs.stack.len() > floor && gs.winner.is_none() { resolve_top(gs, a0, a1); }
    // A winning response can leave an item above the interrupted spell.
    gs.stack.truncate(floor);
}

fn response_action<P0: Policy, P1: Policy>(gs: &mut GameState, pidx: usize, act: Action, a0: &P0, a1: &P1) -> bool {
    match act {
        Action::PlayCard { .. } => cast_hand_card(gs, pidx, act, true, a0, a1),
        Action::PlayExile { .. } => cast_exile_card(gs, pidx, act, true, a0, a1),
        Action::PlayShackling { hand_idx, targets } => cast_shackling_card(gs, pidx, hand_idx, targets, true, a0, a1),
        Action::ActivateAbility { patron_uid } => activate_ability(gs, pidx, patron_uid, true, a0, a1),
        _ => false,
    }
}

/// `floor` keeps suspended plays visible to responses but prevents an
/// Instant pass from resolving them as part of the interrupt window.
fn open_response_window<P0: Policy, P1: Policy>(gs: &mut GameState, initiator: usize, floor: usize, a0: &P0, a1: &P1) {
    let mut next = 1 - initiator;
    let mut passes = 0;
    for _ in 0..40 {
        if passes == 2 || gs.winner.is_some() { break; }
        let policy: &dyn Policy = if next == 0 { a0 } else { a1 };
        let resp = dispell_response(gs, next, policy).or_else(|| policy.respond_to_stack(gs, next));
        if resp.is_some_and(|act| response_action(gs, next, act, a0, a1)) {
            next = 1 - next;
            passes = 0;
        } else if gs.stack.len() > floor && instant_pending(gs) {
            next = resolve_instant_stack(gs, floor, a0, a1);
            passes = 0;
        } else {
            next = 1 - next;
            passes += 1;
        }
    }
}

fn finish_card_cast<P0: Policy, P1: Policy>(
    gs: &mut GameState,
    pidx: usize,
    c: CardInst,
    speed: u8,
    ti: TargetInfo,
    alt_mode: u8,
    responding: bool,
    a0: &P0,
    a1: &P1,
) {
    let d = c.def();
    if matches!(c.id, Card::MindScramble | Card::Banish) {
        for pt in gs.players[pidx].board.iter_mut().filter(|p| p.id == Card::ManabornCentipede && !p.is_asleep()) {
            pt.plus_counters += 1;
            pt.max_vitality += 1;
            pt.vitality += 1;
        }
    }
    let item = StackItem {
        uid: gs.new_uid(), controller: pidx, is_spell: d.kind == Kind::Spell,
        negated: false, kind: StackKind::PlayCard, card: Some(c),
        target_uid: ti.uid, target_pidx: ti.pidx, target_kind: ti.kind, mode: ti.mode, alt_mode,
        cast_speed: speed,
        extra_targets: ti.extra,
    };
    if responding {
        gs.stack.push(item);
    } else {
        push_card_and_maybe_resolve(gs, pidx, item, a0, a1);
    }
}

/// Common cast path: direct, combat and stack response plays all check the
/// same timing, targets and costs. The caller owns any open response loop.
fn cast_hand_card<P0: Policy, P1: Policy>(
    gs: &mut GameState, pidx: usize, act: Action, responding: bool, a0: &P0, a1: &P1,
) -> bool {
    let Action::PlayCard { hand_idx, target_uid, target_pidx, target_kind, mode, alt_mode, exile } = act else { return false };
    let Some(c) = gs.players[pidx].hand.get(hand_idx) else { return false };
    let c_id = c.id;
    let Some(speed) = legal_cast_speed(gs, pidx, c_id) else { return false };
    let target = TargetInfo { uid: target_uid, pidx: target_pidx, kind: target_kind, mode, extra: [0, 0] };
    if !valid_target(gs, pidx, c_id, target) { return false; }
    let Some(c) = pay_card_cast(gs, pidx, hand_idx, exile, alt_mode) else { return false };
    finish_card_cast(gs, pidx, c, speed, target, alt_mode, responding, a0, a1);
    true
}

fn cast_exile_card<P0: Policy, P1: Policy>(
    gs: &mut GameState, pidx: usize, act: Action, responding: bool, a0: &P0, a1: &P1,
) -> bool {
    let Action::PlayExile { exile_idx, target_uid, target_pidx, target_kind, mode, alt_mode, exile } = act else { return false };
    let Some((c_id, c_uid, exp_turn)) = gs.players[pidx].playable_exile.get(exile_idx).map(|(c, t)| (c.id, c.uid, *t)) else {
        return false;
    };
    if exp_turn < gs.turn_number {
        return false;
    }
    let Some(speed) = legal_cast_speed(gs, pidx, c_id) else { return false };
    let target = TargetInfo { uid: target_uid, pidx: target_pidx, kind: target_kind, mode, extra: [0, 0] };
    if !valid_target(gs, pidx, c_id, target) { return false; }
    let Some((col, gray)) = hand_cast_cost(gs, pidx, c_id, alt_mode) else { return false };
    if !gs.can_pay(pidx, col, gray) { return false; }
    match (c_id, exile) {
        (Card::Repress, Some(ExileCost::Hand(_))) => {}
        (Card::AlphaDefender, Some(_)) if gs.in_attack_step => {}
        (Card::Repress | Card::AlphaDefender, _) | (_, Some(_)) => return false,
        (_, None) => {}
    }
    match exile {
        Some(ExileCost::Hand(uid)) => {
            let Some(i) = gs.players[pidx].hand.iter().position(|c| c.uid == uid) else { return false };
            let cost = gs.players[pidx].hand.remove(i);
            if !cost.def().is_token {
                gs.move_to_exile(cost.owner, cost);
            }
        }
        Some(ExileCost::Board(uid)) if !exile_from_board(gs, pidx, uid) => return false,
        _ => {}
    }
    gs.pay_cost(pidx, col, gray);
    let (c, _) = gs.players[pidx].playable_exile.remove(exile_idx);
    gs.players[pidx].exile.retain(|ec| ec.uid != c_uid);
    finish_card_cast(gs, pidx, c, speed, target, alt_mode, responding, a0, a1);
    true
}

fn cast_graveyard_card<P0: Policy, P1: Policy>(
    gs: &mut GameState, pidx: usize, gy_idx: usize, a0: &P0, a1: &P1,
) -> bool {
    let Some(c_id) = gs.players[pidx].graveyard.get(gy_idx).filter(|c| c.id == Card::JunkGolem).map(|c| c.id) else {
        return false;
    };
    let Some(speed) = legal_cast_speed(gs, pidx, c_id) else { return false };
    let (col, gray, extra_tap) = junk_golem_gy_cost(gs);
    if !gs.can_pay_extra(pidx, col, gray, extra_tap) {
        return false;
    }
    gs.pay_cost_extra(pidx, col, gray, extra_tap);
    let c = gs.players[pidx].graveyard.remove(gy_idx);
    let prev_len = gs.players[pidx].board.len();
    finish_card_cast(gs, pidx, c, speed, TargetInfo::default(), 0, false, a0, a1);
    if gs.players[pidx].board.len() > prev_len {
        if let Some(pt) = gs.players[pidx].board.last_mut().filter(|pt| pt.id == Card::JunkGolem) {
            pt.exile_on_destroy = true;
        }
    }
    true
}

fn cast_shackling_card<P0: Policy, P1: Policy>(
    gs: &mut GameState, pidx: usize, hand_idx: usize, targets: [u32; 3], responding: bool, a0: &P0, a1: &P1,
) -> bool {
    let Some(c) = gs.players[pidx].hand.get(hand_idx).filter(|c| c.id == Card::ShacklingChains) else {
        return false;
    };
    let Some(speed) = legal_cast_speed(gs, pidx, c.id) else { return false };
    let target = TargetInfo { uid: targets[0], pidx: -1, kind: 1, mode: 0, extra: [targets[1], targets[2]] };
    if !valid_target(gs, pidx, Card::ShacklingChains, target) {
        return false;
    }
    let Some(c) = pay_card_cast(gs, pidx, hand_idx, None, 0) else { return false };
    finish_card_cast(gs, pidx, c, speed, target, 0, responding, a0, a1);
    true
}

fn speed_code(s: Speed) -> u8 {
    match s {
        Speed::Slow => 0,
        Speed::Fast => 1,
        Speed::Instant => 2,
    }
}

/// Resolve the stack LIFO until empty.
fn resolve_stack<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) {
    while !gs.stack.is_empty() && gs.winner.is_none() {
        resolve_top(gs, a0, a1);
    }
}

fn resolve_top<P0: Policy, P1: Policy>(gs: &mut GameState, a0: &P0, a1: &P1) {
    offer_sand_interrupt(gs, a0, a1);
    if gs.winner.is_some() { return; }
    let item = gs.stack.pop().expect("pending stack item");
    if item.negated {
        if let Some(c) = item.card.filter(|c| !c.def().is_token) {
            gs.move_to_graveyard(c.owner, c);
        }
        return;
    }
    resolve_stack_item(gs, item, a0, a1);
    gs.check_deaths();
}

/// Resolve a single stack item (a cast card or an activated ability).
fn resolve_stack_item<P0: Policy, P1: Policy>(gs: &mut GameState, item: StackItem, a0: &P0, a1: &P1) {
    let pidx = item.controller;
    if let StackKind::Ability(id, uid) = item.kind {
        match id {
            Card::FruitOfEternality => { gs.heal_hero(pidx, 3); }
            Card::FarmerOfThePrairie => gs.players[pidx].floating_neutral += 1,
            Card::ChromaticGolem | Card::ScarletDefect => {
                gs.players[pidx].floating_colored += 1;
                if id == Card::ScarletDefect {
                    if let Some((p, i)) = gs.find_patron(uid) { gs.destroy_patron(p, i); }
                }
            }
            _ => unreachable!("unsupported activated ability"),
        }
        return;
    }
    let c = match item.card {
        Some(c) => c,
        None => return,
    };
    let d = card_def(c.id);
    let ti = TargetInfo { uid: item.target_uid, pidx: item.target_pidx, kind: item.target_kind, mode: item.mode, extra: item.extra_targets };
    if !valid_target(gs, pidx, c.id, ti) {
        if !d.is_token { gs.move_to_graveyard(c.owner, c); }
        return;
    }
    match d.kind {
        Kind::Patron => {
            if c.id == Card::SandMonster {
                let target = gs.stack.iter_mut().find(|pending| pending.uid == ti.uid).unwrap();
                target.negated = true;
                let spell = target.card.take().expect("spell on stack");
                if !spell.def().is_token {
                    gs.players[1 - pidx].main_deck.insert(0, spell);
                }
            }
            let pol: &dyn Policy = if pidx == 0 { a0 } else { a1 };
            let uid = gs.summon_patron_with(pidx, c.id, pol);
            if c.id == Card::DisplacedWarrior && item.alt_mode == 1 {
                gs.grant_slumber(pidx, uid, 3);
            } else if c.id == Card::GreedyGoblin && item.alt_mode == 2 {
                gs.draw_card(pidx);
            }
        }
        Kind::Weapon => {
            destroy_weapon(gs, pidx);
            let ov = gs.overrides.get(&c.id).copied().unwrap_or_default();
            let w_atk = ov.attack.unwrap_or(d.attack);
            let dur = ov.durability.unwrap_or(d.durability);
            let w_dur = if c.id == Card::Kingslayer { dur.min(2) } else { dur };
            gs.players[pidx].weapon = Some(Weapon {
                uid: c.uid, id: c.id, owner: pidx,
                attack: (w_atk - c.wither_penalty).max(1),
                durability: w_dur, wither_penalty: c.wither_penalty,
                kw_add: ov.kw_add, kw_remove: ov.kw_remove,
            });
        }
        Kind::Spell if c.id == Card::Dispell => {
            gs.stack.iter_mut().find(|pending| pending.uid == ti.uid).unwrap().negated = true;
            gs.move_to_graveyard(c.owner, c);
        }
        Kind::Spell => match d.spell_subtype {
            SpellSubtype::Node => {
                gs.players[pidx].nodes.push(Permanent { uid: c.uid, id: c.id, owner: pidx,
                    duration: if d.node_duration > 0 { d.node_duration } else { -1 } });
            }
            SpellSubtype::Arena => {
                if let Some(old) = gs.arena.take() {
                    let uid = gs.new_uid();
                    gs.move_to_graveyard(old.owner, CardInst { uid, id: old.id, owner: old.owner, wither_penalty: 0 });
                }
                gs.arena = Some(Permanent { uid: c.uid, id: c.id, owner: pidx, duration: -1 });
            }
            SpellSubtype::Rune => {
                gs.players[pidx].runes.push(Permanent { uid: c.uid, id: c.id, owner: pidx, duration: -1 });
            }
            SpellSubtype::None => {
                // Cast costs and Corrupt triggers were processed before resolution.
                let previous_speed = std::mem::replace(&mut gs.resolving_cast_speed, item.cast_speed);
                card_hooks(c.id).on_resolve(gs, pidx, c.uid, ti, a0, a1);
                gs.resolving_cast_speed = previous_speed;
                // Token spells (Prismatic Crystal) vanish rather than going to the graveyard.
                // Entropic Reversal exiles itself (per card text / flag).
                if d.is_token {
                    // vanish
                } else if c.id == Card::EntropicReversal && gs.flags.entropic_reversal_exiles {
                    gs.move_to_exile(pidx, c);
                } else {
                    gs.move_to_graveyard(pidx, c);
                }
            }
        },
    }
    let _ = (a0, a1);
}

/// Whether a ready attacker should be sent this combat (tactical selectivity,
/// shared by all agents; mirrors Python _try_attack_step). `h` is Hardened.
pub(crate) fn should_send_attacker(
    gs: &GameState,
    atk: usize,
    def: usize,
    p: &crate::state::Patron,
    be_cautious: bool,
    n_blockers: usize,
    n_ready: usize,
    h: i32,
) -> bool {
    let atkv = p.current_attack(gs);
    let eff = (atkv - h).max(0);
    // Evasive bodies always swing (damage gets through or cleaves).
    if p.has_keyword(Keywords::CLEAVING | Keywords::MENACING | Keywords::FIRST_STRIKE) {
        return true;
    }
    // Zero effective damage and not evasive: pointless.
    if eff == 0 {
        return false;
    }
    let opp_hp = gs.players[def].vitality;
    if n_blockers == 0 {
        // Unblocked. Hold back a needed blocker when we're under pressure and the
        // swing isn't lethal (control/tempo caution).
        if be_cautious && p.can_block() && p.vitality >= 3 && opp_hp > atkv {
            return false;
        }
        return true;
    }
    // Blockers present: attack if we can go wide past them, if we trade up, or if
    // no blocker eats us for free.
    if n_ready > n_blockers {
        return true;
    }
    let free_eater = gs.players[def].board.iter().any(|b| {
        b.can_block()
            && (b.current_attack(gs) - h).max(0) >= p.vitality  // kills us
            && eff < b.vitality // and we don't kill it
    });
    !free_eater
}

/// A do-nothing policy for one-step evaluation clones (LinearAgent lookahead).
/// Blocks sensibly (so combat resolves realistically) but never responds/interrupts.
struct NullPolicy;
impl Policy for NullPolicy {
    fn allows_interrupts(&self) -> bool { false }
    fn choose_action(&self, _gs: &GameState, _p: usize, _a: &[Action]) -> usize { 0 }
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[crate::action::AttackerInfo]) -> Vec<Option<u32>> {
        crate::agents::heuristic_block_plan(gs, pidx, attackers)
    }
}

/// Apply one action on a clone for evaluation (no live agents needed).
pub fn apply_action_eval(gs: &mut GameState, pidx: usize, act: Action) {
    let np = NullPolicy;
    apply_action_mono(gs, pidx, act, &np, &np);
}
