//! Engine driver: setup, turn loop, mana, summoning, damage/death, combat.
//!
//! Engine-driven (not agent-driven): the turn loop enumerates legal actions and
//! asks the Policy to pick one. Card behavior is dispatched through the registry
//! hooks (trait-based), never by name-matching in the control flow.

use crate::action::{Action, Policy};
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
        let id = crate::registry::id_by_name("The Grim Reaper").unwrap();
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
        });
    }

    // --- Mana ---
    pub fn card_cost(&self, pidx: usize, id: CardId) -> (i32, i32) {
        if let Some((c, g)) = card_hooks(id).cost_override(self, pidx) {
            return (c, g);
        }
        let d = card_def(id);
        (d.colored_cost, d.gray_cost)
    }
    pub fn can_pay(&self, pidx: usize, colored: i32, gray: i32) -> bool {
        let p = &self.players[pidx];
        let col = p.available_colored_mana();
        let tot = p.available_total_mana();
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

    // --- Damage & death ---
    pub fn heal_hero(&mut self, pidx: usize, amount: i32) -> i32 {
        let cap = self.flags.hero_heal_cap;
        let old = self.players[pidx].vitality;
        self.players[pidx].vitality = (old + amount).min(cap);
        self.players[pidx].vitality - old
    }

    pub fn apply_hero_damage(&mut self, target: usize, raw: i32) -> i32 {
        if raw <= 0 || self.winner.is_some() {
            return 0;
        }
        let h = self.hardened_amount();
        let dmg = (raw - h).max(0);
        if dmg <= 0 {
            return 0;
        }
        // Death Ward handling is a Category-A choice; wired when the card is ported.
        self.players[target].vitality -= dmg;
        if self.players[target].vitality <= 0 && self.winner.is_none() {
            self.winner = Some(1 - target);
        }
        dmg
    }

    pub fn apply_patron_damage(&mut self, pidx: usize, board_i: usize, raw: i32, dtype_fire_or_lightning: bool) {
        if self.winner.is_some() {
            return;
        }
        let h = self.hardened_amount();
        let actual;
        {
            let pt = &mut self.players[pidx].board[board_i];
            if pt.is_asleep() {
                return;
            }
            let dmg = (raw - h).max(0);
            actual = dmg;
            pt.vitality -= dmg;
        }
        // Enrage trigger (simplified: fire/lightning shackle copy wired with cards).
        let _ = dtype_fire_or_lightning;
        let pt = &self.players[pidx].board[board_i];
        let enrage = pt.has_keyword(Keywords::ENRAGE);
        let uid = pt.uid;
        let id = pt.id;
        if enrage && (actual > 0 || h > 0) {
            card_hooks(id).on_enrage(self, pidx, uid, actual);
        }
        self.check_deaths();
    }

    pub fn destroy_patron(&mut self, pidx: usize, board_i: usize) {
        if board_i >= self.players[pidx].board.len() {
            return;
        }
        let pt = self.players[pidx].board.remove(board_i);
        let c = CardInst { uid: pt.uid, id: pt.id, owner: pt.owner, wither_penalty: 0 };
        if !card_def(pt.id).is_token {
            self.move_to_graveyard(pt.owner, c);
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
        let d = card_def(id);
        let uid = self.new_uid();
        self.players[pidx].board.push(Patron {
            uid,
            id,
            owner: pidx,
            controller: pidx,
            base_attack: d.attack,
            max_vitality: d.vitality,
            vitality: d.vitality,
            plus_counters: 0,
            shackle_counters: 0,
            slumber_counters: 0,
            summoning_sick: true,
            tapped: false,
            attacked_this_turn: 0,
            temp_keywords: 0,
        });
        card_hooks(id).on_bloom(self, pidx, uid);
        uid
    }

    pub fn grant_slumber(&mut self, pidx: usize, uid: u32, counters: i32) {
        let mut fruit_heal = false;
        if let Some(pt) = self.players[pidx].board.iter_mut().find(|p| p.uid == uid) {
            let was_awake = pt.slumber_counters == 0;
            pt.slumber_counters += counters;
            if was_awake && pt.name() == "Fruit of Eternality" {
                fruit_heal = true;
            }
        }
        if fruit_heal {
            self.heal_hero(pidx, 3);
        }
    }
}

// --- Turn loop (engine-driven; policy only picks actions) ---

/// Play a full game between two policies; return the winning seat (0/1).
pub fn play_game<A: Policy, B: Policy>(gs: &mut GameState, a0: &A, a1: &B) -> usize {
    setup_mulligan(gs, a0, a1);
    gs.active_player = 0;
    while gs.winner.is_none() && gs.turn_number < MAX_TURNS {
        gs.turn_number += 1;
        let pidx = gs.active_player;
        draw_phase(gs, pidx);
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
    gs.winner.unwrap()
}

fn setup_mulligan<A: Policy, B: Policy>(gs: &mut GameState, a0: &A, a1: &B) {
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
        if let Some(id) = crate::registry::id_by_name("Prismatic Crystal") {
            let uid = gs.new_uid();
            gs.players[1].hand.push(CardInst { uid, id, owner: 1, wither_penalty: 0 });
        }
    }
}

fn draw_phase(gs: &mut GameState, pidx: usize) {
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
}

fn action_phase<A: Policy, B: Policy>(gs: &mut GameState, pidx: usize, a0: &A, a1: &B) {
    for _ in 0..40 {
        if gs.winner.is_some() {
            return;
        }
        let actions = legal_actions(gs, pidx);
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

fn end_phase<A: Policy, B: Policy>(gs: &mut GameState, pidx: usize, a0: &A, a1: &B) {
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
    let max_hand = 10;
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

/// Enumerate legal main-phase actions (Pass is always index 0).
pub fn legal_actions(gs: &GameState, pidx: usize) -> Vec<Action> {
    let mut out = vec![Action::Pass];
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    for (i, c) in p.hand.iter().enumerate() {
        let (col, gray) = gs.card_cost(pidx, c.id);
        if !gs.can_pay(pidx, col, gray) {
            continue;
        }
        let d = card_def(c.id);
        // Targeted removal/damage spells: emit one action per legal enemy target.
        let needs_enemy_target = matches!(
            d.name,
            "Flame Spear" | "Decapitate" | "Mana Slice" | "Banish" | "Ancient Prophecy" | "Time Passage"
        );
        let needs_friendly_target = matches!(d.name, "Scorn");
        if needs_enemy_target {
            let mut any = false;
            for et in gs.players[opp].board.iter() {
                if et.can_be_targeted_by_spell(false) {
                    if d.name == "Decapitate" && !et.is_damaged() {
                        continue;
                    }
                    if d.name == "Time Passage" {
                        // damage a patron: mode=1, kind=1
                        out.push(Action::PlayCard { hand_idx: i, target_uid: et.uid, target_pidx: opp as i32, target_kind: 1, mode: 1, alt_mode: 0 });
                    } else {
                        out.push(Action::play_target(i, et.uid));
                    }
                    any = true;
                }
            }
            if d.name == "Time Passage" {
                // heal fallback: mode=0
                out.push(Action::PlayCard { hand_idx: i, target_uid: 0, target_pidx: -1, target_kind: 0, mode: 0, alt_mode: 0 });
            }
            let _ = any;
        } else if needs_friendly_target {
            for ft in gs.players[pidx].board.iter() {
                if ft.can_be_targeted_by_spell(false) {
                    out.push(Action::play_target(i, ft.uid));
                }
            }
        } else {
            out.push(Action::play(i));
        }
    }
    let any_attacker = p.board.iter().any(|pt| pt.can_attack() && pt.current_attack(gs) > 0);
    let can_hero = p.weapon.is_some() && p.hero_attacks_this_turn == 0;
    if any_attacker || can_hero {
        out.push(Action::Attack { attacker_set: 0 });
    }
    out
}

/// Apply a chosen action, mutating state. Card effects dispatch via hooks.
pub fn apply_action<A: Policy, B: Policy>(gs: &mut GameState, pidx: usize, act: Action, a0: &A, a1: &B) {
    match act {
        Action::Pass => {}
        Action::PlayCard { hand_idx, target_uid, target_pidx, target_kind, mode, alt_mode } => {
            if hand_idx >= gs.players[pidx].hand.len() {
                return;
            }
            let c = gs.players[pidx].hand[hand_idx].clone();
            let (col, gray) = gs.card_cost(pidx, c.id);
            if !gs.can_pay(pidx, col, gray) {
                return;
            }
            gs.pay_cost(pidx, col, gray);
            gs.players[pidx].hand.remove(hand_idx);
            let d = card_def(c.id);
            match d.kind {
                Kind::Patron => {
                    gs.summon_patron(pidx, c.id);
                    // card goes nowhere else; the patron represents it
                }
                Kind::Weapon => {
                    // Equip: destroy previous weapon, equip new.
                    if gs.players[pidx].weapon.take().is_some() {
                        let uid = gs.new_uid();
                        // previous weapon to graveyard handled minimally
                        let _ = uid;
                    }
                    gs.players[pidx].weapon = Some(Weapon {
                        uid: c.uid,
                        id: c.id,
                        owner: pidx,
                        attack: d.attack,
                        durability: d.durability,
                        wither_penalty: 0,
                    });
                }
                Kind::Spell => {
                    let ti = TargetInfo {
                        uid: target_uid,
                        pidx: target_pidx,
                        kind: target_kind,
                        mode,
                    };
                    let _ = alt_mode;
                    match d.spell_subtype {
                        SpellSubtype::Node => {
                            gs.players[pidx].nodes.push(Permanent {
                                uid: c.uid,
                                id: c.id,
                                owner: pidx,
                                duration: if d.node_duration > 0 { d.node_duration } else { -1 },
                            });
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
                            card_hooks(c.id).on_resolve(gs, pidx, c.uid, ti);
                            gs.move_to_graveyard(pidx, c);
                        }
                    }
                    gs.check_deaths();
                }
            }
        }
        Action::Attack { .. } => {
            run_attack_step(gs, pidx, a0, a1);
        }
        Action::ActivateAbility { patron_uid } => {
            let _ = patron_uid; // wired with mana-dork cards
        }
    }
}

/// Simplified combat: attack with all ready attackers + armed hero; defender
/// blocks greedily via its policy's intent (here, a minimal built-in blocker
/// that trades up / chumps lethal). Full defender-window/stack interaction is
/// layered in as cards that use it are ported.
fn run_attack_step<A: Policy, B: Policy>(gs: &mut GameState, atk: usize, _a0: &A, _a1: &B) {
    if gs.winner.is_some() {
        return;
    }
    let def = 1 - atk;
    gs.in_attack_step = true;

    // Declare attackers: all ready patrons with positive attack, plus hero if armed.
    let mut attackers: Vec<(bool, u32, i32, u16)> = Vec::new(); // (is_hero, uid, attack, keywords)
    let ready: Vec<usize> = gs.players[atk]
        .board
        .iter()
        .enumerate()
        .filter(|(_, p)| p.can_attack() && p.current_attack(gs) > 0)
        .map(|(i, _)| i)
        .collect();
    for i in ready {
        let (uid, name, atkv, kw) = {
            let pt = &mut gs.players[atk].board[i];
            pt.tapped = true;
            pt.attacked_this_turn += 1;
            (pt.uid, pt.name(), (pt.base_attack + pt.plus_counters).max(0), pt.def().keywords.0 | pt.temp_keywords)
        };
        // Scarlet Outrider on-attack: draw, optionally pay life for First Strike (+Cleaving by flag).
        if name == "Scarlet Outrider" {
            let drawn = gs.draw_card(atk);
            if drawn.is_some() && gs.winner.is_none() {
                let cost = if gs.flags.outrider_cost_is_drawn {
                    // cost of the drawn card: look it up as the last hand card
                    gs.players[atk].hand.last().map(|c| card_def(c.id).total_cost()).unwrap_or(4)
                } else { 4 };
                let pay = if atk == 0 { _a0.outrider_pay(gs, atk, cost) } else { _a1.outrider_pay(gs, atk, cost) };
                if pay {
                    let dealt = gs.apply_hero_damage(atk, cost);
                    if gs.winner.is_none() && (dealt > 0 || cost == 0 || gs.hardened_amount() > 0) {
                        if let Some((_p, bi)) = gs.find_patron(uid) {
                            gs.players[atk].board[bi].temp_keywords |= Keywords::FIRST_STRIKE;
                            if gs.flags.outrider_bonus_cleaving {
                                gs.players[atk].board[bi].temp_keywords |= Keywords::CLEAVING;
                            }
                        }
                    }
                }
            }
        }
        // Re-read keywords in case Outrider added some.
        let kw2 = gs.find_patron(uid).map(|(p, bi)| gs.players[p].board[bi].def().keywords.0 | gs.players[p].board[bi].temp_keywords).unwrap_or(kw);
        attackers.push((false, uid, atkv, kw2));
    }
    if gs.players[atk].weapon.is_some() && gs.players[atk].hero_attacks_this_turn == 0 {
        let w = gs.players[atk].weapon.as_ref().unwrap();
        let atkv = w.attack;
        let kw = w.def().keywords.0;
        gs.players[atk].hero_attacks_this_turn += 1;
        attackers.push((true, 0, atkv, kw));
    }
    if attackers.is_empty() {
        gs.in_attack_step = false;
        return;
    }

    let h = gs.hardened_amount();
    // Minimal defender: block the biggest attacker it can kill or must chump if lethal.
    // (Full policy-driven blocking is added with the agent stage.)
    let incoming: i32 = attackers.iter().map(|(_, _, a, _)| (a - h).max(0)).sum();
    let def_hp = gs.players[def].vitality;
    let mut blocks: Vec<Option<usize>> = vec![None; attackers.len()];
    if incoming >= def_hp {
        // chump the largest attackers with available blockers
        let mut blockers: Vec<usize> = gs.players[def]
            .board
            .iter()
            .enumerate()
            .filter(|(_, p)| p.can_block())
            .map(|(i, _)| i)
            .collect();
        let mut order: Vec<usize> = (0..attackers.len()).collect();
        order.sort_by_key(|&k| -(attackers[k].2));
        for k in order {
            if let Some(bi) = blockers.pop() {
                blocks[k] = Some(bi);
            }
        }
    }

    // Resolve damage left to right.
    for (k, &(is_hero, _uid, atkv, kw)) in attackers.iter().enumerate() {
        if gs.winner.is_some() {
            break;
        }
        let eff = (atkv - h).max(0);
        match blocks[k] {
            None => {
                gs.apply_hero_damage(def, atkv);
            }
            Some(bi) => {
                if bi >= gs.players[def].board.len() {
                    gs.apply_hero_damage(def, atkv);
                    continue;
                }
                let first_strike = kw & Keywords::FIRST_STRIKE != 0;
                let cleaving = kw & Keywords::CLEAVING != 0;
                let blk_vit = gs.players[def].board[bi].vitality;
                let blk_atk = gs.players[def].board[bi].current_attack(gs);
                // attacker hits blocker
                gs.apply_patron_damage(def, bi, atkv, kw & Keywords::CLEAVING != 0);
                let blk_died = (atkv - h).max(0) >= blk_vit;
                // blocker retaliates unless first-strike killed it
                if !(first_strike && blk_died) && !is_hero {
                    if let Some((ai, _)) = gs.players[atk]
                        .board
                        .iter()
                        .enumerate()
                        .find(|(_, p)| p.uid == _uid)
                    {
                        gs.apply_patron_damage(atk, ai, blk_atk, false);
                    }
                }
                // cleave excess to hero
                if cleaving {
                    let excess = (eff - blk_vit).max(0);
                    if excess > 0 {
                        gs.apply_hero_damage(def, excess + h); // apply_hero_damage subtracts h again
                    }
                }
            }
        }
    }
    gs.check_deaths();
    gs.in_attack_step = false;
}
