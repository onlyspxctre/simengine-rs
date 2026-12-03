//! Card behavior hooks. One impl per card that does something; vanilla cards
//! keep the default no-op. Faithful to `card_game.tex` and `engine.py`.
//! Registered in `registry_data.rs`.

use crate::action::Policy;
use crate::registry::{CardHooks, TargetInfo};
use crate::state::*;
use crate::types::*;

// ---------------- helpers ----------------

fn board_idx(gs: &GameState, uid: u32) -> Option<(usize, usize)> {
    gs.find_patron(uid)
}

// ---------------- Legion spells ----------------

pub struct Flurry;
impl CardHooks for Flurry {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        _pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        // 1 damage to everything (both heroes + all patrons).
        for oidx in 0..2 {
            let n = gs.players[oidx].board.len();
            for i in 0..n {
                if i < gs.players[oidx].board.len() && !gs.players[oidx].board[i].has_keyword(Keywords::SPELLGUARD) {
                    gs.apply_patron_damage_with(oidx, i, 1, false, a0, a1);
                }
            }
            gs.apply_hero_damage(oidx, 1);
        }
    }
}

pub struct Decapitate;
impl CardHooks for Decapitate {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        _pidx: usize,
        _uid: u32,
        t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        if let Some((pidx, i)) = board_idx(gs, t.uid) {
            let pt = &gs.players[pidx].board[i];
            if pt.can_be_targeted_by_spell(false) && pt.is_damaged() {
                gs.obliterate_patron(pidx, i);
            }
        }
    }
}

pub(crate) const FLAME_SPEAR_DAMAGE: i32 = 5;

pub struct FlameSpear;
impl CardHooks for FlameSpear {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if !gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                return;
            }
            let h = gs.hardened_amount();
            let vit = gs.players[tp].board[i].vitality;
            gs.apply_patron_damage_with(tp, i, FLAME_SPEAR_DAMAGE, true, a0, a1);
            let eff = (FLAME_SPEAR_DAMAGE - h).max(0);
            let excess = (eff - vit).max(0);
            if excess > 0 {
                // Cleaving always hits the caster's opponent, even on a friendly target.
                let opp = 1 - pidx;
                gs.apply_hero_damage(opp, excess + h);
            }
        }
    }
}

pub struct SpoilsOfWar;
impl CardHooks for SpoilsOfWar {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let has_damaged = gs.players[pidx].board.iter().any(|p| p.is_damaged());
        gs.draw_card(pidx);
        if has_damaged {
            gs.draw_card(pidx);
        }
    }
}

pub struct Scorn;
impl CardHooks for Scorn {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        // Deal 6 to a friendly patron to draw a card.
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if tp == pidx {
                gs.apply_patron_damage_with(tp, i, 6, false, a0, a1);
                gs.draw_card(pidx);
            }
        }
    }
}

pub struct ShacklingChains;
impl CardHooks for ShacklingChains {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        _pidx: usize,
        _uid: u32,
        t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let targets = [t.uid, t.extra[0], t.extra[1]];
        if targets[0] == targets[1] || targets[0] == targets[2] || targets[1] == targets[2] {
            return;
        }
        let mut locs = [(0usize, 0usize); 3];
        for (idx, &uid) in targets.iter().enumerate() {
            let Some((tp, i)) = board_idx(gs, uid) else {
                return;
            };
            if !gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                return;
            }
            locs[idx] = (tp, i);
        }
        for (tp, i) in locs {
            gs.players[tp].board[i].shackle_counters += 1;
        }
    }
}

// ---------------- Legion patron enrage/bloom ----------------

pub struct ScarletVanguard;
impl CardHooks for ScarletVanguard {
    fn on_enrage(
        &self,
        gs: &mut GameState,
        pidx: usize,
        uid: u32,
        _dmg: i32,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        gs.draw_card(pidx);
        let vind = gs.flags.vanguard_enrage_vindicator;
        if let Some((_, i)) = board_idx(gs, uid) {
            gs.players[pidx].board[i].temp_keywords |= Keywords::HASTE;
            if vind {
                gs.players[pidx].board[i].temp_keywords |= Keywords::VINDICATOR;
            }
        }
    }
}

pub struct WartornBarbarian;
impl CardHooks for WartornBarbarian {
    fn on_enrage(
        &self,
        gs: &mut GameState,
        pidx: usize,
        uid: u32,
        _dmg: i32,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        if let Some((_, i)) = board_idx(gs, uid) {
            let pt = &mut gs.players[pidx].board[i];
            pt.plus_counters += 1;
            pt.max_vitality += 1;
            pt.vitality += 1;
        }
    }
}

pub struct ChainedDragon;
impl CardHooks for ChainedDragon {
    fn on_enrage(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        dmg: i32,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        let d = dmg.min(3);
        if d <= 0 || gs.winner.is_some() {
            return;
        }
        let pol = if pidx == 0 { a0 } else { a1 };
        let (is_hero, tgt_pidx, tgt_uid) = pol.chained_dragon_target(gs, pidx, d);
        if is_hero {
            gs.apply_hero_damage(tgt_pidx, d);
        } else if let Some((tp, i)) = board_idx(gs, tgt_uid) {
            gs.apply_patron_damage_with(tp, i, d, true, a0, a1);
        }
    }
}

// ---------------- Ankhena ----------------

pub struct SlumberingDragon;
impl CardHooks for SlumberingDragon {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, uid: u32, _policy: &dyn Policy) {
        gs.grant_slumber(pidx, uid, 3);
    }
    fn cost_override(
        &self,
        gs: &GameState,
        pidx: usize,
        (colored, gray): (i32, i32),
    ) -> Option<(i32, i32)> {
        let gy = gs.players[pidx].graveyard.len() as i32;
        Some(((colored - gy).max(0), gray))
    }
}

pub struct FruitOfEternality;
impl CardHooks for FruitOfEternality {}

pub struct ThrivingTrades;
impl CardHooks for ThrivingTrades {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        gs.draw_card(0);
        gs.draw_card(1);
        let id = crate::registry::id_by_name("Thriving Trades").unwrap();
        let uid = gs.new_uid();
        gs.players[pidx].main_deck.push(CardInst {
            uid,
            id,
            owner: pidx,
            wither_penalty: 0,
        });
        let deck = &mut gs.players[pidx].main_deck;
        gs.rng.shuffle(deck);
    }
}

pub struct TimePassage;
impl CardHooks for TimePassage {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        if (gs.players[pidx].main_deck.len() as i32) < gs.flags.time_passage_min_deck {
            return;
        }
        for _ in 0..2.min(gs.players[pidx].main_deck.len()) {
            if let Some(c) = gs.players[pidx].main_deck.first().cloned() {
                gs.players[pidx].main_deck.remove(0);
                gs.move_to_graveyard(pidx, c);
            }
        }
        let dmg = gs.flags.time_passage_dmg;
        if t.mode == 1 {
            if t.kind == 2 {
                gs.apply_hero_damage(t.pidx as usize, dmg);
            } else if let Some((tp, i)) = board_idx(gs, t.uid) {
                if gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                    gs.apply_patron_damage_with(tp, i, dmg, false, a0, a1);
                }
            }
        } else {
            gs.heal_hero(pidx, 3);
        }
    }
}

pub struct EclipseTheSun;
impl CardHooks for EclipseTheSun {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        _pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let haste = gs.flags.eclipse_grants_haste;
        for oidx in 0..2 {
            for pt in gs.players[oidx].board.iter_mut() {
                if pt.slumber_counters > 0 {
                    pt.slumber_counters = 0;
                    pt.summoning_sick = !haste;
                    if haste {
                        pt.temp_keywords |= Keywords::HASTE;
                    }
                }
            }
        }
    }
}

pub struct EternalSlumber;
impl CardHooks for EternalSlumber {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        for oidx in 0..2 {
            loop {
                let i = gs.players[oidx].board.iter().position(|p| p.is_asleep());
                match i {
                    Some(i) => gs.destroy_patron(oidx, i),
                    None => break,
                }
            }
        }
        let targets: &[usize] = if gs.flags.eternal_slumber_mode == 0 {
            &[1 - pidx]
        } else {
            &[0, 1]
        };
        for &oidx in targets {
            let uids: Vec<u32> = gs.players[oidx]
                .board
                .iter()
                .filter(|p| !p.has_keyword(Keywords::SPELLGUARD))
                .map(|p| p.uid)
                .collect();
            for u in uids {
                gs.grant_slumber(oidx, u, 2);
            }
        }
    }
}

// ---------------- Arcadia ----------------

pub struct ManaSlice;
impl CardHooks for ManaSlice {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                gs.apply_patron_damage_with(tp, i, 2, false, a0, a1);
                if gs.active_player != pidx {
                    gs.players[pidx].floating_colored += 1;
                }
            }
        }
    }
}

pub struct ManaShield;
impl CardHooks for ManaShield {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let id = crate::registry::id_by_name("Mana Shield Token").unwrap();
        for _ in 0..2 {
            gs.summon_patron(pidx, id);
        }
    }
    fn cost_override(
        &self,
        gs: &GameState,
        pidx: usize,
        _printed: (i32, i32),
    ) -> Option<(i32, i32)> {
        let c = (gs.players[pidx].sources_total - 6).max(1);
        Some((c, 0))
    }
}

pub struct FlashOfKnowledge;
impl CardHooks for FlashOfKnowledge {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        gs.draw_card(pidx);
        gs.draw_card(pidx);
    }
}

pub struct Repress;
impl CardHooks for Repress {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        gs.draw_card(pidx);
        gs.draw_card(pidx);
    }
}

pub struct MindScramble;
impl CardHooks for MindScramble {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        let pol = if pidx == 0 { a0 } else { a1 };
        crate::engine::resolve_predict_opponent(gs, pidx, 1 - pidx, 2, pol);
    }
}

pub struct Retrospection;
impl CardHooks for Retrospection {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        if t.kind != 7 {
            return;
        }
        if let Some(pos) = gs.players[pidx]
            .graveyard
            .iter()
            .position(|c| c.uid == t.uid && c.def().kind == Kind::Spell)
        {
            let sp = gs.players[pidx].graveyard.remove(pos);
            gs.players[pidx].exile.push(sp.clone());
            let tn = gs.turn_number;
            gs.players[pidx].playable_exile.push((sp, tn));
        }
    }
}

pub struct MeteorShower;
impl CardHooks for MeteorShower {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        let opp = 1 - pidx;
        let dmg = gs.flags.meteor_shower_dmg;
        let n = gs.players[opp].board.len();
        for i in (0..n).rev() {
            if i < gs.players[opp].board.len() && !gs.players[opp].board[i].has_keyword(Keywords::SPELLGUARD) {
                gs.apply_patron_damage_with(opp, i, dmg, true, a0, a1);
            }
        }
        gs.apply_hero_damage(opp, dmg);
    }
}

pub struct Banish;
impl CardHooks for Banish {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        _pidx: usize,
        _uid: u32,
        t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let controller = if t.kind == 1 {
            board_idx(gs, t.uid).map(|(p, _)| p)
        } else {
            usize::try_from(t.pidx).ok().filter(|&p| p <= 1)
        };
        if let Some(p) = controller {
            crate::engine::exile_from_board(gs, p, t.uid);
        }
    }
}

pub struct AncientProphecy;
impl CardHooks for AncientProphecy {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        a0: &dyn Policy,
        a1: &dyn Policy,
    ) {
        let Some((tp, i)) = board_idx(gs, t.uid) else {
            return;
        };
        if !gs.players[tp].board[i].can_be_targeted_by_spell(false) {
            return;
        }
        let pol = if pidx == 0 { a0 } else { a1 };
        let num_bot = crate::engine::resolve_predict(gs, pidx, 3, true, pol);
        if num_bot > 0 {
            gs.apply_patron_damage_with(tp, i, 2 * num_bot, false, a0, a1);
        }
    }
}

pub struct PrismaticCrystal;
impl CardHooks for PrismaticCrystal {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        gs.players[pidx].floating_colored += 1;
    }
}

pub struct DestroyerOfTimelines;
impl CardHooks for DestroyerOfTimelines {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, _policy: &dyn Policy) {
        if gs.flags.destroyer_mills_10 {
            for _ in 0..10 {
                if let Some(c) = gs.players[pidx].main_deck.first().cloned() {
                    gs.players[pidx].main_deck.remove(0);
                    gs.move_to_graveyard(pidx, c);
                } else {
                    break;
                }
            }
        }
        if gs.players[pidx].main_deck.is_empty() {
            gs.skip_opponent_turn_owner = Some(pidx);
            gs.players[pidx].skip_next_draw = true;
        }
    }
}

// ---------------- Additional bloom/engine hooks ----------------

pub struct DustboundScavenger;
impl CardHooks for DustboundScavenger {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, policy: &dyn Policy) {
        if policy.scavenger_mode(gs, pidx) {
            if let Some(pos) = gs.players[pidx]
                .graveyard
                .iter()
                .position(|c| c.def().is_slumber_card)
            {
                let c = gs.players[pidx].graveyard.remove(pos);
                gs.players[pidx].main_deck.insert(0, c);
                return;
            }
        }
        for _ in 0..2 {
            if let Some(c) = gs.players[pidx].main_deck.pop() {
                gs.move_to_graveyard(pidx, c);
            } else {
                break;
            }
        }
    }
}

pub struct SentinelOfRitual;
impl CardHooks for SentinelOfRitual {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, policy: &dyn Policy) {
        let allow_sleeping = gs.flags.sentinel_targets_sleeping;
        let Some((_tp, uid, delta)) = policy.sentinel_target(gs, pidx, allow_sleeping) else {
            return;
        };
        let Some((tp, i)) = board_idx(gs, uid) else {
            return;
        };
        let pt = &mut gs.players[tp].board[i];
        if pt.slumber_counters > 0 && (allow_sleeping || !pt.is_asleep()) {
            if delta < 0 {
                pt.slumber_counters = (pt.slumber_counters - 1).max(0);
                if pt.slumber_counters == 0 {
                    pt.summoning_sick = true;
                }
            } else {
                pt.slumber_counters += 1;
            }
        } else if !pt.is_asleep() && pt.plus_counters > 0 {
            if delta < 0 {
                pt.plus_counters -= 1;
                pt.max_vitality -= 1;
                pt.vitality -= 1;
                gs.check_deaths();
            } else {
                pt.plus_counters += 1;
                pt.max_vitality += 1;
                pt.vitality += 1;
            }
        } else if !pt.is_asleep() && pt.shackle_counters > 0 {
            pt.shackle_counters = (pt.shackle_counters + delta).max(0);
        }
    }
}

pub struct Drakespotter;
impl CardHooks for Drakespotter {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, _policy: &dyn Policy) {
        if let Some(pos) = gs.players[pidx]
            .main_deck
            .iter()
            .position(|c| c.def().is_dragon)
        {
            let c = gs.players[pidx].main_deck.remove(pos);
            gs.players[pidx].exile.push(c.clone());
            let tn = gs.turn_number;
            gs.players[pidx].playable_exile.push((c, tn));
        }
    }
}

pub struct EntropicReversal;
impl CardHooks for EntropicReversal {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        let gy: Vec<CardInst> = gs.players[pidx].graveyard.drain(..).collect();
        let deck: Vec<CardInst> = gs.players[pidx].main_deck.drain(..).collect();
        gs.players[pidx].main_deck = gy.into();
        let deck2 = &mut gs.players[pidx].main_deck;
        gs.rng.shuffle(deck2);
        gs.players[pidx].graveyard = deck.into();
    }
}

pub struct ScholarOfArcadia;
impl CardHooks for ScholarOfArcadia {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, policy: &dyn Policy) {
        crate::engine::resolve_predict(gs, pidx, 1, false, policy);
    }
}

pub struct ClairvoyantMage;
impl CardHooks for ClairvoyantMage {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32, policy: &dyn Policy) {
        crate::engine::resolve_predict(gs, pidx, 3, false, policy);
        if !gs.players[pidx].main_deck.is_empty() {
            let c = gs.players[pidx].main_deck.remove(0);
            gs.move_to_exile(pidx, c);
        }
        gs.draw_card(pidx);
    }
}

pub struct ManabornCentipede;
impl CardHooks for ManabornCentipede {}

pub struct VengefulDragon;
impl CardHooks for VengefulDragon {
    fn cost_override(
        &self,
        gs: &GameState,
        pidx: usize,
        (colored, gray): (i32, i32),
    ) -> Option<(i32, i32)> {
        let dragons_in_gy = gs.players[pidx]
            .graveyard
            .iter()
            .filter(|c| c.def().is_dragon)
            .count() as i32;
        Some((colored, (gray - dragons_in_gy).max(0)))
    }
}

pub struct GalacticCollapse;
impl CardHooks for GalacticCollapse {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        _t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        for oidx in 0..2 {
            let mut i = 0;
            while i < gs.players[oidx].board.len() {
                let pt = &gs.players[oidx].board[i];
                if !pt.def().immune_exile_obliterate && !pt.has_keyword(Keywords::SPELLGUARD) {
                    let uid = pt.uid;
                    crate::engine::exile_from_board(gs, oidx, uid);
                } else {
                    i += 1;
                }
            }
        }
        if let Some(id) = crate::registry::id_by_name("Cosmic Eradicator") {
            gs.summon_patron(pidx, id);
        }
    }
}

pub struct Fossilize;
impl CardHooks for Fossilize {
    fn on_resolve(
        &self,
        gs: &mut GameState,
        pidx: usize,
        _uid: u32,
        t: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if gs.players[tp].board[i].is_asleep() {
                gs.destroy_patron(tp, i);
                if gs.resolving_cast_speed == 1 {
                    gs.heal_hero(pidx, 5);
                }
            }
        }
    }
}
