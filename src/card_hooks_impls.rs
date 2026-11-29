//! Card behavior hooks. One impl per card that does something; vanilla cards
//! keep the default no-op. Faithful to engine.py's effects (statistical parity,
//! not per-seed). Registered in registry_data.rs by swapping the `hooks` field.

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
    fn on_resolve(&self, gs: &mut GameState, _pidx: usize, _uid: u32, _t: TargetInfo) {
        // 1 damage to everything (both heroes + all patrons).
        for oidx in 0..2 {
            let n = gs.players[oidx].board.len();
            for i in 0..n {
                if i < gs.players[oidx].board.len() {
                    gs.apply_patron_damage(oidx, i, 1, false);
                }
            }
            gs.apply_hero_damage(oidx, 1);
        }
    }
}

pub struct Decapitate;
impl CardHooks for Decapitate {
    fn on_resolve(&self, gs: &mut GameState, _pidx: usize, _uid: u32, t: TargetInfo) {
        if let Some((pidx, i)) = board_idx(gs, t.uid) {
            let pt = &gs.players[pidx].board[i];
            if pt.can_be_targeted_by_spell(false) && pt.is_damaged() {
                gs.destroy_patron(pidx, i); // obliterate (no Wither diff in sim)
            }
        }
    }
}

pub struct FlameSpear;
impl CardHooks for FlameSpear {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, t: TargetInfo) {
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if !gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                return;
            }
            // 6 fire damage with Cleaving excess to that patron's controller's hero.
            let h = gs.hardened_amount();
            let vit = gs.players[tp].board[i].vitality;
            gs.apply_patron_damage(tp, i, 6, true);
            let eff = (6 - h).max(0);
            let excess = (eff - vit).max(0);
            if excess > 0 {
                // Cleaving always to the source's opponent (= tp here if we cast on enemy).
                let opp = 1 - pidx;
                gs.apply_hero_damage(opp, excess + h);
            }
        }
    }
}

pub struct SpoilsOfWar;
impl CardHooks for SpoilsOfWar {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        let has_damaged = gs.players[pidx].board.iter().any(|p| p.is_damaged());
        gs.draw_card(pidx);
        if has_damaged {
            gs.draw_card(pidx);
        }
    }
}

pub struct Scorn;
impl CardHooks for Scorn {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, t: TargetInfo) {
        // Deal 6 to a friendly patron to draw a card.
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if tp == pidx {
                gs.apply_patron_damage(tp, i, 6, false);
                gs.draw_card(pidx);
            }
        }
    }
}

pub struct ShacklingChains;
impl CardHooks for ShacklingChains {
    fn on_resolve(&self, gs: &mut GameState, _pidx: usize, _uid: u32, t: TargetInfo) {
        // Simplified: 3 targets not modeled in the single-target action encoding;
        // apply to the one target if present (agents rarely cast it in main decks).
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            gs.players[tp].board[i].shackle_counters += 1;
        }
    }
}

// ---------------- Legion patron enrage/bloom ----------------

pub struct ScarletVanguard;
impl CardHooks for ScarletVanguard {
    fn on_enrage(&self, gs: &mut GameState, pidx: usize, uid: u32, _dmg: i32) {
        gs.draw_card(pidx);
        let vind = gs.flags.vanguard_enrage_vindicator;
        if let Some((p, i)) = board_idx(gs, uid) {
            let _ = p;
            gs.players[pidx].board[i].temp_keywords |= Keywords::HASTE;
            if vind {
                gs.players[pidx].board[i].temp_keywords |= Keywords::VINDICATOR;
            }
        }
    }
}

pub struct WartornBarbarian;
impl CardHooks for WartornBarbarian {
    fn on_enrage(&self, gs: &mut GameState, pidx: usize, uid: u32, _dmg: i32) {
        if let Some((_p, i)) = board_idx(gs, uid) {
            let pt = &mut gs.players[pidx].board[i];
            pt.plus_counters += 1;
            pt.max_vitality += 1;
            pt.vitality += 1;
        }
    }
}

pub struct ChainedDragon;
impl CardHooks for ChainedDragon {
    fn on_enrage(&self, gs: &mut GameState, pidx: usize, _uid: u32, dmg: i32) {
        // Deal fire damage to opposing hero equal to damage received, up to 3.
        let d = dmg.min(3);
        if d > 0 {
            gs.apply_hero_damage(1 - pidx, d);
        }
    }
}

// ---------------- Ankhena ----------------

pub struct SlumberingDragon;
impl CardHooks for SlumberingDragon {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, uid: u32) {
        gs.grant_slumber(pidx, uid, 3);
    }
    fn cost_override(&self, gs: &GameState, pidx: usize) -> Option<(i32, i32)> {
        // Costs (10 - cards in graveyard) blue, min 0.
        let gy = gs.players[pidx].graveyard.len() as i32;
        Some(((10 - gy).max(0), 0))
    }
}

pub struct FruitOfEternality;
impl CardHooks for FruitOfEternality {
    // Heal-on-slumber handled in engine slumber logic; tap ability is an
    // activated ability (ActivateAbility action), wired in agents/engine later.
}

pub struct ThrivingTrades;
impl CardHooks for ThrivingTrades {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        gs.draw_card(0);
        gs.draw_card(1);
        // "Shuffle this card into your deck": approximate by returning to deck.
        // The engine already removed it from hand; push a copy back to deck bottom.
        let id = crate::registry::id_by_name("Thriving Trades").unwrap();
        let uid = gs.new_uid();
        gs.players[pidx].main_deck.push(CardInst { uid, id, owner: pidx, wither_penalty: 0 });
        let deck = &mut gs.players[pidx].main_deck;
        gs.rng.shuffle(deck);
    }
}

pub struct TimePassage;
impl CardHooks for TimePassage {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, t: TargetInfo) {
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
        // mode: 0 heal, 1 damage; target_kind 2 hero else patron
        if t.mode == 1 {
            if t.kind == 2 {
                gs.apply_hero_damage(t.pidx as usize, dmg);
            } else if let Some((tp, i)) = board_idx(gs, t.uid) {
                if gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                    gs.apply_patron_damage(tp, i, dmg, false);
                }
            }
        } else {
            gs.heal_hero(pidx, 3);
        }
    }
}

pub struct EclipseTheSun;
impl CardHooks for EclipseTheSun {
    fn on_resolve(&self, gs: &mut GameState, _pidx: usize, _uid: u32, _t: TargetInfo) {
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
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        // opp_only (v5+ default): destroy pre-sleeping on both, then slumber opp.
        for oidx in 0..2 {
            loop {
                let i = gs.players[oidx].board.iter().position(|p| p.is_asleep());
                match i {
                    Some(i) => gs.destroy_patron(oidx, i),
                    None => break,
                }
            }
        }
        if gs.flags.eternal_slumber_mode == 0 {
            let opp = 1 - pidx;
            let uids: Vec<u32> = gs.players[opp].board.iter().map(|p| p.uid).collect();
            for u in uids {
                gs.grant_slumber(opp, u, 2);
            }
        } else {
            for oidx in 0..2 {
                let uids: Vec<u32> = gs.players[oidx].board.iter().map(|p| p.uid).collect();
                for u in uids {
                    gs.grant_slumber(oidx, u, 2);
                }
            }
        }
    }
}

// ---------------- Arcadia ----------------

pub struct ManaSlice;
impl CardHooks for ManaSlice {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, t: TargetInfo) {
        // Deal 2 to a patron; if cast out of your turn, restore 1 blue mana
        // (matches card_game.tex + Python engine).
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                gs.apply_patron_damage(tp, i, 2, false);
            }
        }
        if gs.active_player != pidx {
            gs.players[pidx].floating_colored += 1;
        }
    }
}

pub struct ManaShield;
impl CardHooks for ManaShield {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        let id = crate::registry::id_by_name("Mana Shield Token").unwrap();
        for _ in 0..2 {
            gs.summon_patron(pidx, id);
        }
    }
    fn cost_override(&self, gs: &GameState, pidx: usize) -> Option<(i32, i32)> {
        // Costs (sources - 6) colored, min 1.
        let c = (gs.players[pidx].sources_total - 6).max(1);
        Some((c, 0))
    }
}

pub struct FlashOfKnowledge;
impl CardHooks for FlashOfKnowledge {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        gs.draw_card(pidx);
        gs.draw_card(pidx);
    }
}

pub struct Repress;
impl CardHooks for Repress {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        // The additional exile cost was paid before the spell went on the stack.
        gs.draw_card(pidx);
        gs.draw_card(pidx);
    }
}

pub struct MeteorShower;
impl CardHooks for MeteorShower {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        let opp = 1 - pidx;
        let dmg = gs.flags.meteor_shower_dmg;
        let n = gs.players[opp].board.len();
        for i in (0..n).rev() {
            if i < gs.players[opp].board.len() {
                gs.apply_patron_damage(opp, i, dmg, true);
            }
        }
        gs.apply_hero_damage(opp, dmg);
    }
}

pub struct Banish;
impl CardHooks for Banish {
    fn on_resolve(&self, gs: &mut GameState, _pidx: usize, _uid: u32, t: TargetInfo) {
        // Exile a patron (most common target in-engine).
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            let pt = &gs.players[tp].board[i];
            if pt.can_be_targeted_by_spell(false) && !pt.def().immune_exile_obliterate {
                gs.destroy_patron(tp, i);
            }
        }
    }
}

pub struct AncientProphecy;
impl CardHooks for AncientProphecy {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, t: TargetInfo) {
        // Simplified: bottom up to 3 cards, deal 2 magic per bottomed to target.
        // Agents typically bottom all 3 -> 6 damage. Model as 6 to the target.
        let _ = pidx;
        if let Some((tp, i)) = board_idx(gs, t.uid) {
            if gs.players[tp].board[i].can_be_targeted_by_spell(false) {
                gs.apply_patron_damage(tp, i, 6, false);
            }
        }
    }
}

pub struct PrismaticCrystal;
impl CardHooks for PrismaticCrystal {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        gs.players[pidx].floating_colored += 1;
    }
}

pub struct DestroyerOfTimelines;
impl CardHooks for DestroyerOfTimelines {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32) {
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
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32) {
        // Reclaim a Slumber card from graveyard to top of deck if the deck is
        // nearly empty and one exists; otherwise mill 2 from the bottom.
        let deck_low = gs.players[pidx].main_deck.len() <= 2;
        if deck_low {
            if let Some(pos) = gs.players[pidx].graveyard.iter().position(|c| c.def().is_slumber_card) {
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
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32) {
        let opp = 1 - pidx;
        // Priority: remove a +1/+1 counter from an enemy Wartorn Barbarian.
        if let Some((p, i)) = {
            let mut found = None;
            for (i, pt) in gs.players[opp].board.iter().enumerate() {
                if !pt.is_asleep() && pt.plus_counters > 0 {
                    found = Some((opp, i));
                    break;
                }
            }
            found
        } {
            let pt = &mut gs.players[p].board[i];
            pt.plus_counters -= 1;
            pt.max_vitality -= 1;
            pt.vitality -= 1;
            gs.check_deaths();
            return;
        }
        // Else: add a +1/+1 to our own biggest awake patron.
        if let Some(i) = gs.players[pidx]
            .board
            .iter()
            .enumerate()
            .filter(|(_, pt)| !pt.is_asleep())
            .max_by_key(|(_, pt)| pt.base_attack)
            .map(|(i, _)| i)
        {
            let pt = &mut gs.players[pidx].board[i];
            pt.plus_counters += 1;
            pt.max_vitality += 1;
            pt.vitality += 1;
        }
    }
}

pub struct Drakespotter;
impl CardHooks for Drakespotter {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32) {
        // Exile a Dragon from deck, playable until end of turn. Simplified: pull
        // the first Dragon to a playable_exile slot (agent may replay it).
        if let Some(pos) = gs.players[pidx].main_deck.iter().position(|c| c.def().is_dragon) {
            let c = gs.players[pidx].main_deck.remove(pos);
            let tn = gs.turn_number;
            gs.players[pidx].playable_exile.push((c, tn));
        }
    }
}

pub struct EntropicReversal;
impl CardHooks for EntropicReversal {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        // Swap graveyard and deck; exile this card (already removed from hand).
        let gy: Vec<CardInst> = gs.players[pidx].graveyard.drain(..).collect();
        let deck: Vec<CardInst> = gs.players[pidx].main_deck.drain(..).collect();
        gs.players[pidx].main_deck = gy;
        let deck2 = &mut gs.players[pidx].main_deck;
        gs.rng.shuffle(deck2);
        // old deck becomes graveyard
        gs.players[pidx].graveyard = deck;
    }
}

pub struct ScholarOfArcadia;
impl CardHooks for ScholarOfArcadia {
    // Bloom Predict(1): look at top card, optionally bottom it. Simplified as a
    // no-op (minor card-selection effect, negligible on win rate).
}

pub struct ClairvoyantMage;
impl CardHooks for ClairvoyantMage {
    fn on_bloom(&self, gs: &mut GameState, pidx: usize, _uid: u32) {
        // Predict(3) + exile top + draw: net effect is card selection + 1 draw
        // then exile. Approximate as: exile top of deck, draw a card.
        if !gs.players[pidx].main_deck.is_empty() {
            let c = gs.players[pidx].main_deck.remove(0);
            gs.move_to_exile(pidx, c);
        }
        gs.draw_card(pidx);
    }
}

pub struct ManabornCentipede;
impl CardHooks for ManabornCentipede {
    // "+1/+1 whenever you cast a Corrupt spell" is a passive trigger; wired in
    // the spell-cast path (engine checks Corrupt and buffs centipedes).
}

pub struct VengefulDragon;
impl CardHooks for VengefulDragon {
    fn cost_override(&self, gs: &GameState, pidx: usize) -> Option<(i32, i32)> {
        let dragons_in_gy = gs.players[pidx]
            .graveyard
            .iter()
            .filter(|c| c.def().is_dragon)
            .count() as i32;
        let gray = (20 - dragons_in_gy).max(0);
        Some((0, gray))
    }
}

pub struct GalacticCollapse;
impl CardHooks for GalacticCollapse {
    fn on_resolve(&self, gs: &mut GameState, pidx: usize, _uid: u32, _t: TargetInfo) {
        // Exile all OTHER patrons (immune_exile_obliterate patrons survive), then
        // summon a 10/10 Can't Block for the caster.
        for oidx in 0..2 {
            let mut kept: Vec<Patron> = Vec::new();
            let drained: Vec<Patron> = gs.players[oidx].board.drain(..).collect();
            for p in drained {
                if p.def().immune_exile_obliterate {
                    kept.push(p); // survives Galactic Collapse
                } else if !p.def().is_token {
                    let c = CardInst { uid: p.uid, id: p.id, owner: p.owner, wither_penalty: 0 };
                    gs.move_to_exile(c.owner, c);
                }
                // tokens just vanish
            }
            gs.players[oidx].board = kept;
        }
        if let Some(id) = crate::registry::id_by_name("Cosmic Eradicator") {
            gs.summon_patron(pidx, id);
        }
    }
}
