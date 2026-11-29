//! Rule-interaction tests (Rust port of Python test_rules.py).
//!
//! Each test exercises the SAME rule as the Python suite and asserts the same
//! tex-correct outcome, but constructs state Rust-natively (the engine is
//! decoupled, so there is no imperative play_card/run_attack_step API to mirror
//! 1:1). These are the regression safety net for combat/stack/card mechanics.

#[cfg(test)]
mod rules {
    use crate::action::{Action, AttackerInfo, ExileCost, Policy};
    use crate::engine::{apply_action, legal_actions, new_game};
    use crate::registry::id_by_name;
    use crate::state::{CardInst, Flags, GameState, Patron};
    use crate::types::*;

    fn id(name: &str) -> CardId {
        id_by_name(name).unwrap_or_else(|| panic!("no card {name}"))
    }

    /// A dummy game with both players at 10 sources, empty hands/boards.
    fn dummy() -> GameState {
        let d: Vec<(CardId, i32)> = vec![(id("Greedy Goblin"), 40)];
        let mut gs = new_game(&d, Faction::Ankhena, &d, Faction::Arcadia, Flags::default(), 42);
        for p in gs.players.iter_mut() {
            p.sources_total = 10;
            p.sources_tapped = 0;
            p.hand.clear();
        }
        gs
    }

    /// Place a patron on a board with explicit stats (mirrors PatronInstance(...)).
    fn place(gs: &mut GameState, pidx: usize, name: &str, atk: i32, vit: i32, asleep: i32, ss: bool) -> u32 {
        let cid = id(name);
        let uid = gs.new_uid();
        gs.players[pidx].board.push(Patron {
            uid, id: cid, owner: pidx, controller: pidx,
            base_attack: atk, max_vitality: vit, vitality: vit,
            plus_counters: 0, shackle_counters: 0, slumber_counters: asleep,
            summoning_sick: ss, tapped: false, attacked_this_turn: 0,
            temp_keywords: 0, kw_add: 0, kw_remove: 0,
        });
        uid
    }

    struct NoResp;
    impl Policy for NoResp {
        fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
    }

    /// Give a player a card in hand, return its uid.
    fn give(gs: &mut GameState, pidx: usize, name: &str) -> u32 {
        let uid = gs.new_uid();
        gs.players[pidx].hand.push(CardInst { uid, id: id(name), owner: pidx, wither_penalty: 0 });
        uid
    }

    /// Play a card from hand by uid (via apply_action), no responses.
    fn play(gs: &mut GameState, pidx: usize, uid: u32, target_uid: u32) {
        let hi = gs.players[pidx].hand.iter().position(|c| c.uid == uid).unwrap();
        let a = NoResp;
        let act = if target_uid != 0 {
            Action::play_target(hi, target_uid)
        } else {
            Action::play(hi)
        };
        apply_action(gs, pidx, act, &a, &a);
    }

    fn pay_with_hand(hand_idx: usize, uid: u32) -> Action {
        Action::play_with_cost(hand_idx, Some(ExileCost::Hand(uid)))
    }

    fn attack(gs: &mut GameState, atk: &dyn Policy, def: &dyn Policy) {
        apply_action(gs, 0, Action::Attack { attacker_set: 0 }, atk, def);
    }

    #[test]
    fn repress_needs_another_hand_card_and_exiles_before_drawing() {
        let mut gs = dummy();
        let repress = give(&mut gs, 0, "Repress");
        assert_eq!(legal_actions(&gs, 0), vec![Action::Pass]);
        let enemy = give(&mut gs, 1, "Mana Shield");
        for action in [Action::play(0), pay_with_hand(0, repress), pay_with_hand(0, enemy)] {
            apply_action(&mut gs, 0, action, &NoResp, &NoResp);
        }
        assert_eq!(gs.players[0].sources_tapped, 0);
        assert_eq!(gs.players[0].hand[0].uid, repress);
        assert!(gs.players[0].exile.is_empty());

        let cost_uid = give(&mut gs, 0, "Sand Spear");
        let other_uid = give(&mut gs, 0, "Time Passage");
        // Exercise removal of a cost at an earlier index than the cast card.
        gs.players[0].hand.swap(0, 1);
        for uid in [cost_uid, other_uid] {
            assert!(legal_actions(&gs, 0).contains(&pay_with_hand(1, uid)));
        }
        let deck_len = gs.players[0].main_deck.len();
        apply_action(&mut gs, 0, pay_with_hand(1, cost_uid), &NoResp, &NoResp);
        let p = &gs.players[0];
        assert_eq!(p.sources_tapped, 1);
        assert_eq!(p.exile[0].uid, cost_uid);
        assert_eq!(p.graveyard[0].uid, repress);
        assert_eq!(p.main_deck.len(), deck_len - 2);
        assert_eq!(p.hand.len(), 3);
        assert_eq!(p.hand[0].uid, other_uid);
    }

    #[test]
    fn repress_exile_cost_is_not_refunded_when_countered() {
        struct CounterRepress;
        impl Policy for CounterRepress {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn sand_monster(&self, _: &GameState, _: usize, _: CardId) -> bool { true }
        }
        let mut gs = dummy();
        let repress = give(&mut gs, 0, "Repress");
        let cost_uid = give(&mut gs, 0, "Sand Spear");
        give(&mut gs, 1, "Sand Monster");
        let deck_len = gs.players[0].main_deck.len();
        apply_action(&mut gs, 0, pay_with_hand(0, cost_uid), &NoResp, &CounterRepress);
        let p = &gs.players[0];
        assert_eq!(p.sources_tapped, 1);
        assert!(p.hand.is_empty());
        assert_eq!(p.exile[0].uid, cost_uid);
        assert_eq!(p.main_deck.len(), deck_len + 1);
        assert_eq!(p.main_deck[0].uid, repress);
    }

    #[test]
    fn stack_response_cannot_bypass_alpha_timing_or_repress_cost() {
        struct Response(Action);
        impl Policy for Response {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn respond_to_stack(&self, _: &GameState, _: usize) -> Option<Action> { Some(self.0) }
        }
        let mut gs = dummy();
        let entropy = give(&mut gs, 1, "Shifting Entropy");
        play(&mut gs, 1, entropy, 0); // Repress is Fast for P1.
        let alpha = give(&mut gs, 1, "Alpha Defender");
        let repress = give(&mut gs, 1, "Repress");
        let cost = give(&mut gs, 1, "Mana Shield");
        let mana = gs.players[1].sources_tapped;
        for response in [pay_with_hand(0, cost), Action::play(1), pay_with_hand(1, repress)] {
            give(&mut gs, 0, "Time Passage");
            apply_action(&mut gs, 0, Action::play(0), &NoResp, &Response(response));
            assert_eq!(gs.players[1].sources_tapped, mana);
            assert_eq!(gs.players[1].hand.iter().map(|c| c.uid).collect::<Vec<_>>(), [alpha, repress, cost]);
            assert!(gs.players[1].board.is_empty());
            assert!(gs.players[1].exile.is_empty());
        }
        give(&mut gs, 0, "Time Passage");
        apply_action(&mut gs, 0, Action::play(0), &NoResp, &Response(pay_with_hand(1, cost)));
        assert_eq!(gs.players[1].exile[0].uid, cost);
        assert_eq!(gs.players[1].graveyard[0].uid, repress);
    }

    #[test]
    fn alpha_rejects_illegal_timing_and_exile_choices() {
        let mut gs = dummy();
        let alpha = give(&mut gs, 1, "Alpha Defender");
        let cost = give(&mut gs, 1, "Mana Shield");
        let immune = place(&mut gs, 1, "Timeless Champion", 6, 6, 0, false);
        let enemy = place(&mut gs, 0, "Greedy Goblin", 2, 2, 0, false);
        let board_payment = |uid| Action::play_with_cost(0, Some(ExileCost::Board(uid)));
        let try_cast = |gs: &mut GameState, a| apply_action(gs, 1, a, &NoResp, &NoResp);
        assert!(!legal_actions(&gs, 1).iter().any(|a| matches!(a, Action::PlayCard { hand_idx: 0, .. })));
        try_cast(&mut gs, pay_with_hand(0, cost));
        gs.in_attack_step = true;
        for action in [Action::play(0), pay_with_hand(0, alpha), board_payment(immune), board_payment(enemy)] {
            try_cast(&mut gs, action);
        }
        gs.players[1].sources_total = 5;
        try_cast(&mut gs, pay_with_hand(0, cost));
        gs.players[1].sources_total = 10;
        place(&mut gs, 0, "Timeline Remnant", 3, 3, 0, false);
        try_cast(&mut gs, pay_with_hand(0, cost));
        assert_eq!(gs.players[1].sources_tapped, 0);
        assert_eq!(gs.players[1].hand.len(), 2);
        assert_eq!(gs.players[1].board[0].uid, immune);
        assert_eq!(gs.players[0].board[0].uid, enemy);
        assert!(gs.players[1].exile.is_empty());
    }

    #[test]
    fn alpha_resolves_in_time_to_block_for_both_default_policies() {
        use crate::{agents::HeuristicPolicy, linear_agent::LinearPolicy};
        let linear = LinearPolicy::default();
        for defender in [&HeuristicPolicy as &dyn Policy, &linear] {
            let mut gs = dummy();
            let enemy = place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
            gs.players[1].vitality = 4;
            give(&mut gs, 1, "Alpha Defender");
            let cost = give(&mut gs, 1, "Mana Shield");
            attack(&mut gs, &NoResp, defender);
            assert_eq!(gs.winner, None);
            assert_eq!(gs.players[1].vitality, 4);
            assert_eq!(gs.players[1].sources_tapped, 6);
            assert_eq!(gs.players[1].exile[0].uid, cost);
            assert_eq!(gs.players[1].board[0].name(), "Alpha Defender");
            assert_eq!(gs.players[1].board[0].vitality, 4);
            assert!(gs.find_patron(enemy).is_none());
            assert!(gs.stack.is_empty());
            assert!(!gs.in_attack_step);
        }
    }

    #[test]
    fn alpha_board_cost_removes_card_and_late_alpha_cannot_block() {
        struct LateAlpha(u32);
        impl Policy for LateAlpha {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], before: bool, actions: &[Action]) -> usize {
                if before { 0 } else {
                    actions.iter().position(|a| *a == Action::play_with_cost(0, Some(ExileCost::Board(self.0)))).unwrap()
                }
            }
        }
        for name in ["Scholar of Arcadia", "Mana Shield Token"] {
            let mut gs = dummy();
            place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
            let cost = place(&mut gs, 1, name, 0, 3, 0, false);
            gs.players[1].vitality = 4;
            give(&mut gs, 1, "Alpha Defender");
            attack(&mut gs, &NoResp, &LateAlpha(cost));
            assert_eq!(gs.winner, Some(0));
            assert_eq!(gs.players[1].sources_tapped, 6);
            assert!(gs.find_patron(cost).is_none());
            assert_eq!(gs.players[1].board[0].name(), "Alpha Defender");
            assert_eq!(gs.players[1].board[0].vitality, 8);
            assert_eq!(gs.players[1].exile.first().map(|c| c.uid), (name != "Mana Shield Token").then_some(cost));
            assert!(gs.players[1].graveyard.is_empty());
        }
    }

    #[test]
    fn attacker_can_exile_a_declared_patron_but_alpha_does_not_join_the_attack() {
        struct SwapAttacker(u32);
        impl Policy for SwapAttacker {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], before: bool, actions: &[Action]) -> usize {
                let cost = Action::play_with_cost(0, Some(ExileCost::Board(self.0)));
                if before { actions.iter().position(|a| *a == cost).unwrap() } else { 0 }
            }
        }
        let mut gs = dummy();
        let cost = place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
        place(&mut gs, 0, "Greedy Goblin", 2, 2, 0, false);
        give(&mut gs, 0, "Alpha Defender");
        attack(&mut gs, &SwapAttacker(cost), &NoResp);
        assert_eq!(gs.players[1].vitality, 28);
        assert_eq!(gs.players[0].exile[0].uid, cost);
        assert!(gs.find_patron(cost).is_none());
        let alpha = gs.players[0].board.iter().find(|pt| pt.name() == "Alpha Defender").unwrap();
        assert_eq!(alpha.attacked_this_turn, 0);
        assert!(alpha.summoning_sick);
    }

    // --- Grim Reaper shared bonus ---
    #[test]
    fn grim_reaper_shared_bonus() {
        let mut gs = dummy();
        gs.summon_grim_reaper(0);
        gs.summon_grim_reaper(1);
        let r1 = gs.players[0].board.last().unwrap().base_attack;
        let r2 = gs.players[1].board.last().unwrap().base_attack;
        assert_eq!(r1, 1);
        assert_eq!(r2, 2); // shared global bonus
        assert_eq!(gs.grim_reaper_bonus, 2);
    }

    // --- Slumbering Dragon cost scaling + Eclipse awaken+haste ---
    #[test]
    fn slumber_dragon_cost_and_eclipse_awaken() {
        let mut gs = dummy();
        // 5 cards in graveyard -> Dragon costs 10 - 5 = 5
        for _ in 0..5 {
            let uid = gs.new_uid();
            gs.move_to_graveyard(0, CardInst { uid, id: id("Time Passage"), owner: 0, wither_penalty: 0 });
        }
        let (col, gray) = gs.card_cost(0, id("Slumbering Dragon"));
        assert_eq!((col, gray), (5, 0));
        let drag = give(&mut gs, 0, "Slumbering Dragon");
        play(&mut gs, 0, drag, 0);
        let pt = gs.players[0].board.last().unwrap();
        assert_eq!(pt.slumber_counters, 3);
        assert!(pt.is_asleep());
        // Eclipse awakens AND grants Haste
        gs.players[0].sources_tapped = 0;
        let ecl = give(&mut gs, 0, "Eclipse the Sun");
        play(&mut gs, 0, ecl, 0);
        let pt = gs.players[0].board.iter().find(|p| p.name() == "Slumbering Dragon").unwrap();
        assert!(!pt.is_asleep());
        assert!(pt.has_keyword(Keywords::HASTE));
    }

    // --- Galactic Collapse exiles all but Timeless Champion, summons 10/10 ---
    #[test]
    fn galactic_collapse_vs_timeless_and_null_golem() {
        let mut gs = dummy();
        place(&mut gs, 0, "Timeless Champion", 6, 6, 0, false);
        place(&mut gs, 0, "Null Golem", 3, 3, 0, false);
        place(&mut gs, 0, "Displaced Warrior", 4, 4, 2, false); // asleep
        gs.active_player = 1;
        let gc = give(&mut gs, 1, "Galactic Collapse");
        play(&mut gs, 1, gc, 0);
        // P0: only Timeless Champion survives (immune to exile)
        assert_eq!(gs.players[0].board.len(), 1);
        assert_eq!(gs.players[0].board[0].name(), "Timeless Champion");
        // P1: a 10/10 Cosmic Eradicator
        assert_eq!(gs.players[1].board.len(), 1);
        assert_eq!(gs.players[1].board[0].name(), "Cosmic Eradicator");
        assert!(gs.players[1].board[0].has_keyword(Keywords::CANT_BLOCK));
    }

    // --- Flurry blocked by Hardened(2); Chained Dragon enrage math ---
    #[test]
    fn flurry_godrays_enrage() {
        let mut gs = dummy();
        let gr = give(&mut gs, 0, "The Godrays");
        play(&mut gs, 0, gr, 0); // Node -> Hardened(2)
        let sv = place(&mut gs, 1, "Scarlet Vanguard", 1, 3, 0, false);
        place(&mut gs, 1, "Chained Dragon", 0, 8, 0, false);
        gs.active_player = 1;
        let h0 = gs.players[1].hand.len();
        let fl = give(&mut gs, 1, "Flurry");
        play(&mut gs, 1, fl, 0);
        // Flurry 1 dmg prevented by Hardened(2): Vanguard undamaged but still enrages (draw+haste)
        let v = gs.players[1].board.iter().find(|p| p.uid == sv).unwrap();
        assert_eq!(v.vitality, 3);
        assert!(v.has_keyword(Keywords::HASTE));
        assert_eq!(gs.players[1].hand.len(), h0 + 1); // -Flurry +Enrage draw = net +1
        assert_eq!(gs.players[0].vitality, 30); // Chained Dragon took 0 -> deals 0
        // Now 6 fire to Chained Dragon: 6-2 Hardened = 4 dmg; enrage min(3,4)=3, -2 Hardened on hero = 1
        let cd_i = gs.players[1].board.iter().position(|p| p.name() == "Chained Dragon").unwrap();
        gs.apply_patron_damage(1, cd_i, 6, true);
        let cd = gs.players[1].board.iter().find(|p| p.name() == "Chained Dragon").unwrap();
        assert_eq!(cd.vitality, 4);
        assert_eq!(gs.players[0].vitality, 29);
    }

    // --- Mana Shield summons two 0/3 tokens; cost scales with sources ---
    #[test]
    fn mana_shield_tokens() {
        let mut gs = dummy();
        gs.players[1].sources_total = 7; // cost = max(1, 7-6) = 1
        let (col, _g) = gs.card_cost(1, id("Mana Shield"));
        assert_eq!(col, 1);
        let ms = give(&mut gs, 1, "Mana Shield");
        play(&mut gs, 1, ms, 0);
        assert_eq!(gs.players[1].board.len(), 2);
        assert!(gs.players[1].board.iter().all(|p| p.vitality == 3 && p.base_attack == 0));
    }

    // --- Destroyer mills to empty -> skips opponent turn; Entropic swaps gy/deck ---
    #[test]
    fn destroyer_and_entropic_reversal() {
        let mut gs = dummy();
        gs.players[0].main_deck.truncate(8);
        let dot = give(&mut gs, 0, "Destroyer of Timelines");
        play(&mut gs, 0, dot, 0);
        assert_eq!(gs.players[0].main_deck.len(), 0);
        assert_eq!(gs.skip_opponent_turn_owner, Some(0));
        assert!(gs.players[0].skip_next_draw);
        // graveyard has the milled cards
        let gy = gs.players[0].graveyard.len();
        assert_eq!(gy, 8);
        gs.players[0].sources_tapped = 0;
        let er = give(&mut gs, 0, "Entropic Reversal");
        play(&mut gs, 0, er, 0);
        assert_eq!(gs.players[0].main_deck.len(), 8); // swapped
        assert_eq!(gs.players[0].graveyard.len(), 0);
        assert!(gs.players[0].exile.iter().any(|c| c.name() == "Entropic Reversal"));
    }

    // --- Eternal Slumber destroys sleepers, slumbers opponent only ---
    #[test]
    fn eternal_slumber_opp_only() {
        let mut gs = dummy();
        let tc = place(&mut gs, 0, "Timeless Champion", 6, 6, 0, false);
        place(&mut gs, 1, "Minotaur", 4, 3, 2, false); // asleep -> destroyed
        let awake = place(&mut gs, 1, "Wartorn Barbarian", 3, 7, 0, false);
        gs.active_player = 0;
        gs.players[0].sources_total = 10;
        let es = give(&mut gs, 0, "Eternal Slumber");
        play(&mut gs, 0, es, 0);
        assert!(!gs.players[1].board.iter().any(|p| p.name() == "Minotaur")); // destroyed
        let w = gs.players[1].board.iter().find(|p| p.uid == awake).unwrap();
        assert_eq!(w.slumber_counters, 2);
        let t = gs.players[0].board.iter().find(|p| p.uid == tc).unwrap();
        assert_eq!(t.slumber_counters, 0); // friendly stays awake
    }

    // --- Mana Slice: 2 dmg, no refund on own turn; refund out of turn ---
    #[test]
    fn mana_slice_refund() {
        let mut gs = dummy();
        gs.active_player = 0;
        gs.players[0].sources_total = 1;
        gs.players[0].sources_tapped = 0;
        gs.players[0].floating_colored = 0;
        let cav = place(&mut gs, 1, "Crimson Cavalier", 2, 2, 0, false);
        let msl = give(&mut gs, 0, "Mana Slice");
        play(&mut gs, 0, msl, cav);
        assert!(!gs.players[1].board.iter().any(|p| p.uid == cav)); // 2 dmg killed 2-vit
        assert_eq!(gs.players[0].floating_colored, 0); // own turn -> no refund
        // out of turn: P1 casts during P0's turn (active_player=0, caster=1)
        let hl = place(&mut gs, 0, "Heedless Legionnaire", 4, 2, 0, false);
        gs.players[1].sources_total = 1;
        gs.players[1].sources_tapped = 0;
        gs.players[1].floating_colored = 0;
        let msl1 = give(&mut gs, 1, "Mana Slice");
        // apply directly as caster=1 while active_player=0
        let hi = gs.players[1].hand.iter().position(|c| c.uid == msl1).unwrap();
        let a = NoResp;
        apply_action(&mut gs, 1, Action::play_target(hi, hl), &a, &a);
        assert!(!gs.players[0].board.iter().any(|p| p.uid == hl));
        assert_eq!(gs.players[1].floating_colored, 1); // out of turn -> refund 1
    }

    // --- Manaborn Centipede grows on Corrupt cast; Chromatic Golem mana ---
    #[test]
    fn centipede_corrupt_and_chromatic_mana() {
        let mut gs = dummy();
        // Chromatic Golem taps for 1 colored
        let cg = place(&mut gs, 0, "Chromatic Golem", 1, 4, 0, false);
        let fc0 = gs.players[0].floating_colored;
        apply_action(&mut gs, 0, Action::ActivateAbility { patron_uid: cg }, &NoResp, &NoResp);
        assert_eq!(gs.players[0].floating_colored, fc0 + 1);
        // Manaborn Centipede +1/+1 on Corrupt spell cast
        let cent = place(&mut gs, 0, "Manaborn Centipede", 1, 2, 0, false);
        gs.players[0].sources_total = 10;
        gs.players[0].sources_tapped = 0;
        // Banish is Corrupt; cast it on an enemy patron
        let target = place(&mut gs, 1, "Greedy Goblin", 2, 2, 0, false);
        let ban = give(&mut gs, 0, "Banish");
        play(&mut gs, 0, ban, target);
        let c = gs.players[0].board.iter().find(|p| p.uid == cent).unwrap();
        assert_eq!(c.plus_counters, 1);
        assert_eq!(c.vitality, 3);
    }

    // --- Prismatic Crystal: P2 starts with one; gives 1 mana of any color, exiles ---
    #[test]
    fn prismatic_crystal_p2() {
        // p2_prismatic_crystal defaults true; a fresh game mulligan grants it.
        let d: Vec<(CardId, i32)> = vec![(id("Greedy Goblin"), 40)];
        let mut gs = new_game(&d, Faction::Ankhena, &d, Faction::Arcadia, Flags::default(), 7);
        crate::engine::play_out_setup_for_test(&mut gs); // helper does mulligan only
        assert!(gs.players[1].hand.iter().any(|c| c.name() == "Prismatic Crystal"));
        gs.active_player = 1;
        gs.players[1].sources_total = 1;
        gs.players[1].sources_tapped = 0;
        let pc = gs.players[1].hand.iter().find(|c| c.name() == "Prismatic Crystal").unwrap().uid;
        play(&mut gs, 1, pc, 0);
        assert_eq!(gs.players[1].floating_colored, 1);
        assert!(!gs.players[1].graveyard.iter().any(|c| c.name() == "Prismatic Crystal"));
    }
}
