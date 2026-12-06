//! Rule-interaction tests for card_game.tex. The original fixtures were ported
//! from Python test_rules.py; new fixtures assert the printed rules directly
//! with scripted policies, independent of how either engine's agents play.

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
            temp_keywords: 0, kw_add: 0, kw_remove: 0, exile_on_destroy: false,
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
        assert_eq!(p.sources_tapped, 2);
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
        assert_eq!(p.sources_tapped, 2);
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
        gs.active_player = 1;
        let entropy = give(&mut gs, 1, "Shifting Entropy");
        play(&mut gs, 1, entropy, 0); // Repress is Fast for P1.
        gs.active_player = 0;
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
        gs.active_player = 1;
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

    // The following fixtures test table rules with fixed choices, not agent
    // quality. A missing choice is observable as an unchanged hand/board.
    struct CombatScript {
        play: Action,
        before: bool,
        block: Option<u32>,
    }

    impl Policy for CombatScript {
        fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
        fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], before: bool, actions: &[Action]) -> usize {
            if before == self.before { actions.iter().position(|a| *a == self.play).unwrap_or(0) } else { 0 }
        }
        fn choose_blocks(&self, _: &GameState, _: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
            vec![self.block; attackers.len()]
        }
    }

    /// Put a Fast play on the main stack before the defender gets priority.
    fn open_combat(gs: &mut GameState, defender: &dyn Policy) {
        give(gs, 0, "Flash of Knowledge");
        let opener = CombatScript { play: Action::play(gs.players[0].hand.len() - 1), before: true, block: None };
        attack(gs, &opener, defender);
    }

    #[test]
    fn instant_pass_resolves_only_instants_and_returns_priority_to_opener() {
        use std::cell::Cell;

        struct Defender(Cell<u8>);
        impl Policy for Defender {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
                let step = self.0.get();
                self.0.set(step + 1);
                match step {
                    0 => Some(Action::play(0)), // off-turn Flash starts the Instant stack
                    1 => {
                        assert_eq!(gs.stack.len(), 3); // Fast, Flash, Crystal
                        assert!(crate::engine::legal_cast_speed(gs, pidx, Card::Banish).is_none());
                        None // one pass resolves both Instants
                    }
                    2 => {
                        assert_eq!(gs.stack.len(), 1); // Fast opener remains
                        assert_eq!(gs.players[pidx].hand.len(), 2); // Flash resolved
                        assert_eq!(gs.players[1 - pidx].floating_colored, 1); // Crystal resolved
                        None
                    }
                    _ => panic!("unexpected extra response window"),
                }
            }
        }
        let mut gs = dummy();
        give(&mut gs, 0, "Flash of Knowledge");
        give(&mut gs, 0, "Prismatic Crystal");
        give(&mut gs, 1, "Flash of Knowledge");
        let defender = Defender(Cell::new(0));
        apply_action(&mut gs, 0, Action::play(0), &Respond(Action::play(0)), &defender);
        assert_eq!(defender.0.get(), 3);
        assert_eq!(gs.players[0].hand.len(), 2);
        assert_eq!(gs.players[1].sources_tapped, 1);
        assert!(gs.stack.is_empty());
    }

    #[test]
    fn dispell_can_negate_death_ward_revealed_during_combat_damage() {
        struct DispelWard;
        impl Policy for DispelWard {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn cast_dispell(&self, _: &GameState, _: usize, card: CardId) -> bool { card == Card::DeathWard }
        }
        for disarm in [false, true] {
            let mut gs = dummy();
            gs.active_player = 1;
            let ward = give(&mut gs, 1, "Death Ward");
            play(&mut gs, 1, ward, 0);
            gs.active_player = 0;
            gs.players[1].vitality = 4;
            place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
            if disarm { give(&mut gs, 0, "Dispell"); }
            attack(&mut gs, &DispelWard, &NoResp);
            assert_eq!(gs.winner, disarm.then_some(0));
            assert!(gs.players[1].runes.is_empty());
            assert!(gs.players[1].graveyard.iter().any(|c| c.uid == ward));
            assert!(gs.stack.is_empty());
        }
    }

    #[test]
    fn death_ward_reveal_leaves_lower_plays_visible_and_can_be_banished() {
        struct Reply;
        impl Policy for Reply {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
                use crate::state::StackKind;
                let top = gs.stack.last()?;
                if let StackKind::RevealRune(uid) = top.kind {
                    assert_eq!(gs.stack[0].card.as_ref().unwrap().id, Card::FlashOfKnowledge);
                    return gs.players[pidx].hand.iter().position(|c| c.id == Card::Banish)
                        .map(|i| Action::play_at(i, uid, (1 - pidx) as i32, 6, 0));
                }
                gs.players[pidx].hand.iter().position(|c| c.id == Card::Flurry).map(Action::play)
            }
        }
        let mut gs = dummy();
        let ward = give(&mut gs, 0, "Death Ward");
        play(&mut gs, 0, ward, 0);
        gs.players[0].sources_tapped = 0;
        gs.players[0].vitality = 1;
        give(&mut gs, 0, "Flash of Knowledge");
        give(&mut gs, 1, "Flurry");
        give(&mut gs, 1, "Banish");
        apply_action(&mut gs, 0, Action::play(0), &NoResp, &Reply);
        assert_eq!(gs.players[0].vitality, 1); // The revealed effect survives its source.
        assert!(gs.players[0].runes.is_empty());
        assert!(gs.players[0].exile.iter().any(|c| c.uid == ward));
        assert!(!gs.players[0].graveyard.iter().any(|c| c.uid == ward));
        assert_eq!(gs.players[0].hand.len(), 2); // The suspended Flash later resolves.
    }

    #[test]
    fn sand_monster_interrupt_opener_can_act_again_before_resolution_resumes() {
        struct SandThenFlurry;
        impl Policy for SandThenFlurry {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn sand_monster(&self, _: &GameState, _: usize, spell: CardId) -> bool { spell == Card::FlashOfKnowledge }
            fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
                if !gs.players[pidx].board.iter().any(|p| p.id == Card::SandMonster) { return None; }
                gs.players[pidx].hand.iter().position(|c| c.id == Card::Flurry).map(Action::play)
            }
        }
        let mut gs = dummy();
        let flash = give(&mut gs, 0, "Flash of Knowledge");
        give(&mut gs, 1, "Sand Monster");
        give(&mut gs, 1, "Flurry");
        apply_action(&mut gs, 0, Action::play(0), &NoResp, &SandThenFlurry);
        assert_eq!(gs.players[0].vitality, 29);
        assert_eq!(gs.players[0].main_deck[0].uid, flash);
        assert!(gs.stack.is_empty());
    }

    struct Respond(Action);
    impl Policy for Respond {
        fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
        fn respond_to_stack(&self, _: &GameState, _: usize) -> Option<Action> { Some(self.0) }
    }

    #[test]
    fn neutral_mana_cannot_pay_colored_but_colored_pays_gray() {
        let mut gs = dummy();
        let p = &mut gs.players[0];
        p.sources_total = 0;
        p.floating_neutral = 2;
        assert!(!gs.can_pay(0, 1, 0));
        assert!(gs.can_pay(0, 0, 2));
        gs.players[0].floating_colored = 2;
        assert!(gs.can_pay(0, 1, 3));
        gs.pay_cost(0, 1, 3);
        assert_eq!(gs.players[0].available_total_mana(), 0);
        assert_eq!(gs.players[0].sources_tapped, 0);
    }

    #[test]
    fn each_failed_draw_creates_one_opposing_reaper() {
        let mut gs = dummy();
        gs.players[0].main_deck.truncate(1);
        assert!(gs.draw_card(0).is_some());
        assert!(gs.draw_card(0).is_none());
        assert!(gs.draw_card(0).is_none());
        assert_eq!(gs.players[0].hand.len(), 1);
        assert!(gs.players[0].board.is_empty());
        assert_eq!(gs.players[1].board.iter().map(|p| p.name()).collect::<Vec<_>>(), ["The Grim Reaper"; 2]);
    }

    #[test]
    fn sand_monster_is_only_an_interrupt_not_a_main_phase_patron() {
        let mut gs = dummy();
        let uid = give(&mut gs, 0, "Sand Monster");
        assert_eq!(legal_actions(&gs, 0), [Action::Pass]);
        play(&mut gs, 0, uid, 0);
        assert_eq!(gs.players[0].hand[0].uid, uid);
        assert!(gs.players[0].board.is_empty());
        assert_eq!(gs.players[0].sources_tapped, 0);
    }

    #[test]
    fn attacker_pass_gives_defender_a_preblock_window_on_an_empty_stack() {
        let mut gs = dummy();
        let attacker = place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
        let flurry = give(&mut gs, 1, "Flurry");
        let cast = CombatScript { play: Action::play(0), before: true, block: None };
        attack(&mut gs, &NoResp, &cast);
        assert!(gs.players[1].graveyard.iter().any(|c| c.uid == flurry));
        assert_eq!(gs.players[1].vitality, 25); // Attack plus Flurry's damage to both heroes.
        assert_eq!(gs.players[0].vitality, 29);
        let (p, i) = gs.find_patron(attacker).unwrap();
        assert_eq!(gs.players[p].board[i].vitality, 2);
    }

    #[test]
    fn combat_fast_stack_waits_until_after_blockers_and_admits_a_fast_response() {
        struct FastDefender(u32);
        impl Policy for FastDefender {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], _: bool, actions: &[Action]) -> usize {
                actions.iter().position(|a| *a == Action::play(0)).unwrap_or(0)
            }
            fn choose_blocks(&self, gs: &GameState, p: usize, _: &[AttackerInfo]) -> Vec<Option<u32>> {
                assert_eq!(gs.stack.len(), 2);
                assert_eq!(gs.players[p].board[0].uid, self.0);
                assert_eq!(gs.players[p].board[0].vitality, 1);
                vec![Some(self.0)]
            }
        }
        let mut gs = dummy();
        place(&mut gs, 0, "Greedy Goblin", 4, 4, 0, false);
        let blocker = place(&mut gs, 1, "Greedy Goblin", 1, 1, 0, false);
        give(&mut gs, 0, "Flurry");
        give(&mut gs, 1, "Flurry");
        let atk = CombatScript { play: Action::play(0), before: true, block: None };
        attack(&mut gs, &atk, &FastDefender(blocker));
        assert_eq!(gs.players[0].vitality, 28);
        assert_eq!(gs.players[1].vitality, 24);
        assert_eq!(gs.players[0].board[0].vitality, 2);
        assert!(gs.find_patron(blocker).is_none());
        assert!(gs.stack.is_empty());
    }

    #[test]
    fn shifting_entropy_slows_instant_spells_but_not_instant_patrons() {
        struct Beta;
        impl Policy for Beta {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], before: bool, actions: &[Action]) -> usize {
                if !before { return 0; }
                let Some(beta) = actions.iter().position(|a| *a == Action::play(1)) else { return 0; };
                assert!(actions.contains(&Action::play(0))); // Mana Shield is Fast over the opener.
                beta
            }
            fn choose_blocks(&self, gs: &GameState, p: usize, _: &[AttackerInfo]) -> Vec<Option<u32>> {
                assert_eq!(gs.players[p].board[0].name(), "Beta Defender");
                vec![Some(gs.players[p].board[0].uid)]
            }
        }
        let mut gs = dummy();
        let entropy = give(&mut gs, 0, "Shifting Entropy");
        play(&mut gs, 0, entropy, 0);
        place(&mut gs, 0, "Greedy Goblin", 4, 4, 0, false);
        give(&mut gs, 1, "Mana Shield");
        give(&mut gs, 1, "Beta Defender");
        open_combat(&mut gs, &Beta);
        assert_eq!(gs.players[1].vitality, 30);
        assert_eq!(gs.players[1].sources_tapped, 2);
        assert_eq!(gs.players[1].hand[0].name(), "Mana Shield");
    }

    #[test]
    fn instant_mana_shield_resolves_in_time_to_assign_its_tokens() {
        struct Shields;
        impl Policy for Shields {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn choose_combat_play(&self, _: &GameState, _: usize, _: &[AttackerInfo], before: bool, actions: &[Action]) -> usize {
                if before { actions.iter().position(|a| *a == Action::play(0)).unwrap_or(0) } else { 0 }
            }
            fn choose_blocks(&self, gs: &GameState, p: usize, _: &[AttackerInfo]) -> Vec<Option<u32>> {
                assert_eq!(gs.stack.len(), 1); // Only the Fast opener remains.
                assert_eq!(gs.players[p].board.len(), 2);
                vec![Some(gs.players[p].board[0].uid)]
            }
        }
        let mut gs = dummy();
        gs.players[1].vitality = 4;
        place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
        give(&mut gs, 1, "Mana Shield");
        open_combat(&mut gs, &Shields);
        assert_eq!(gs.players[1].vitality, 4);
        assert_eq!(gs.players[1].board.len(), 1);
        assert_eq!(gs.players[1].sources_tapped, 4);
        assert!(gs.players[1].graveyard.iter().all(|c| c.name() != "Mana Shield Token"));
    }

    #[test]
    fn fast_decapitate_resolves_after_block_assignment_before_damage() {
        let mut gs = dummy();
        place(&mut gs, 0, "Greedy Goblin", 4, 3, 0, false);
        let blocker = place(&mut gs, 1, "Rockfaced Troll", 3, 5, 0, false);
        gs.players[1].board[0].vitality -= 1; // damaged, not unkillably healthy
        let decap = give(&mut gs, 0, "Decapitate");
        let a = CombatScript { play: Action::play_target(0, blocker), before: false, block: None };
        give(&mut gs, 1, "Banish");
        let arena = give(&mut gs, 0, "Warped Reality");
        play(&mut gs, 0, arena, 0);
        let response = Action::play_at(0, arena, 0, 5, 0);
        let d = CombatScript { play: response, before: false, block: Some(blocker) };
        attack(&mut gs, &a, &d);
        assert!(gs.find_patron(blocker).is_none());
        assert_eq!(gs.players[0].graveyard[0].uid, decap);
        assert_eq!(gs.players[1].graveyard[0].uid, blocker);
        assert_eq!(gs.players[1].vitality, 26);
        assert_eq!(gs.players[0].board[0].vitality, 3);
        assert!(gs.stack.is_empty());
    }

    #[test]
    fn flame_spear_needs_a_speed_change_to_play_after_blockers() {
        for fast in [false, true] {
            let mut gs = dummy();
            place(&mut gs, 0, "Greedy Goblin", 4, 4, 0, false);
            let blocker = place(&mut gs, 1, "Greedy Goblin", 1, 3, 0, false);
            give(&mut gs, 0, "Flame Spear");
            if fast {
                std::sync::Arc::make_mut(&mut gs.overrides).insert(id("Flame Spear"), crate::state::CardOverride { speed: Some(1), ..Default::default() });
            }
            let a = CombatScript { play: Action::play_target(0, blocker), before: false, block: None };
            give(&mut gs, 1, "Banish");
            let arena = give(&mut gs, 0, "Warped Reality");
            play(&mut gs, 0, arena, 0);
            let response = Action::play_at(0, arena, 0, 5, 0);
            let d = CombatScript { play: response, before: false, block: Some(blocker) };
            attack(&mut gs, &a, &d);
            assert_eq!(gs.players[1].vitality, if fast { 24 } else { 30 }); // 4 combat + 2 excess when Fast
            assert_eq!(gs.players[0].hand.len(), usize::from(!fast));
            assert_eq!(gs.players[0].board[0].vitality, if fast { 4 } else { 3 });
        }
    }

    #[test]
    fn flame_spear_is_five_and_friendly_cleaving_hits_the_opponent() {
        let mut gs = dummy();
        let friendly = place(&mut gs, 0, "Greedy Goblin", 2, 3, 0, false);
        let spear = give(&mut gs, 0, "Flame Spear");
        assert!(legal_actions(&gs, 0).contains(&Action::play_target(0, friendly)));
        play(&mut gs, 0, spear, friendly);
        assert!(gs.find_patron(friendly).is_none());
        assert_eq!(gs.players[0].vitality, 30);
        assert_eq!(gs.players[1].vitality, 28);
    }

    #[test]
    fn fast_responses_are_lifo_and_invalid_target_voids_entire_spell() {
        let mut gs = dummy();
        let target = place(&mut gs, 1, "Greedy Goblin", 2, 1, 0, false);
        let tp = give(&mut gs, 0, "Time Passage");
        let flurry = give(&mut gs, 1, "Flurry");
        let deck_len = gs.players[0].main_deck.len();
        apply_action(&mut gs, 0, Action::play_at(0, target, 1, 1, 1), &NoResp, &Respond(Action::play(0)));
        assert!(gs.find_patron(target).is_none());
        assert_eq!(gs.players[0].main_deck.len(), deck_len); // no milling when the spell fizzles
        assert_eq!(gs.players[0].graveyard[0].uid, tp);
        assert!(gs.players[1].graveyard.iter().any(|c| c.uid == flurry));
        assert_eq!(gs.players[0].sources_tapped, 2); // paid mana isn't refunded
        assert!(gs.stack.is_empty());
    }

    #[test]
    fn flash_interrupt_is_instant_for_one_mana_and_greed_waits_to_resolve() {
        struct InspectAndFlash(usize);
        impl Policy for InspectAndFlash {
            fn choose_action(&self, _: &GameState, _: usize, _: &[Action]) -> usize { 0 }
            fn respond_to_stack(&self, gs: &GameState, _: usize) -> Option<Action> {
                let top = gs.stack.last().unwrap();
                assert_eq!(top.card.as_ref().unwrap().name(), "Greedy Goblin");
                assert_eq!(gs.players[0].main_deck.len(), self.0, "Greed must not draw at cast time");
                if gs.players[1].sources_tapped == 0 { Some(Action::play(0)) } else { None }
            }
        }
        let mut gs = dummy();
        gs.players[1].sources_total = 1;
        let goblin = give(&mut gs, 0, "Greedy Goblin");
        give(&mut gs, 1, "Flash of Knowledge");
        let before = gs.players[0].main_deck.len();
        let greed = legal_actions(&gs, 0).into_iter().find(|a| matches!(a, Action::PlayCard { alt_mode: 2, .. })).unwrap();
        apply_action(&mut gs, 0, greed, &NoResp, &InspectAndFlash(before));
        assert_eq!(gs.players[0].sources_tapped, 3);
        assert_eq!(gs.players[0].hand.len(), 1);
        assert_ne!(gs.players[0].hand[0].uid, goblin);
        assert_eq!(gs.players[1].sources_tapped, 1);
        assert_eq!(gs.players[1].hand.len(), 2);
        assert!(gs.stack.is_empty());
    }

    #[test]
    fn time_passage_can_target_a_hero_but_cannot_cast_without_two_cards() {
        let mut gs = dummy();
        gs.players[0].main_deck.truncate(1);
        give(&mut gs, 0, "Time Passage");
        let burn = Action::play_at(0, 0, 1, 2, 1);
        assert_eq!(legal_actions(&gs, 0), [Action::Pass]);
        apply_action(&mut gs, 0, burn, &NoResp, &NoResp);
        assert_eq!(gs.players[0].sources_tapped, 0);
        let uid = gs.new_uid();
        gs.players[0].main_deck.push(CardInst { uid, id: id("Greedy Goblin"), owner: 0, wither_penalty: 0 });
        assert!(legal_actions(&gs, 0).contains(&burn));
        apply_action(&mut gs, 0, burn, &NoResp, &NoResp);
        assert!(gs.players[0].main_deck.is_empty());
        assert_eq!(gs.players[1].vitality, 27);
        assert_eq!(gs.players[0].graveyard.len(), 3);
    }

    #[test]
    fn targeted_removal_rejects_spellguard_and_slumber_but_meteor_is_untargeted() {
        let mut gs = dummy();
        let guard = place(&mut gs, 1, "Null Golem", 3, 3, 0, false);
        let sleeping = place(&mut gs, 1, "Greedy Goblin", 2, 2, 2, false);
        let normal = place(&mut gs, 1, "Greedy Goblin", 2, 2, 0, false);
        give(&mut gs, 0, "Mana Slice");
        for uid in [guard, sleeping] {
            let cast = Action::play_target(0, uid);
            assert!(!legal_actions(&gs, 0).contains(&cast));
            apply_action(&mut gs, 0, cast, &NoResp, &NoResp);
        }
        assert_eq!(gs.players[0].sources_tapped, 0);
        let meteor = give(&mut gs, 0, "Meteor Shower");
        play(&mut gs, 0, meteor, 0);
        // Spellguard is immune to spell damage (including untargeted Meteor Shower / Flurry).
        assert!(gs.find_patron(normal).is_none());
        let (_, gi) = gs.find_patron(guard).unwrap();
        assert_eq!(gs.players[1].board[gi].vitality, 3);
        let (_, si) = gs.find_patron(sleeping).unwrap();
        assert_eq!(gs.players[1].board[si].vitality, 2);
        assert_eq!(gs.players[1].vitality, 25);
        let flurry = give(&mut gs, 0, "Flurry");
        play(&mut gs, 0, flurry, 0);
        let (_, gi2) = gs.find_patron(guard).unwrap();
        assert_eq!(gs.players[1].board[gi2].vitality, 3);
        assert_eq!(gs.players[1].vitality, 24);
    }

    #[test]
    fn spellguard_blocks_untargeted_spells_when_awake_but_slumber_overrides_keywords() {
        let mut gs = dummy();
        let awake_guard = place(&mut gs, 1, "Null Golem", 2, 2, 0, false);
        let sleeping_guard = place(&mut gs, 1, "Null Golem", 2, 2, 2, false);
        let es = give(&mut gs, 0, "Eternal Slumber");
        play(&mut gs, 0, es, 0);
        // Sleeping patron loses Spellguard while asleep -> destroyed; awake Spellguard stays awake.
        assert!(gs.find_patron(sleeping_guard).is_none());
        let (_, ai) = gs.find_patron(awake_guard).unwrap();
        assert!(!gs.players[1].board[ai].is_asleep());

        // Awake Spellguard is also immune to Galactic Collapse; a second sleeping Spellguard can be awakened by Eclipse.
        gs.players[0].sources_tapped = 0;
        let sleeping_guard2 = place(&mut gs, 1, "Null Golem", 2, 2, 2, false);
        let eclipse = give(&mut gs, 0, "Eclipse the Sun");
        play(&mut gs, 0, eclipse, 0);
        let (_, si2) = gs.find_patron(sleeping_guard2).unwrap();
        assert!(!gs.players[1].board[si2].is_asleep());

        gs.active_player = 1;
        gs.players[1].sources_tapped = 0;
        let gc = give(&mut gs, 1, "Galactic Collapse");
        play(&mut gs, 1, gc, 0);
        assert!(gs.find_patron(awake_guard).is_some());
        assert!(gs.find_patron(sleeping_guard2).is_some());
    }

    #[test]
    fn banish_exiles_board_cards_instead_of_destroying_them() {
        for (name, kind) in [("Kingslayer", 3), ("The Godrays", 4), ("Warped Reality", 5), ("Death Ward", 6)] {
            let mut gs = dummy();
            gs.active_player = 1;
            let target = give(&mut gs, 1, name);
            play(&mut gs, 1, target, 0);
            gs.active_player = 0;
            give(&mut gs, 0, "Banish");
            let cast = Action::play_at(0, target, 1, kind, 0);
            assert!(legal_actions(&gs, 0).contains(&cast), "missing target {name}");
            apply_action(&mut gs, 0, cast, &NoResp, &NoResp);
            assert_eq!(gs.players[1].exile[0].uid, target);
            assert!(gs.players[1].hand.is_empty(), "exile must not trigger Wither");
            assert!(gs.players[1].graveyard.is_empty());
            assert!(gs.players[1].weapon.is_none() && gs.players[1].nodes.is_empty()
                && gs.players[1].runes.is_empty() && gs.arena.is_none());
        }
    }

    #[test]
    fn omega_destruction_exiles_but_decapitate_obliterates() {
        let mut gs = dummy();
        let destroyed = place(&mut gs, 1, "Omega Defender", 0, 8, 0, false);
        gs.apply_patron_damage(1, 0, 8, false);
        assert_eq!(gs.players[1].exile[0].uid, destroyed);
        let obliterated = place(&mut gs, 1, "Omega Defender", 0, 8, 0, false);
        gs.apply_patron_damage(1, 0, 1, false);
        let decap = give(&mut gs, 0, "Decapitate");
        play(&mut gs, 0, decap, obliterated);
        assert_eq!(gs.players[1].graveyard[0].uid, obliterated);
        assert_eq!(gs.players[1].exile.len(), 1);
    }

    #[test]
    fn replacing_a_kingslayer_triggers_wither_and_reequip_uses_reduced_attack() {
        let mut gs = dummy();
        let king = give(&mut gs, 0, "Kingslayer");
        std::sync::Arc::make_mut(&mut gs.overrides).insert(id("Kingslayer"), crate::state::CardOverride { durability: Some(4), ..Default::default() });
        play(&mut gs, 0, king, 0);
        assert_eq!(gs.players[0].weapon.as_ref().unwrap().durability, 2);
        let axe = give(&mut gs, 0, "Crimson Stained Axe");
        play(&mut gs, 0, axe, 0);
        assert_eq!(gs.players[0].hand[0].uid, king);
        assert_eq!(gs.players[0].hand[0].wither_penalty, 1);
        gs.players[0].sources_tapped = 0;
        play(&mut gs, 0, king, 0);
        assert_eq!(gs.players[0].weapon.as_ref().unwrap().attack, 4);
        assert_eq!(gs.players[0].graveyard[0].uid, axe);
    }

    fn built_in_policies() -> [Box<dyn Policy>; 7] {
        use crate::{agents::HeuristicPolicy, fastflatmc_agent::FastFlatMcPolicy,
                    ismcts_agent::IsmctsPolicy, linear_agent::LinearPolicy, nnue_agent::NnuePolicy};
        [Box::new(HeuristicPolicy), Box::new(LinearPolicy { weights: [0.0; 21] }),
         Box::new(FastFlatMcPolicy::default()),
         Box::new(FastFlatMcPolicy { linear_rollout: true, ..Default::default() }),
         Box::new(NnuePolicy::default()),
         Box::new(FastFlatMcPolicy { nnue_rollout: true, ..Default::default() }),
         Box::new(IsmctsPolicy::default())]
    }

    fn spear_and_omega(omega_vitality: i32) -> (GameState, u32) {
        let mut gs = dummy();
        gs.players[0].vitality = 4;
        let ks = give(&mut gs, 0, "Kingslayer");
        play(&mut gs, 0, ks, 0);
        let omega = place(&mut gs, 1, "Omega Defender", 0, omega_vitality, 0, false);
        for _ in 0..6 {
            let uid = gs.new_uid();
            gs.move_to_graveyard(1, CardInst { uid, id: id("Flurry"), owner: 1, wither_penalty: 0 });
        }
        (gs, omega)
    }

    #[test]
    fn agents_pass_instead_of_dying_to_omega_retaliation() {
        use crate::{engine::apply_action_eval, linear_agent::LinearPolicy};
        let (gs, _omega) = spear_and_omega(8);
        let actions = legal_actions(&gs, 0);
        assert!(actions.contains(&Action::Attack { attacker_set: 0 }));
        for &action in actions.iter().skip(1) {
            let mut sim = gs.clone();
            apply_action_eval(&mut sim, 0, action);
            assert_eq!(sim.winner, Some(1), "{action:?} should be legal but lethal to the attacker");
        }
        for policy in built_in_policies() {
            assert_eq!(actions[policy.choose_action(&gs, 0, &actions)], Action::Pass);
        }
        // The fitted weights used to reward putting the still-living Omega
        // to sleep, even though it had already killed the attacker.
        assert_eq!(actions[LinearPolicy::default().choose_action(&gs, 0, &actions)], Action::Pass);
    }

    #[test]
    fn sand_spear_slumbers_before_retaliation() {
        let mut gs = dummy();
        gs.players[0].vitality = 4;
        let spear = give(&mut gs, 0, "Sand Spear");
        play(&mut gs, 0, spear, 0);
        let omega = place(&mut gs, 1, "Omega Defender", 0, 8, 0, false);
        for _ in 0..6 {
            let uid = gs.new_uid();
            gs.move_to_graveyard(1, CardInst { uid, id: id("Flurry"), owner: 1, wither_penalty: 0 });
        }
        let mut sim = gs.clone();
        crate::engine::apply_action_eval(&mut sim, 0, Action::HeroAttackPatron { target_uid: omega });
        assert_eq!(sim.winner, None);
        assert_eq!(sim.players[0].vitality, 4);
        let (_, idx) = sim.find_patron(omega).unwrap();
        assert_eq!(sim.players[1].board[idx].vitality, 6);
        assert_eq!(sim.players[1].board[idx].slumber_counters, 2);
    }

    #[test]
    fn a_safe_first_strike_into_omega_is_still_available_to_agents() {
        use crate::{agents::{with_terminal_guard, HeuristicPolicy}, engine::apply_action_eval, linear_agent::LinearPolicy};
        let (gs, omega) = spear_and_omega(2);
        let strike = Action::HeroAttackPatron { target_uid: omega };
        let actions = [Action::Pass, strike];
        let mut sim = gs.clone();
        apply_action_eval(&mut sim, 0, strike);
        assert!(sim.winner.is_none());
        assert_eq!(sim.players[0].vitality, 4);
        assert!(sim.find_patron(omega).is_none());
        assert_eq!(HeuristicPolicy.choose_action(&gs, 0, &actions), 1);
        let mut weights = [0.0; 21];
        weights[3] = 1.0; // Prefer removing opposing awake attack.
        assert_eq!(LinearPolicy { weights }.choose_action(&gs, 0, &actions), 1);

        let (mut gs, omega) = spear_and_omega(8);
        let other = place(&mut gs, 1, "Greedy Goblin", 2, 2, 0, false);
        let safe = Action::HeroAttackPatron { target_uid: other };
        let actions = [Action::Pass, Action::HeroAttackPatron { target_uid: omega }, safe];
        let chosen = with_terminal_guard(&gs, 0, &actions, |choices| {
            assert_eq!(choices, [Action::Pass, safe]);
            1
        });
        assert_eq!(chosen, 2); // Returned index is in the original action list.
    }

    #[test]
    fn agents_also_reject_a_self_lethal_spell() {
        let mut gs = dummy();
        gs.players[0].vitality = 1;
        give(&mut gs, 0, "Flurry");
        let actions = legal_actions(&gs, 0);
        assert_eq!(actions, [Action::Pass, Action::play(0)]);
        for policy in built_in_policies() {
            assert_eq!(actions[policy.choose_action(&gs, 0, &actions)], Action::Pass);
        }
    }

    #[test]
    fn agents_take_modeled_lethal_before_scoring_a_nonterminal_move() {
        use crate::engine::apply_action_eval;
        let mut gs = dummy();
        gs.players[1].vitality = 3;
        give(&mut gs, 0, "Greedy Goblin");
        give(&mut gs, 0, "Time Passage");
        let actions = legal_actions(&gs, 0);
        let lethal = Action::play_at(1, 0, 1, 2, 1);
        assert!(actions.contains(&lethal));
        assert!(actions.contains(&Action::play(0)));
        let mut sim = gs.clone();
        apply_action_eval(&mut sim, 0, lethal);
        assert_eq!(sim.winner, Some(0));
        // Linear in the fixture uses zero weights, so lethal wouldn't beat Pass
        // without explicitly reading the result of the simulated action.
        for policy in built_in_policies() {
            assert_eq!(actions[policy.choose_action(&gs, 0, &actions)], lethal);
        }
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
        // P0: Timeless Champion (immune to exile) and Null Golem (Spellguard) survive; Displaced Warrior is exiled
        assert_eq!(gs.players[0].board.len(), 2);
        assert_eq!(gs.players[0].board[0].name(), "Timeless Champion");
        assert_eq!(gs.players[0].board[1].name(), "Null Golem");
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

    // --- Mana Shield summons two 0/2 tokens in v12; cost scales with sources ---
    #[test]
    fn mana_shield_tokens() {
        let mut gs = dummy();
        gs.active_player = 1;
        gs.players[1].sources_total = 7; // cost = max(1, 7-6) = 1
        let (col, _g) = gs.card_cost(1, id("Mana Shield"));
        assert_eq!(col, 1);
        let ms = give(&mut gs, 1, "Mana Shield");
        play(&mut gs, 1, ms, 0);
        assert_eq!(gs.players[1].board.len(), 2);
        assert!(gs.players[1].board.iter().all(|p| p.vitality == 2 && p.base_attack == 0));
    }

    #[test]
    fn v11_overrides_restore_costs_and_stats_against_v12_defaults() {
        use crate::state::CardOverride;

        for archived in [false, true] {
            let mut gs = dummy();
            if archived {
                let ov = std::sync::Arc::make_mut(&mut gs.overrides);
                ov.insert(id("Repress"), CardOverride { gray_cost: Some(0), ..Default::default() });
                ov.insert(id("Meteor Shower"), CardOverride { colored_cost: Some(7), ..Default::default() });
                ov.insert(id("Mana Shield Token"), CardOverride { vitality: Some(3), ..Default::default() });
                ov.insert(id("Null Golem"), CardOverride { attack: Some(3), vitality: Some(3), ..Default::default() });
            }
            gs.players[0].sources_total = 1;
            give(&mut gs, 0, "Repress");
            let payment = give(&mut gs, 0, "Time Passage");
            let cast = pay_with_hand(0, payment);
            assert_eq!(legal_actions(&gs, 0).contains(&cast), archived);
            apply_action(&mut gs, 0, cast, &NoResp, &NoResp);
            assert_eq!(gs.players[0].exile.len(), usize::from(archived));
            if !archived {
                gs.players[0].floating_neutral = 1;
                apply_action(&mut gs, 0, cast, &NoResp, &NoResp);
                assert_eq!(gs.players[0].exile[0].uid, payment);
                assert_eq!(gs.players[0].floating_neutral, 0);
            }

            gs.players[0].sources_total = 7;
            gs.players[0].sources_tapped = 0;
            gs.players[0].hand.clear();
            let meteor = give(&mut gs, 0, "Meteor Shower");
            assert_eq!(legal_actions(&gs, 0).contains(&Action::play(0)), archived);
            play(&mut gs, 0, meteor, 0);
            assert_eq!(gs.players[1].vitality, if archived { 25 } else { 30 });
            if !archived {
                gs.players[0].sources_total = 8;
                play(&mut gs, 0, meteor, 0);
                assert_eq!(gs.players[1].vitality, 25);
            }

            gs.players[0].sources_tapped = 0;
            let shield = give(&mut gs, 0, "Mana Shield");
            play(&mut gs, 0, shield, 0);
            let stat = if archived { 3 } else { 2 };
            assert_eq!(gs.players[0].board.len(), 2);
            assert!(gs.players[0].board.iter().all(|pt| pt.vitality == stat));
            let golem = give(&mut gs, 0, "Null Golem");
            play(&mut gs, 0, golem, 0);
            let pt = gs.players[0].board.last().unwrap();
            assert_eq!((pt.vitality, pt.current_attack(&gs)), (stat, stat));
            assert!(pt.has_keyword(Keywords::SPELLGUARD));
        }
    }

    #[test]
    fn dynamic_cost_uses_archived_printed_cost_as_its_base() {
        let mut gs = dummy();
        let dragon = id("Slumbering Dragon");
        std::sync::Arc::make_mut(&mut gs.overrides).insert(dragon, crate::state::CardOverride { colored_cost: Some(12), ..Default::default() });
        let uid = gs.new_uid();
        gs.move_to_graveyard(0, CardInst { uid, id: id("Time Passage"), owner: 0, wither_penalty: 0 });
        assert_eq!(gs.printed_total_cost(dragon), 12);
        assert_eq!(gs.card_cost(0, dragon), (11, 0));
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
        let hi = gs.players[1].hand.iter().position(|c| c.uid == msl1).unwrap();
        let slice = Action::play_target(hi, hl);
        apply_action(&mut gs, 1, slice, &NoResp, &NoResp);
        assert!(gs.find_patron(hl).is_some()); // no open window
        attack(&mut gs, &NoResp, &CombatScript { play: slice, before: false, block: None });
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

    #[test]
    fn exact_dfs_blocking_survives_mixed_attack() {
        use crate::agents::heuristic_block_plan;
        let mut gs = dummy();
        gs.players[1].vitality = 5;
        // 4/2 First Strike + 4/3 vanilla vs 2/5 + 2/2 blockers:
        // Putting 2/5 on First Strike kills 4/2 and survives at 1 HP; 2/2 chumps 4/3.
        let a1 = place(&mut gs, 0, "Heedless Legionnaire", 4, 2, 0, false);
        let a2 = place(&mut gs, 0, "Minotaur", 4, 3, 0, false);
        let b_big = place(&mut gs, 1, "Beta Defender", 2, 5, 0, false);
        let b_small = place(&mut gs, 1, "Beta Defender", 2, 2, 0, false);
        let attackers = [
            AttackerInfo { uid: a1, is_hero: false, attack: 4, keywords: Keywords::FIRST_STRIKE, vitality: 2, blocker_uid: None },
            AttackerInfo { uid: a2, is_hero: false, attack: 4, keywords: 0, vitality: 3, blocker_uid: None },
        ];
        let plan = heuristic_block_plan(&gs, 1, &attackers);
        assert_eq!(plan[0], Some(b_big));
        assert_eq!(plan[1], Some(b_small));
    }

    #[test]
    fn heuristic_holds_mana_shield_and_arcadia_mana_and_spares_unused_dork() {
        use crate::agents::HeuristicPolicy;
        let mut gs = dummy();
        gs.players[0].color = Faction::Arcadia;
        gs.players[0].sources_total = 3;
        gs.players[0].sources_tapped = 0;
        gs.players[1].sources_total = 4;
        place(&mut gs, 1, "Greedy Goblin", 2, 2, 0, false);
        place(&mut gs, 1, "Crimson Cavalier", 3, 2, 0, false);
        // Holding Beta Defender (hold=2) + Mind Scramble (cost 2, 3-2=1 < 2) + unused Scarlet Defect.
        give(&mut gs, 0, "Beta Defender");
        give(&mut gs, 0, "Mind Scramble");
        place(&mut gs, 0, "Scarlet Defect", 1, 1, 0, false);
        let actions = legal_actions(&gs, 0);
        // Should Pass to keep Beta Defender mana open rather than casting Mind Scramble or saccing Scarlet Defect.
        assert_eq!(actions[HeuristicPolicy.choose_action(&gs, 0, &actions)], Action::Pass);
    }

    #[test]
    fn defender_cracks_prismatic_crystal_and_finishes_blocked_attacker_with_mana_slice() {
        use crate::{agents::HeuristicPolicy, linear_agent::LinearPolicy};
        let linear = LinearPolicy::default();
        for defender in [&HeuristicPolicy as &dyn Policy, &linear] {
            let mut gs = dummy();
            gs.players[1].vitality = 6;
            gs.players[1].sources_total = 1;
            gs.players[1].sources_tapped = 0;
            let atk_uid = place(&mut gs, 0, "Alpha Defender", 6, 6, 0, false);
            give(&mut gs, 1, "Prismatic Crystal");
            give(&mut gs, 1, "Beta Defender");
            // The pass resolving Crystal does not spend the defender's
            // chance to cast Beta before blocks.
            attack(&mut gs, &NoResp, defender);
            assert_eq!(gs.winner, None);
            assert_eq!(gs.players[1].vitality, 6);
            assert!(gs.find_patron(atk_uid).is_some());

            // With vitality=10, 2/2 Beta Defender blocks the 4/4 attacker and Mana Slice finishes it after blockers.
            let mut gs2 = dummy();
            gs2.players[1].vitality = 10;
            gs2.players[1].sources_total = 2;
            gs2.players[1].sources_tapped = 0;
            let atk2 = place(&mut gs2, 0, "Crimson Cavalier", 4, 4, 0, false);
            place(&mut gs2, 1, "Beta Defender", 2, 2, 0, false);
            give(&mut gs2, 1, "Mana Slice");
            attack(&mut gs2, &NoResp, defender);
            assert!(gs2.find_patron(atk2).is_none());
            assert_eq!(gs2.players[1].floating_colored, 1); // out-of-turn refund
        }
    }

    #[test]
    fn both_default_policies_respond_on_stack_and_pay_outrider() {
        use crate::{agents::HeuristicPolicy, linear_agent::LinearPolicy};
        let linear = LinearPolicy::default();
        for policy in [&HeuristicPolicy as &dyn Policy, &linear] {
            let mut gs = dummy();
            gs.players[0].vitality = 20;
            assert!(policy.outrider_pay(&gs, 0, 3));
            gs.players[0].vitality = 4;
            assert!(!policy.outrider_pay(&gs, 0, 3));

            // Stack response: P0 (active) casts Mind Scramble, P1 responds with Flash of Knowledge (1B Instant).
            let mut gs2 = dummy();
            gs2.players[1].sources_total = 3;
            gs2.players[1].sources_tapped = 0;
            give(&mut gs2, 0, "Mind Scramble");
            let fok_deck_len = gs2.players[1].main_deck.len();
            give(&mut gs2, 1, "Flash of Knowledge");
            apply_action(&mut gs2, 0, Action::play(0), &NoResp, policy);
            assert_eq!(gs2.players[1].main_deck.len(), fok_deck_len - 2);
            assert_eq!(gs2.players[1].sources_tapped, 1);
        }
    }

    #[test]
    fn retrospection_exiles_gy_spell_and_casts_from_playable_exile_this_turn_only() {
        let mut gs = dummy();
        let uid_ban = gs.new_uid();
        gs.move_to_graveyard(0, CardInst { uid: uid_ban, id: id("Banish"), owner: 0, wither_penalty: 0 });
        let opp_pat = place(&mut gs, 1, "Rockfaced Troll", 6, 7, 0, false);
        give(&mut gs, 0, "Retrospection");
        let actions = legal_actions(&gs, 0);
        let retro_act = Action::play_at(0, uid_ban, 0, 7, 0);
        assert!(actions.contains(&retro_act));
        apply_action(&mut gs, 0, retro_act, &NoResp, &NoResp);
        assert!(gs.players[0].graveyard.iter().any(|c| c.name() == "Retrospection"));
        assert!(!gs.players[0].graveyard.iter().any(|c| c.uid == uid_ban));
        assert_eq!(gs.players[0].playable_exile.len(), 1);
        assert!(gs.players[0].exile.iter().any(|c| c.uid == uid_ban));

        let ex_actions = legal_actions(&gs, 0);
        let cast_ban = ex_actions.iter().copied().find(|a| matches!(a, Action::PlayExile { target_uid, target_kind: 1, .. } if *target_uid == opp_pat)).unwrap();
        apply_action(&mut gs, 0, cast_ban, &NoResp, &NoResp);
        assert!(gs.find_patron(opp_pat).is_none());
        assert!(gs.players[1].exile.iter().any(|c| c.uid == opp_pat));
        assert!(gs.players[0].playable_exile.is_empty());
        assert!(gs.players[0].graveyard.iter().any(|c| c.uid == uid_ban));

        // Expiration: if uncast, playable_exile expires at end of turn while card stays in exile.
        let mut gs2 = dummy();
        let uid_ms = gs2.new_uid();
        gs2.move_to_graveyard(0, CardInst { uid: uid_ms, id: id("Mana Slice"), owner: 0, wither_penalty: 0 });
        give(&mut gs2, 0, "Retrospection");
        apply_action(&mut gs2, 0, Action::play_at(0, uid_ms, 0, 7, 0), &NoResp, &NoResp);
        assert_eq!(gs2.players[0].playable_exile.len(), 1);
        gs2.turn_number += 0;
        gs2.players[0].playable_exile.retain(|(_, t)| *t > gs2.turn_number);
        assert!(gs2.players[0].playable_exile.is_empty());
        assert!(gs2.players[0].exile.iter().any(|c| c.uid == uid_ms));
    }

    #[test]
    fn drakespotter_exiles_dragon_and_casts_it_from_playable_exile() {
        let mut gs = dummy();
        gs.players[0].main_deck.clear();
        let cd_uid = gs.new_uid();
        gs.players[0].main_deck.push(CardInst { uid: cd_uid, id: id("Chained Dragon"), owner: 0, wither_penalty: 0 });
        give(&mut gs, 0, "Drakespotter");
        apply_action(&mut gs, 0, Action::play(0), &NoResp, &NoResp);
        assert_eq!(gs.players[0].playable_exile.len(), 1);
        assert!(gs.players[0].exile.iter().any(|c| c.uid == cd_uid));

        let ex_act = legal_actions(&gs, 0).into_iter().find(|a| matches!(a, Action::PlayExile { exile_idx: 0, .. })).unwrap();
        apply_action(&mut gs, 0, ex_act, &NoResp, &NoResp);
        assert!(gs.players[0].playable_exile.is_empty());
        assert!(!gs.players[0].exile.iter().any(|c| c.uid == cd_uid));
        assert!(gs.players[0].board.iter().any(|pt| pt.name() == "Chained Dragon"));
    }

    #[test]
    fn junk_golem_graveyard_cast_respects_extra_tap_flag() {
        let mut gs = dummy();
        gs.players[0].sources_total = 4;
        gs.players[0].sources_tapped = 0;
        let jg_uid = gs.new_uid();
        gs.move_to_graveyard(0, CardInst { uid: jg_uid, id: id("Junk Golem"), owner: 0, wither_penalty: 0 });
        // Default junk_golem_gy_cost == 5 (4 gray + 1 extra tapped source -> needs 5 untapped sources!).
        assert!(!legal_actions(&gs, 0).iter().any(|a| matches!(a, Action::PlayGraveyard { .. })));
        gs.players[0].sources_total = 5;
        let gy_act = legal_actions(&gs, 0).into_iter().find(|a| matches!(a, Action::PlayGraveyard { .. })).unwrap();
        apply_action(&mut gs, 0, gy_act, &NoResp, &NoResp);
        assert_eq!(gs.players[0].sources_tapped, 5);
        assert!(gs.players[0].board.iter().any(|pt| pt.name() == "Junk Golem"));
        assert!(!gs.players[0].graveyard.iter().any(|c| c.uid == jg_uid));
    }

    #[test]
    fn shackling_chains_requires_3_distinct_targets_and_copies_fire_damage() {
        let mut gs = dummy();
        let p1 = place(&mut gs, 1, "Greedy Goblin", 2, 4, 0, false);
        let p2 = place(&mut gs, 1, "Crimson Cavalier", 2, 4, 0, false);
        give(&mut gs, 0, "Shackling Chains");
        // Only 2 patrons on board -> Shackling Chains cannot be cast!
        assert!(!legal_actions(&gs, 0).iter().any(|a| matches!(a, Action::PlayShackling { .. })));

        let p3 = place(&mut gs, 1, "Rockfaced Troll", 6, 7, 0, false);
        let sc_act = legal_actions(&gs, 0).into_iter().find(|a| matches!(a, Action::PlayShackling { .. })).unwrap();
        apply_action(&mut gs, 0, sc_act, &NoResp, &NoResp);
        for uid in [p1, p2, p3] {
            let (tp, i) = gs.find_patron(uid).unwrap();
            assert_eq!(gs.players[tp].board[i].shackle_counters, 1);
        }
        // Fire damage from Flame Spear (5) to p1 copies 5 to p2 and p3!
        let fs = give(&mut gs, 0, "Flame Spear");
        play(&mut gs, 0, fs, p1);
        assert!(gs.find_patron(p1).is_none());
        assert!(gs.find_patron(p2).is_none());
        assert_eq!(gs.players[1].board.iter().find(|pt| pt.uid == p3).unwrap().vitality, 2);
    }

    #[test]
    fn predict_mechanic_on_scholar_clairvoyant_ancient_prophecy_and_mind_scramble() {
        use crate::agents::HeuristicPolicy;
        // Scholar + Clairvoyant Mage Predict with HeuristicPolicy: puts weak cheap cards on bottom and keeps Meteor Shower on top.
        let mut gs = dummy();
        gs.players[0].main_deck.clear();
        let weak1 = CardInst { uid: gs.new_uid(), id: id("Greedy Goblin"), owner: 0, wither_penalty: 0 };
        let weak2 = CardInst { uid: gs.new_uid(), id: id("Scholar of Arcadia"), owner: 0, wither_penalty: 0 };
        let strong = CardInst { uid: gs.new_uid(), id: id("Meteor Shower"), owner: 0, wither_penalty: 0 };
        let filler = CardInst { uid: gs.new_uid(), id: id("Null Golem"), owner: 0, wither_penalty: 0 };
        gs.players[0].main_deck = vec![weak1.clone(), strong.clone(), weak2.clone(), filler.clone()].into();
        give(&mut gs, 0, "Clairvoyant Mage");
        apply_action(&mut gs, 0, Action::play(0), &HeuristicPolicy, &NoResp);
        // Predict(3) keeps Meteor Shower (7.5) on top, puts weak1 & weak2 on bottom; then Clairvoyant exiles top (Meteor Shower -> wait: no, Predict(3) leaves [strong, filler, weak1, weak2] -> exiles strong, draws filler!).
        assert!(gs.players[0].exile.iter().any(|c| c.uid == strong.uid));
        assert!(gs.players[0].hand.iter().any(|c| c.uid == filler.uid));

        // Ancient Prophecy deals 2 * bottomed (Keep-all policy -> 0 dmg; HeuristicPolicy at <7 mana -> bottoms all 3 -> 6 dmg).
        let mut gs2 = dummy();
        let tgt = place(&mut gs2, 1, "Rockfaced Troll", 6, 7, 0, false);
        give(&mut gs2, 0, "Ancient Prophecy");
        apply_action(&mut gs2, 0, Action::play_target(0, tgt), &NoResp, &NoResp);
        assert_eq!(gs2.players[1].board[0].vitality, 1);

        // Mind Scramble predicts opponent's top 2 and puts strong card on bottom.
        let mut gs3 = dummy();
        gs3.players[1].main_deck.clear();
        let opp_strong = CardInst { uid: gs3.new_uid(), id: id("Meteor Shower"), owner: 1, wither_penalty: 0 };
        let opp_weak = CardInst { uid: gs3.new_uid(), id: id("Greedy Goblin"), owner: 1, wither_penalty: 0 };
        let opp_mid = CardInst { uid: gs3.new_uid(), id: id("Null Golem"), owner: 1, wither_penalty: 0 };
        gs3.players[1].main_deck = vec![opp_strong.clone(), opp_weak.clone(), opp_mid].into();
        give(&mut gs3, 0, "Mind Scramble");
        apply_action(&mut gs3, 0, Action::play(0), &HeuristicPolicy, &NoResp);
        assert_eq!(gs3.players[1].main_deck[0].uid, opp_weak.uid);
        assert_eq!(gs3.players[1].main_deck.last().unwrap().uid, opp_strong.uid);
    }

    #[test]
    fn sentinel_of_ritual_modifies_slumber_and_plus_counters_only_when_present() {
        use crate::agents::HeuristicPolicy;
        let mut gs = dummy();
        gs.flags.sentinel_targets_sleeping = true;
        let dragon = place(&mut gs, 0, "Slumbering Dragon", 8, 8, 3, false);
        give(&mut gs, 0, "Sentinel of Ritual");
        apply_action(&mut gs, 0, Action::play(0), &HeuristicPolicy, &NoResp);
        assert_eq!(gs.players[0].board.iter().find(|pt| pt.uid == dragon).unwrap().slumber_counters, 2);

        // With no counters on any patron, Sentinel must NOT invent a +1/+1 counter on a vanilla patron.
        let mut gs2 = dummy();
        let van = place(&mut gs2, 0, "Greedy Goblin", 2, 2, 0, false);
        give(&mut gs2, 0, "Sentinel of Ritual");
        apply_action(&mut gs2, 0, Action::play(0), &HeuristicPolicy, &NoResp);
        assert_eq!(gs2.players[0].board.iter().find(|pt| pt.uid == van).unwrap().plus_counters, 0);
    }

    #[test]
    fn chained_dragon_enrage_kills_high_threat_patron_or_hits_hero() {
        use crate::agents::HeuristicPolicy;
        let mut gs = dummy();
        let cd = place(&mut gs, 0, "Chained Dragon", 0, 8, 0, false);
        let threat = place(&mut gs, 1, "Heedless Legionnaire", 4, 2, 0, false); // threat = 4*2.2 + 2*0.9 + 3 = 13.6 >= 7, vit=2 <= 3
        let (p, i) = gs.find_patron(cd).unwrap();
        gs.apply_patron_damage_with(p, i, 3, false, &HeuristicPolicy, &NoResp);
        assert!(gs.find_patron(threat).is_none());
        assert_eq!(gs.players[1].vitality, 30);

        // No killable high-threat patron -> hits opponent hero.
        let (p, i) = gs.find_patron(cd).unwrap();
        gs.apply_patron_damage_with(p, i, 3, false, &HeuristicPolicy, &NoResp);
        assert_eq!(gs.players[1].vitality, 27);
    }

    #[test]
    fn lightning_arena_draw_phase_destroy_and_pay_options() {
        use crate::{agents::HeuristicPolicy, state::Permanent};
        // Option 2: healthy Legion player destroys Lightning for 12 dmg when opp <= 14 HP.
        let mut gs = dummy();
        let uid = gs.new_uid();
        gs.arena = Some(Permanent { uid, id: id("Lightning"), owner: 1, duration: -1 });
        gs.players[0].color = Faction::Legion;
        gs.players[0].vitality = 28;
        gs.players[1].vitality = 12;
        crate::engine::draw_phase(&mut gs, 0, &HeuristicPolicy, &NoResp);
        assert!(gs.arena.is_none());
        assert_eq!(gs.players[0].vitality, 16);
        assert!(gs.players[1].graveyard.iter().any(|c| c.name() == "Lightning"));

        // Option 1: low-HP player pays 2 mana to avoid taking 2 dmg.
        let mut gs2 = dummy();
        let uid2 = gs2.new_uid();
        gs2.arena = Some(Permanent { uid: uid2, id: id("Lightning"), owner: 1, duration: -1 });
        gs2.players[0].vitality = 2;
        gs2.players[0].sources_total = 4;
        crate::engine::draw_phase(&mut gs2, 0, &HeuristicPolicy, &NoResp);
        assert!(gs2.arena.is_some());
        assert_eq!(gs2.players[0].vitality, 2);
        assert_eq!(gs2.players[0].sources_tapped, 2);
    }

    #[test]
    fn linear_uses_main_phase_heuristics_without_vetoing_legal_plays() {
        use crate::{agents::{action_value, HeuristicPolicy}, linear_agent::LinearPolicy};
        let mut gs = dummy();
        give(&mut gs, 0, "Greedy Goblin");
        let actions = legal_actions(&gs, 0);
        let only_prior = LinearPolicy { weights: [0.0; 21] };
        // With no learned preference, Linear follows Heuristic even when it
        // prefers the Goblin's alternate mode over the normal cast.
        let picked = only_prior.choose_action(&gs, 0, &actions);
        assert_ne!(actions[picked], Action::Pass);
        assert_eq!(picked, HeuristicPolicy.choose_action(&gs, 0, &actions));

        let mut gs = dummy();
        gs.players[0].color = Faction::Arcadia;
        give(&mut gs, 0, "Mana Shield");
        let actions = legal_actions(&gs, 0);
        // Heuristic saves Mana Shield for a response. A strong learned board
        // preference can still choose to deploy it in the main phase.
        assert!(action_value(&gs, 0, &Action::play(0)) < 0.0);
        assert_eq!(actions[HeuristicPolicy.choose_action(&gs, 0, &actions)], Action::Pass);
        let mut lin = LinearPolicy { weights: [0.0; 21] };
        lin.weights[5] = 1.0;
        assert_eq!(actions[lin.choose_action(&gs, 0, &actions)], Action::play(0));
    }

    #[test]
    fn linear_spends_crystal_for_an_immediately_unlockable_card() {
        use crate::linear_agent::LinearPolicy;
        let mut gs = dummy();
        gs.players[0].color = Faction::Arcadia;
        gs.players[0].sources_total = 1;
        give(&mut gs, 0, "Prismatic Crystal");
        give(&mut gs, 0, "Beta Defender");
        let actions = legal_actions(&gs, 0);
        let lin = LinearPolicy::default();
        assert_eq!(actions, [Action::Pass, Action::play(0)]);
        assert_eq!(actions[lin.choose_action(&gs, 0, &actions)], Action::play(0));

        apply_action(&mut gs, 0, Action::play(0), &NoResp, &NoResp);
        let actions = legal_actions(&gs, 0);
        assert_eq!(actions[lin.choose_action(&gs, 0, &actions)], Action::play(0));
    }

    #[test]
    fn linear_crystal_requires_a_new_legal_cast() {
        use crate::{engine::apply_action_eval, linear_agent::{score_with, tactical_score, WEIGHTS}};
        for (sources, name) in [(1, "Scholar of Arcadia"), (4, "Banish"), (1, "Repress")] {
            let mut gs = dummy();
            gs.players[0].color = Faction::Arcadia;
            gs.players[0].sources_total = sources;
            give(&mut gs, 0, "Prismatic Crystal");
            give(&mut gs, 0, name);
            let crystal = Action::play(0);
            let mut after = gs.clone();
            apply_action_eval(&mut after, 0, crystal);
            // Scholar was already affordable. Banish has no target. Repress
            // would be affordable, but the spent Crystal can't pay its exile cost.
            let bare = score_with(&WEIGHTS, &after, 0);
            assert!(tactical_score(&WEIGHTS, &gs, 0, crystal, &mut after) <= bare, "{name}");
            assert_eq!(after.players[0].floating_colored, 1);
        }
    }

    #[test]
    fn linear_mana_lookahead_distinguishes_winning_and_losing_casts() {
        use crate::{engine::apply_action_eval, linear_agent::{tactical_score, LinearPolicy}};
        let lin = LinearPolicy { weights: [0.0; 21] };
        let crystal = Action::play(0);
        let mut gs = dummy();
        gs.players[0].sources_total = 1;
        gs.players[1].vitality = 3;
        give(&mut gs, 0, "Prismatic Crystal");
        give(&mut gs, 0, "Time Passage");
        let actions = legal_actions(&gs, 0);
        assert_eq!(actions[lin.choose_action(&gs, 0, &actions)], crystal);

        let mut gs = dummy();
        gs.players[0].sources_total = 0;
        gs.players[0].vitality = 1;
        give(&mut gs, 0, "Prismatic Crystal");
        give(&mut gs, 0, "Flurry");
        let mut after = gs.clone();
        apply_action_eval(&mut after, 0, crystal);
        let mut losing = after.clone();
        apply_action_eval(&mut losing, 0, Action::play(0));
        assert_eq!(losing.winner, Some(1));
        assert_eq!(tactical_score(&lin.weights, &gs, 0, crystal, &mut after), 0.0);
    }

    #[test]
    fn linear_mana_lookahead_respects_colored_and_gray_costs() {
        use crate::{engine::apply_action_eval, linear_agent::{score_with, tactical_score, WEIGHTS}};
        for (card, unlocks) in [("Greedy Goblin", true), ("Beta Defender", false)] {
            let mut gs = dummy();
            gs.players[0].color = Faction::Arcadia;
            gs.players[0].sources_total = 1;
            let farmer = place(&mut gs, 0, "Farmer of the Prairie", 2, 1, 0, true);
            give(&mut gs, 0, card);
            let tap = Action::ActivateAbility { patron_uid: farmer };
            let mut after = gs.clone();
            apply_action_eval(&mut after, 0, tap);
            let bare = score_with(&WEIGHTS, &after, 0);
            assert_eq!(tactical_score(&WEIGHTS, &gs, 0, tap, &mut after) > bare, unlocks, "{card}");
            assert_eq!(after.players[0].floating_neutral, 1);
        }
    }

    #[test]
    fn fastflatmc_respects_pass_baseline_and_ends_turn_in_pass_rollout() {
        use crate::fastflatmc_agent::FastFlatMcPolicy;
        let mut gs = dummy();
        gs.players[0].color = Faction::Arcadia;
        gs.players[0].sources_total = 3;
        gs.players[0].sources_tapped = 0;
        gs.players[1].sources_total = 4;
        place(&mut gs, 1, "Greedy Goblin", 2, 2, 0, false);
        place(&mut gs, 1, "Crimson Cavalier", 3, 2, 0, false);
        give(&mut gs, 0, "Beta Defender");
        give(&mut gs, 0, "Mind Scramble");
        let actions = legal_actions(&gs, 0);
        // Heuristic wants to Pass here; FastFlatMcPolicy should also Pass rather than forcing a negative-score play.
        let ff = FastFlatMcPolicy { rollouts: 6, ..Default::default() };
        assert_eq!(actions[ff.choose_action(&gs, 0, &actions)], Action::Pass);
    }

    #[test]
    fn chained_dragon_mirror_enrage_does_not_recurse_on_dead_dragon() {
        use crate::agents::HeuristicPolicy;
        let mut gs = dummy();
        place(&mut gs, 0, "Chained Dragon", 5, 2, 0, false);
        place(&mut gs, 1, "Chained Dragon", 5, 2, 0, false);
        let h = HeuristicPolicy;
        gs.apply_patron_damage_with(0, 0, 2, false, &h, &h);
        assert!(gs.players[0].board.is_empty());
        assert!(gs.players[1].board.is_empty());
    }

    #[test]
    fn junk_golem_cast_from_graveyard_exiles_on_death() {
        let mut gs = dummy();
        let uid = gs.new_uid();
        gs.players[0].graveyard.push(CardInst { uid, id: id("Junk Golem"), owner: 0, wither_penalty: 0 });
        place(&mut gs, 0, "Greedy Goblin", 2, 2, 0, false);
        apply_action(&mut gs, 0, Action::PlayGraveyard { gy_idx: 0 }, &NoResp, &NoResp);
        assert_eq!(gs.players[0].board.len(), 2);
        assert!(gs.players[0].board[1].exile_on_destroy);
        gs.destroy_patron(0, 1);
        assert!(gs.players[0].graveyard.is_empty());
        assert_eq!(gs.players[0].exile.len(), 1);
        assert_eq!(gs.players[0].exile[0].name(), "Junk Golem");
    }

    #[test]
    fn feeble_blocker_is_forced_onto_profitable_attacker() {
        let mut gs = dummy();
        // Attacker has a 4/3 patron; defender has Embalmed Corpse (1/4 Feeble) and NoResp (won't voluntarily block).
        place(&mut gs, 0, "Timeline Remnant", 4, 3, 0, false);
        place(&mut gs, 1, "Embalmed Corpse", 1, 4, 0, false);
        let p1_vit_before = gs.players[1].vitality;
        attack(&mut gs, &NoResp, &NoResp);
        // Embalmed Corpse was forced to block, died, dealt 1 back, and shielded defender hero from 4 damage.
        assert!(gs.players[1].board.is_empty());
        assert_eq!(gs.players[0].board[0].vitality, 2);
        assert_eq!(gs.players[1].vitality, p1_vit_before);
    }

    #[test]
    fn fossilize_destroys_slumbered_spellguard_patron_and_heals_only_at_fast_speed() {
        let mut gs = dummy();
        gs.players[0].vitality = 20;
        // Awake Timeless Champion cannot be targeted by Fossilize; sleeping one can (Slumber suppresses Spellguard).
        let uid1 = place(&mut gs, 1, "Timeless Champion", 6, 6, 0, false);
        give(&mut gs, 0, "Fossilize");
        let f1_idx = gs.players[0].hand.len() - 1;
        let acts_awake = legal_actions(&gs, 0);
        assert!(!acts_awake.iter().any(|a| matches!(a, Action::PlayCard { hand_idx, .. } if *hand_idx == f1_idx)));

        gs.grant_slumber(1, uid1, 2);
        let cast1 = legal_actions(&gs, 0)
            .into_iter()
            .find(|a| matches!(a, Action::PlayCard { hand_idx, target_uid, .. } if *hand_idx == f1_idx && *target_uid == uid1))
            .expect("Fossilize should target sleeping Timeless Champion");
        apply_action(&mut gs, 0, cast1, &NoResp, &NoResp);
        assert!(gs.players[1].board.is_empty());
        assert_eq!(gs.players[0].vitality, 20); // Slow speed -> no +5 heal

        // With Shifting Entropy active for P0, Fossilize casts at Fast speed (1) -> restores 5 vitality.
        give(&mut gs, 0, "Shifting Entropy");
        let se_idx = gs.players[0].hand.len() - 1;
        let cast_se = legal_actions(&gs, 0)
            .into_iter()
            .find(|a| matches!(a, Action::PlayCard { hand_idx, .. } if *hand_idx == se_idx))
            .unwrap();
        apply_action(&mut gs, 0, cast_se, &NoResp, &NoResp);

        let uid2 = place(&mut gs, 1, "Timeless Champion", 6, 6, 2, false);
        give(&mut gs, 0, "Fossilize");
        let f2_idx = gs.players[0].hand.len() - 1;
        let cast2 = legal_actions(&gs, 0)
            .into_iter()
            .find(|a| matches!(a, Action::PlayCard { hand_idx, target_uid, .. } if *hand_idx == f2_idx && *target_uid == uid2))
            .expect("Fast Fossilize should target sleeping Timeless Champion");
        apply_action(&mut gs, 0, cast2, &NoResp, &NoResp);
        assert!(gs.players[1].board.is_empty());
        assert_eq!(gs.players[0].vitality, 25);
    }
}
