//! Core types: keyword bitflags, card identifiers, and static card data.
//!
//! The trait-based card architecture lives in `card.rs`; this module holds the
//! plain data those traits operate over.

/// Keywords as a bitflag set (u16). Cheap to copy and test, no string hashing.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Keywords(pub u16);

impl Keywords {
    pub const HASTE: u16 = 1 << 0;
    pub const FIRST_STRIKE: u16 = 1 << 1;
    pub const CLEAVING: u16 = 1 << 2;
    pub const MENACING: u16 = 1 << 3;
    pub const VINDICATOR: u16 = 1 << 4;
    pub const CANT_BLOCK: u16 = 1 << 5;
    pub const FEEBLE: u16 = 1 << 6;
    pub const SPELLGUARD: u16 = 1 << 7;
    pub const EVANESCENT: u16 = 1 << 8;
    pub const ENRAGE: u16 = 1 << 9;
    pub const WITHER: u16 = 1 << 10;

    pub fn has(self, flag: u16) -> bool {
        self.0 & flag != 0
    }
    pub fn with(self, flag: u16) -> Keywords {
        Keywords(self.0 | flag)
    }
}

/// Faction / color.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Faction {
    Neutral,
    Legion,
    Ankhena,
    Arcadia,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Patron,
    Spell,
    Weapon,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Speed {
    Slow,
    Fast,
    Instant,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpellSubtype {
    None,
    Node,
    Rune,
    Arena,
}

/// Dense card identifier. Index into the static card registry.
pub type CardId = u16;

/// Static, immutable card data. Mirrors the Python CardDef fields.
#[derive(Clone, Copy)]
pub struct CardDef {
    pub id: CardId,
    pub name: &'static str,
    pub faction: Faction,
    pub kind: Kind,
    pub colored_cost: i32,
    pub gray_cost: i32,
    pub speed: Speed,
    pub attack: i32,
    pub vitality: i32,
    pub durability: i32,
    pub keywords: Keywords,
    pub spell_subtype: SpellSubtype,
    pub node_duration: i32,
    pub slumber_on_bloom: i32,
    pub is_slumber_card: bool,
    pub immune_exile_obliterate: bool,
    pub is_token: bool,
    pub is_dragon: bool,
    pub card_type: &'static str,
}

impl CardDef {
    pub const fn total_cost(&self) -> i32 {
        self.colored_cost + self.gray_cost
    }
}
