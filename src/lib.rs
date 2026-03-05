//! Snake Game Engine
//!
//! A deterministic, testable Snake game implementation on a 10x10 grid.
//! The engine is a pure state machine with no external dependencies beyond std and fastrand.

pub mod engine;

#[cfg(feature = "ai")]
pub mod ai;

// Re-export core types for convenience
pub use engine::{
    board::{Board, BOARD_SIZE},
    game::Game,
    snake::Snake,
    types::{CellState, Direction, GameState, Position},
};
