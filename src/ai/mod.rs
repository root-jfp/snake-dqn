//! AI agent module for Snake game
//!
//! Deep Q-Network (DQN) agent that learns to play Snake
//! using a 28-value ray-cast feature vector and 3 relative actions.
//!
//! # Feature Flag
//!
//! This module is only available when the `ai` feature is enabled:
//! ```bash
//! cargo build --features ai
//! ```

pub mod types;
pub mod observation;
pub mod sum_tree;
pub mod noisy_linear;
pub mod model;
pub mod replay_buffer;
pub mod agent;
pub mod trainer;

pub use agent::DQNAgent;
pub use observation::encode_game_state;
pub use trainer::Trainer;
pub use types::{Action, Experience, TrainingConfig, TrainingMetrics, EpisodeResult, EndReason};
