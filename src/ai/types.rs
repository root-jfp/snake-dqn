//! Core types for AI agent module

use crate::Direction;
use serde::{Deserialize, Serialize};
use std::time::SystemTime;
use tch::Tensor;

/// Relative action space (3 actions instead of 4 absolute directions)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Straight = 0,
    TurnLeft = 1,
    TurnRight = 2,
}

impl Action {
    /// Create action from index
    pub fn from_index(idx: i64) -> Self {
        match idx {
            0 => Action::Straight,
            1 => Action::TurnLeft,
            2 => Action::TurnRight,
            _ => panic!("Invalid action index: {}", idx),
        }
    }

    /// Convert relative action to absolute direction given current heading
    pub fn to_direction(self, current: Direction) -> Direction {
        match self {
            Action::Straight => current,
            Action::TurnLeft => match current {
                Direction::Up => Direction::Left,
                Direction::Down => Direction::Right,
                Direction::Left => Direction::Down,
                Direction::Right => Direction::Up,
            },
            Action::TurnRight => match current {
                Direction::Up => Direction::Right,
                Direction::Down => Direction::Left,
                Direction::Left => Direction::Up,
                Direction::Right => Direction::Down,
            },
        }
    }

    /// Number of possible actions
    pub const COUNT: i64 = 3;
}

/// Experience tuple for replay buffer
pub struct Experience {
    pub state: Tensor,
    pub action: i64,
    pub reward: f32,
    pub next_state: Tensor,
    pub done: bool,
}

/// Training episode result
#[derive(Debug, Clone)]
pub struct EpisodeResult {
    pub steps: usize,
    pub total_reward: f32,
    pub score: u32,
    pub reason: EndReason,
}

/// Reason for episode ending
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Death,
    MaxSteps,
    Loop,
}

/// Training configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub hidden_size_1: i64,
    pub hidden_size_2: i64,
    pub learning_rate: f64,
    pub gamma: f64,
    pub epsilon_start: f64,
    pub epsilon_end: f64,
    pub epsilon_decay: f64,
    pub buffer_capacity: usize,
    pub batch_size: usize,
    pub min_replay_size: usize,
    pub target_update_freq: usize,
    /// Enable Dueling DQN architecture (V + A streams)
    #[serde(default)]
    pub dueling: bool,
    /// Enable Noisy Networks (replaces epsilon-greedy)
    #[serde(default)]
    pub noisy_nets: bool,
    /// Enable Prioritized Experience Replay
    #[serde(default)]
    pub prioritized_replay: bool,
    /// PER priority exponent
    #[serde(default = "default_per_alpha")]
    pub per_alpha: f64,
    /// PER initial IS weight exponent
    #[serde(default = "default_per_beta_start")]
    pub per_beta_start: f64,
    /// PER frames over which beta anneals to 1.0
    #[serde(default = "default_per_beta_frames")]
    pub per_beta_frames: usize,
    /// Initial sigma for NoisyLinear layers
    #[serde(default = "default_noisy_sigma")]
    pub noisy_sigma_init: f64,
    /// Enable CNN spatial grid observation (replaces ray-cast features)
    #[serde(default)]
    pub use_cnn: bool,
}

fn default_per_alpha() -> f64 { 0.6 }
fn default_per_beta_start() -> f64 { 0.4 }
fn default_per_beta_frames() -> usize { 100_000 }
fn default_noisy_sigma() -> f64 { 0.5 }

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            hidden_size_1: 256,
            hidden_size_2: 256,
            learning_rate: 0.0003,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_end: 0.02,
            epsilon_decay: 0.9995,
            buffer_capacity: 100_000,
            batch_size: 64,
            min_replay_size: 1_000,
            target_update_freq: 500,
            dueling: true,
            noisy_nets: false,
            prioritized_replay: false,
            per_alpha: default_per_alpha(),
            per_beta_start: default_per_beta_start(),
            per_beta_frames: default_per_beta_frames(),
            noisy_sigma_init: default_noisy_sigma(),
            use_cnn: false,
        }
    }
}

/// Training metrics for one episode
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingMetrics {
    pub episode: usize,
    pub total_reward: f32,
    pub steps: usize,
    pub score: u32,
    pub epsilon: f64,
    pub loss: Option<f32>,
    pub avg_score_100: f32,
    #[serde(with = "system_time_serde")]
    pub timestamp: SystemTime,
}

// Custom serde for SystemTime
mod system_time_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    pub fn serialize<S>(time: &SystemTime, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let duration = time.duration_since(UNIX_EPOCH).unwrap();
        duration.as_secs().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<SystemTime, D::Error>
    where
        D: Deserializer<'de>,
    {
        let secs = u64::deserialize(deserializer)?;
        Ok(UNIX_EPOCH + Duration::from_secs(secs))
    }
}

/// Number of input features for the neural network
/// 8 directions × 3 features (wall/food/body distance) + 4 direction one-hot = 28
pub const STATE_SIZE: i64 = 28;

/// Number of channels in the CNN spatial grid observation
pub const CNN_CHANNELS: i64 = 3;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_action_from_index() {
        assert_eq!(Action::from_index(0), Action::Straight);
        assert_eq!(Action::from_index(1), Action::TurnLeft);
        assert_eq!(Action::from_index(2), Action::TurnRight);
    }

    #[test]
    #[should_panic(expected = "Invalid action index")]
    fn test_action_from_index_invalid() {
        Action::from_index(3);
    }

    #[test]
    fn test_action_to_direction_straight() {
        assert_eq!(Action::Straight.to_direction(Direction::Up), Direction::Up);
        assert_eq!(Action::Straight.to_direction(Direction::Down), Direction::Down);
        assert_eq!(Action::Straight.to_direction(Direction::Left), Direction::Left);
        assert_eq!(Action::Straight.to_direction(Direction::Right), Direction::Right);
    }

    #[test]
    fn test_action_to_direction_turn_left() {
        assert_eq!(Action::TurnLeft.to_direction(Direction::Up), Direction::Left);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Right), Direction::Up);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Down), Direction::Right);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Left), Direction::Down);
    }

    #[test]
    fn test_action_to_direction_turn_right() {
        assert_eq!(Action::TurnRight.to_direction(Direction::Up), Direction::Right);
        assert_eq!(Action::TurnRight.to_direction(Direction::Right), Direction::Down);
        assert_eq!(Action::TurnRight.to_direction(Direction::Down), Direction::Left);
        assert_eq!(Action::TurnRight.to_direction(Direction::Left), Direction::Up);
    }
}
