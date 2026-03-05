//! Training loop and episode management

use crate::ai::{agent::DQNAgent, observation::encode_game_state, types::*};
use crate::Game;
use log::{debug, info};
use std::collections::VecDeque;
use std::path::Path;
use std::time::SystemTime;

/// Trainer for DQN agent
pub struct Trainer {
    agent: DQNAgent,
    metrics_history: Vec<TrainingMetrics>,
    epsilon: f64,
    best_avg_score: f32,
}

impl Trainer {
    /// Create new trainer with agent
    pub fn new(agent: DQNAgent) -> Self {
        let epsilon = agent.config().epsilon_start;
        Self {
            agent,
            metrics_history: Vec::new(),
            epsilon,
            best_avg_score: 0.0,
        }
    }

    /// Run single training episode
    pub fn run_episode(&mut self, game: &mut Game, max_steps: usize) -> EpisodeResult {
        let mut steps = 0;
        let mut total_reward = 0.0;
        let mut steps_without_food: usize = 0;
        let device = self.agent.device();
        let use_cnn = self.agent.config().use_cnn;

        // Loop detection: track recent head positions
        let mut recent_positions: VecDeque<(u8, u8)> = VecDeque::new();
        let loop_window = 12;

        while steps < max_steps {
            // Encode state as tensor (CNN grid or FC ray-cast)
            let state = encode_game_state(game, use_cnn, device);

            // Select relative action
            let (action_idx, _q_values) = self.agent.select_action(&state, self.epsilon);
            let action = Action::from_index(action_idx);

            // Convert relative action to absolute direction
            let current_dir = game.snake_direction();
            let new_dir = action.to_direction(current_dir);

            // Take action
            let prev_game = game.clone();
            let prev_score = game.score();
            game.set_direction(new_dir);
            let alive = game.tick();

            // Track steps without food
            if game.score() > prev_score {
                steps_without_food = 0;
            } else {
                steps_without_food += 1;
            }

            // Encode next state
            let next_state = encode_game_state(game, use_cnn, device);

            // Compute reward
            let snake_length = game.snake_length();
            let reward = DQNAgent::compute_reward(&prev_game, game, snake_length, steps_without_food);
            total_reward += reward;

            // Store experience
            self.agent.store_experience(Experience {
                state,
                action: action_idx,
                reward,
                next_state,
                done: !alive,
            });

            // Train every step
            if let Some(loss) = self.agent.train_step() {
                if steps % 200 == 0 {
                    debug!("Step {}, Loss: {:.6}", steps, loss);
                }
            }

            steps += 1;

            if !alive {
                return EpisodeResult {
                    steps,
                    total_reward,
                    score: game.score(),
                    reason: EndReason::Death,
                };
            }

            // Loop detection
            let head = game.snake_head();
            recent_positions.push_back((head.x, head.y));
            if recent_positions.len() > loop_window {
                recent_positions.pop_front();
            }

            if recent_positions.len() == loop_window {
                // Count how many times the current position appears
                let current = (head.x, head.y);
                let repeats = recent_positions.iter().filter(|&&p| p == current).count();
                if repeats >= 4 {
                    return EpisodeResult {
                        steps,
                        total_reward,
                        score: game.score(),
                        reason: EndReason::Loop,
                    };
                }
            }
        }

        EpisodeResult {
            steps,
            total_reward,
            score: game.score(),
            reason: EndReason::MaxSteps,
        }
    }

    /// Train for multiple episodes
    pub fn train(
        &mut self,
        num_episodes: usize,
        checkpoint_freq: usize,
        checkpoint_dir: &Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        info!("Starting training for {} episodes", num_episodes);
        info!("Config: {:?}", self.agent.config());
        info!("Initial epsilon: {:.3}", self.epsilon);

        for episode in 1..=num_episodes {
            let mut game = Game::new();

            let max_steps = 2000;
            let result = self.run_episode(&mut game, max_steps);

            // Calculate rolling average score
            let recent_scores: Vec<u32> = self
                .metrics_history
                .iter()
                .rev()
                .take(99)
                .map(|m| m.score)
                .collect();
            let avg_score_100 = if recent_scores.is_empty() {
                result.score as f32
            } else {
                (recent_scores.iter().sum::<u32>() + result.score) as f32
                    / (recent_scores.len() + 1) as f32
            };

            // Record metrics
            let metrics = TrainingMetrics {
                episode,
                total_reward: result.total_reward,
                steps: result.steps,
                score: result.score,
                epsilon: self.epsilon,
                loss: None,
                avg_score_100,
                timestamp: SystemTime::now(),
            };
            self.metrics_history.push(metrics);

            // Decay epsilon per episode (skip when using noisy nets)
            if !self.agent.config().noisy_nets {
                self.epsilon = (self.epsilon * self.agent.config().epsilon_decay)
                    .max(self.agent.config().epsilon_end);
            }

            // Log every 10 episodes
            if episode % 10 == 0 {
                info!(
                    "Ep {}/{}: Score={}, Avg100={:.1}, Steps={}, Reward={:.1}, Eps={:.3}, Buf={}, Reason={:?}",
                    episode, num_episodes, result.score, avg_score_100,
                    result.steps, result.total_reward, self.epsilon,
                    self.agent.buffer_len(), result.reason
                );
            }

            // Save best model
            if avg_score_100 > self.best_avg_score && episode >= 100 {
                self.best_avg_score = avg_score_100;
                let best_path = checkpoint_dir.join("best");
                std::fs::create_dir_all(&best_path)?;
                self.agent.save(&best_path)?;
                info!("New best avg score: {:.1} - saved to {:?}", avg_score_100, best_path);
            }

            // Save periodic checkpoint
            if episode % checkpoint_freq == 0 {
                self.save_checkpoint(checkpoint_dir, episode)?;
                info!("Checkpoint saved at episode {}", episode);
            }
        }

        // Final checkpoint
        self.save_checkpoint(checkpoint_dir, num_episodes)?;
        info!("Training complete. Final checkpoint saved.");

        Ok(())
    }

    /// Evaluate agent with greedy policy
    pub fn evaluate(&mut self, num_episodes: usize) -> f32 {
        let mut total_score = 0;
        let prev_epsilon = self.epsilon;
        self.epsilon = 0.0;

        for _ in 0..num_episodes {
            let mut game = Game::new();
            let result = self.run_episode(&mut game, 2000);
            total_score += result.score;
        }

        self.epsilon = prev_epsilon;
        total_score as f32 / num_episodes as f32
    }

    /// Save checkpoint with rotating history (keep last 5)
    fn save_checkpoint(
        &self,
        checkpoint_dir: &Path,
        episode: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut checkpoints: Vec<usize> = Vec::new();
        if checkpoint_dir.exists() {
            for entry in std::fs::read_dir(checkpoint_dir)? {
                let entry = entry?;
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if let Some(num_str) = name_str.strip_prefix("checkpoint_") {
                    if let Ok(num) = num_str.parse::<usize>() {
                        checkpoints.push(num);
                    }
                }
            }
        }

        // Keep only last 4 checkpoints (will add 5th)
        checkpoints.sort();
        while checkpoints.len() >= 5 {
            let oldest = checkpoints.remove(0);
            let oldest_path = checkpoint_dir.join(format!("checkpoint_{:03}", oldest));
            if oldest_path.exists() {
                std::fs::remove_dir_all(&oldest_path)?;
                debug!("Removed old checkpoint: checkpoint_{:03}", oldest);
            }
        }

        let checkpoint_path = checkpoint_dir.join(format!("checkpoint_{:03}", episode));
        std::fs::create_dir_all(&checkpoint_path)?;
        self.agent.save(&checkpoint_path)?;

        if let Some(metrics) = self.metrics_history.last() {
            let metrics_json = serde_json::to_string_pretty(metrics)?;
            std::fs::write(checkpoint_path.join("metrics.json"), metrics_json)?;
        }

        Ok(())
    }

    /// Load checkpoint
    pub fn load_checkpoint(checkpoint_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let agent = DQNAgent::load(checkpoint_dir)?;

        let metrics_path = checkpoint_dir.join("metrics.json");
        let metrics_history = if metrics_path.exists() {
            let metrics_json = std::fs::read_to_string(metrics_path)?;
            let metrics: TrainingMetrics = serde_json::from_str(&metrics_json)?;
            vec![metrics]
        } else {
            Vec::new()
        };

        let epsilon = agent.config().epsilon_end;

        Ok(Self {
            agent,
            metrics_history,
            epsilon,
            best_avg_score: 0.0,
        })
    }

    pub fn agent(&self) -> &DQNAgent { &self.agent }
    pub fn agent_mut(&mut self) -> &mut DQNAgent { &mut self.agent }
    pub fn epsilon(&self) -> f64 { self.epsilon }
    pub fn metrics_history(&self) -> &[TrainingMetrics] { &self.metrics_history }
}
