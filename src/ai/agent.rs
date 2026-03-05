//! DQN Agent with configurable Dueling, PER, and Noisy Networks

use crate::ai::{
    model::{create_optimizer, SnakeDQN},
    observation::food_distance,
    replay_buffer::{PrioritizedReplayBuffer, ReplayBuffer},
    types::*,
};
use crate::{Game, GameState};
use log::{debug, warn};
use rand::Rng;
use tch::{nn, Device, Kind, Tensor};

/// Private enum to unify uniform and prioritized replay.
enum ReplayVariant {
    Uniform(ReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

/// DQN Agent with concrete SnakeDQN networks
pub struct DQNAgent {
    policy_net: SnakeDQN,
    target_net: SnakeDQN,
    optimizer: nn::Optimizer,
    replay_buffer: ReplayVariant,
    config: TrainingConfig,
    device: Device,
    training_steps: usize,
    last_q_values: [f32; 3],
    last_action: i64,
}

impl DQNAgent {
    /// Create a new agent from config.
    pub fn new(config: TrainingConfig) -> Self {
        let device = Device::cuda_if_available();
        debug!("Using device: {:?}", device);

        let policy_net = SnakeDQN::new(
            device, config.hidden_size_1, config.hidden_size_2,
            config.dueling, config.noisy_nets, config.noisy_sigma_init,
            config.use_cnn,
        );
        let optimizer = create_optimizer(policy_net.var_store(), config.learning_rate);

        let mut target_net = SnakeDQN::new(
            device, config.hidden_size_1, config.hidden_size_2,
            config.dueling, config.noisy_nets, config.noisy_sigma_init,
            config.use_cnn,
        );
        tch::no_grad(|| {
            target_net.var_store_mut().copy(policy_net.var_store()).unwrap();
        });

        let replay_buffer = if config.prioritized_replay {
            ReplayVariant::Prioritized(PrioritizedReplayBuffer::new(
                config.buffer_capacity,
                config.per_alpha,
                config.per_beta_start,
                config.per_beta_frames,
            ))
        } else {
            ReplayVariant::Uniform(ReplayBuffer::new(config.buffer_capacity))
        };

        Self {
            policy_net,
            target_net,
            optimizer,
            replay_buffer,
            config,
            device,
            training_steps: 0,
            last_q_values: [0.0; 3],
            last_action: 0,
        }
    }

    /// Compute reward for a state transition.
    pub fn compute_reward(
        prev_game: &Game,
        new_game: &Game,
        snake_length: usize,
        steps_without_food: usize,
    ) -> f32 {
        if new_game.state() == GameState::GameOver {
            return -50.0;
        }

        if new_game.score() > prev_game.score() {
            return 10.0;
        }

        let prev_dist = food_distance(prev_game);
        let new_dist = food_distance(new_game);
        let length_scale = (1.0 / (snake_length as f32).sqrt()).max(0.3);

        let mut reward = if new_dist < prev_dist {
            length_scale
        } else {
            -length_scale
        };

        let idle_threshold = snake_length * 3 + 30;
        if steps_without_food > idle_threshold {
            reward -= 1.0;
        }

        reward
    }

    /// Select action using epsilon-greedy (or noisy-greedy) policy.
    pub fn select_action(&mut self, state: &Tensor, epsilon: f64) -> (i64, [f32; 3]) {
        let mut rng = rand::thread_rng();

        // With noisy nets, resample noise before forward and skip epsilon
        if self.config.noisy_nets {
            self.policy_net.reset_noise();
        }

        let effective_epsilon = if self.config.noisy_nets { 0.0 } else { epsilon };

        let action = if rng.gen::<f64>() < effective_epsilon {
            self.last_q_values = [0.0; 3];
            rng.gen_range(0..Action::COUNT)
        } else {
            tch::no_grad(|| {
                let q = self.policy_net.forward(state);

                if bool::try_from(q.isnan().any()).unwrap_or(false) {
                    warn!("NaN Q-values - falling back to random action");
                    self.last_q_values = [0.0; 3];
                    return rng.gen_range(0..Action::COUNT);
                }

                let q_flat = q.flatten(0, -1);
                self.last_q_values = [
                    f64::try_from(q_flat.get(0)).unwrap_or(0.0) as f32,
                    f64::try_from(q_flat.get(1)).unwrap_or(0.0) as f32,
                    f64::try_from(q_flat.get(2)).unwrap_or(0.0) as f32,
                ];

                i64::try_from(q.argmax(-1, false)).unwrap()
            })
        };

        self.last_action = action;
        (action, self.last_q_values)
    }

    /// Add an experience to the replay buffer.
    pub fn store_experience(&mut self, experience: Experience) {
        match &mut self.replay_buffer {
            ReplayVariant::Uniform(buf) => buf.push(experience),
            ReplayVariant::Prioritized(buf) => buf.push(experience),
        }
    }

    /// Perform one DQN training step (Double DQN).
    pub fn train_step(&mut self) -> Option<f32> {
        let is_ready = match &self.replay_buffer {
            ReplayVariant::Uniform(buf) => buf.is_ready(self.config.min_replay_size),
            ReplayVariant::Prioritized(buf) => buf.is_ready(self.config.min_replay_size),
        };
        if !is_ready {
            return None;
        }

        // Reset noise for both nets during training
        if self.config.noisy_nets {
            self.policy_net.reset_noise();
            self.target_net.reset_noise();
        }

        // Sample batch — extract experiences and optional PER info
        let (batch, per_info) = match &mut self.replay_buffer {
            ReplayVariant::Uniform(buf) => {
                let b = buf.sample(self.config.batch_size);
                if b.is_empty() {
                    return None;
                }
                (b, None)
            }
            ReplayVariant::Prioritized(buf) => {
                let pb = buf.sample(self.config.batch_size, self.device);
                let indices = pb.indices;
                let is_weights = pb.is_weights;
                (pb.experiences, Some((indices, is_weights)))
            }
        };

        // Build batch tensors
        let states = Tensor::cat(
            &batch.iter().map(|e| e.state.shallow_clone()).collect::<Vec<_>>(), 0,
        );
        let actions = Tensor::from_slice(
            &batch.iter().map(|e| e.action).collect::<Vec<i64>>(),
        ).to_device(self.device);
        let rewards = Tensor::from_slice(
            &batch.iter().map(|e| e.reward).collect::<Vec<f32>>(),
        ).to_device(self.device);
        let next_states = Tensor::cat(
            &batch.iter().map(|e| e.next_state.shallow_clone()).collect::<Vec<_>>(), 0,
        );
        let dones = Tensor::from_slice(
            &batch.iter().map(|e| if e.done { 1.0f32 } else { 0.0f32 }).collect::<Vec<f32>>(),
        ).to_device(self.device);

        // Q(s, a) from policy network
        let q_all = self.policy_net.forward(&states);
        let q_pred = q_all.gather(1, &actions.unsqueeze(1), false).squeeze_dim(1);

        // Double DQN: policy selects, target evaluates
        let next_q_target = tch::no_grad(|| {
            let next_q_policy = self.policy_net.forward(&next_states);
            let best_actions = next_q_policy.argmax(-1, false).unsqueeze(1);
            let next_q_target_all = self.target_net.forward(&next_states);
            next_q_target_all.gather(1, &best_actions, false).squeeze_dim(1)
        });

        let not_done = 1.0 - &dones;
        let q_target = &rewards + not_done * self.config.gamma * next_q_target;

        // TD errors for PER priority update
        let td_errors = tch::no_grad(|| (&q_pred - &q_target).abs());

        // Loss — weighted by IS weights when PER enabled
        let loss = if let Some((_, ref is_weights)) = per_info {
            let element_loss = q_pred.smooth_l1_loss(&q_target, tch::Reduction::None, 1.0);
            (&element_loss * is_weights).mean(Kind::Float)
        } else {
            q_pred.smooth_l1_loss(&q_target, tch::Reduction::Mean, 1.0)
        };

        let loss_val = f32::try_from(&loss).unwrap_or(f32::NAN);

        if loss_val.is_nan() {
            warn!("NaN loss - skipping optimizer step");
            return None;
        }

        // Backprop with gradient clipping
        self.optimizer.zero_grad();
        loss.backward();

        let max_norm = 10.0f64;
        tch::no_grad(|| {
            let mut total_norm_sq = 0.0f64;
            for (_, var) in self.policy_net.var_store().variables() {
                let grad = var.grad();
                if grad.defined() {
                    let norm = f64::try_from(grad.norm()).unwrap_or(0.0);
                    total_norm_sq += norm * norm;
                }
            }
            let global_norm = total_norm_sq.sqrt();
            if global_norm > max_norm {
                let scale = max_norm / global_norm;
                for (_, var) in self.policy_net.var_store().variables() {
                    let mut grad = var.grad();
                    if grad.defined() {
                        let _ = grad.g_mul_scalar_(scale);
                    }
                }
            }
        });

        self.optimizer.step();
        self.training_steps += 1;

        // Update PER priorities after backprop
        if let Some((indices, _)) = per_info {
            let td_flat = td_errors.view([-1]);
            let n = td_flat.size()[0] as usize;
            let mut td_vec = Vec::with_capacity(n);
            for i in 0..n {
                td_vec.push(f64::try_from(td_flat.get(i as i64)).unwrap_or(0.0) as f32);
            }
            if let ReplayVariant::Prioritized(buf) = &mut self.replay_buffer {
                buf.update_priorities(&indices, &td_vec);
            }
        }

        // Periodic target network update
        if self.training_steps % self.config.target_update_freq == 0 {
            self.update_target();
            debug!("Target network updated at step {}", self.training_steps);
        }

        Some(loss_val)
    }

    /// Copy policy network weights to the target network.
    pub fn update_target(&mut self) {
        tch::no_grad(|| {
            self.target_net.var_store_mut().copy(self.policy_net.var_store()).unwrap();
        });
    }

    /// Save agent to a directory.
    pub fn save(&self, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        std::fs::create_dir_all(path)?;
        self.policy_net.save_weights(&path.join("policy_net.safetensors"))?;
        self.target_net.save_weights(&path.join("target_net.safetensors"))?;
        let cfg = serde_json::to_string_pretty(&self.config)?;
        std::fs::write(path.join("config.json"), cfg)?;
        Ok(())
    }

    /// Load agent from a checkpoint directory.
    pub fn load(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let cfg_json = std::fs::read_to_string(path.join("config.json"))?;
        let config: TrainingConfig = serde_json::from_str(&cfg_json)?;
        let mut agent = Self::new(config);

        let policy_path = path.join("policy_net.safetensors");
        let target_path = path.join("target_net.safetensors");

        if policy_path.exists() {
            agent.policy_net.load_weights(&policy_path)?;
        }
        if target_path.exists() {
            agent.target_net.load_weights(&target_path)?;
        }

        Ok(agent)
    }

    // Accessors
    pub fn config(&self) -> &TrainingConfig { &self.config }
    pub fn device(&self) -> Device { self.device }
    pub fn training_steps(&self) -> usize { self.training_steps }
    pub fn last_q_values(&self) -> &[f32; 3] { &self.last_q_values }
    pub fn last_action(&self) -> i64 { self.last_action }
    pub fn buffer_len(&self) -> usize {
        match &self.replay_buffer {
            ReplayVariant::Uniform(buf) => buf.len(),
            ReplayVariant::Prioritized(buf) => buf.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Kind;

    #[test]
    fn test_agent_creation() {
        let agent = DQNAgent::new(TrainingConfig::default());
        assert_eq!(agent.training_steps(), 0);
        assert_eq!(agent.buffer_len(), 0);
    }

    #[test]
    fn test_select_action_random() {
        let mut agent = DQNAgent::new(TrainingConfig::default());
        let state = Tensor::zeros([1, STATE_SIZE], (Kind::Float, agent.device()));
        let (action, q) = agent.select_action(&state, 1.0);
        assert!((0..Action::COUNT).contains(&action));
        assert_eq!(q.len(), 3);
    }

    #[test]
    fn test_select_action_greedy() {
        let mut agent = DQNAgent::new(TrainingConfig::default());
        let state = Tensor::zeros([1, STATE_SIZE], (Kind::Float, agent.device()));
        let (action, _) = agent.select_action(&state, 0.0);
        assert!((0..Action::COUNT).contains(&action));
    }

    #[test]
    fn test_reward_death() {
        let prev = Game::new_with_seed(42);
        let mut dead = Game::new_with_seed(42);
        for _ in 0..20 {
            if !dead.tick() { break; }
        }
        if dead.state() == GameState::GameOver {
            let reward = DQNAgent::compute_reward(&prev, &dead, 1, 0);
            assert_eq!(reward, -50.0);
        }
    }

    #[test]
    fn test_reward_food() {
        let prev = Game::new_with_seed(42);
        let next = prev.clone();
        if next.score() > prev.score() {
            let reward = DQNAgent::compute_reward(&prev, &next, 1, 0);
            assert_eq!(reward, 10.0);
        }
    }

    #[test]
    fn test_train_step_no_data() {
        let mut agent = DQNAgent::new(TrainingConfig::default());
        assert!(agent.train_step().is_none());
    }
}
