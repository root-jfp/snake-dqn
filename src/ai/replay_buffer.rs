//! Experience replay buffer for stable DQN training
//!
//! Contains both uniform and prioritized replay buffers.

use crate::ai::sum_tree::SumTree;
use crate::ai::types::Experience;
use rand::seq::SliceRandom;
use rand::Rng;
use std::collections::VecDeque;
use tch::{Device, Tensor};

/// Replay buffer with fixed capacity
pub struct ReplayBuffer {
    buffer: VecDeque<Experience>,
    capacity: usize,
}

impl ReplayBuffer {
    /// Create new replay buffer with given capacity
    pub fn new(capacity: usize) -> Self {
        Self {
            buffer: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Add experience to buffer
    ///
    /// If buffer is at capacity, oldest experience is evicted
    pub fn push(&mut self, experience: Experience) {
        if self.buffer.len() >= self.capacity {
            self.buffer.pop_front();
        }
        self.buffer.push_back(experience);
    }

    /// Sample random batch of experiences (without replacement)
    ///
    /// Randomly selects `batch_size` unique experiences from the buffer.
    /// Each experience is selected at most once per batch (sampling without replacement).
    ///
    /// Returns empty vec if buffer has fewer than batch_size experiences.
    ///
    /// # Arguments
    ///
    /// * `batch_size` - Number of unique experiences to sample
    ///
    /// # Returns
    ///
    /// Vector of `batch_size` randomly sampled experiences, or empty vec if insufficient experiences.
    pub fn sample(&self, batch_size: usize) -> Vec<Experience> {
        if self.buffer.len() < batch_size {
            return Vec::new();
        }

        let mut rng = rand::thread_rng();
        let indices: Vec<usize> = (0..self.buffer.len()).collect();
        let sampled_indices: Vec<&usize> = indices
            .choose_multiple(&mut rng, batch_size)
            .collect();

        sampled_indices
            .iter()
            .map(|&&i| {
                let exp = &self.buffer[i];
                Experience {
                    state: exp.state.shallow_clone(),
                    action: exp.action,
                    reward: exp.reward,
                    next_state: exp.next_state.shallow_clone(),
                    done: exp.done,
                }
            })
            .collect()
    }

    /// Get number of experiences in buffer
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Check if buffer has enough experiences for training
    pub fn is_ready(&self, min_size: usize) -> bool {
        self.buffer.len() >= min_size
    }

    /// Clear all experiences
    pub fn clear(&mut self) {
        self.buffer.clear();
    }
}

/// Batch returned by PrioritizedReplayBuffer with IS weights.
pub struct PrioritizedBatch {
    pub experiences: Vec<Experience>,
    pub indices: Vec<usize>,
    pub is_weights: Tensor,
}

/// Replay buffer that samples proportional to TD-error priority.
pub struct PrioritizedReplayBuffer {
    tree: SumTree,
    data: Vec<Option<Experience>>,
    alpha: f64,
    beta: f64,
    beta_start: f64,
    beta_frames: usize,
    frame: usize,
    max_priority: f64,
    epsilon: f64,
}

impl PrioritizedReplayBuffer {
    /// Create a new prioritized replay buffer.
    pub fn new(capacity: usize, alpha: f64, beta_start: f64, beta_frames: usize) -> Self {
        let mut data = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            data.push(None);
        }
        Self {
            tree: SumTree::new(capacity),
            data,
            alpha,
            beta: beta_start,
            beta_start,
            beta_frames,
            frame: 0,
            max_priority: 1.0,
            epsilon: 1e-6,
        }
    }

    /// Add experience with max priority (sampled at least once).
    pub fn push(&mut self, experience: Experience) {
        let priority = self.max_priority.powf(self.alpha);
        let data_idx = self.tree.add(priority);
        self.data[data_idx] = Some(experience);
    }

    /// Sample a prioritized batch with importance-sampling weights.
    pub fn sample(&mut self, batch_size: usize, device: Device) -> PrioritizedBatch {
        // Anneal beta
        self.frame += 1;
        self.beta = (self.beta_start
            + self.frame as f64 * (1.0 - self.beta_start) / self.beta_frames as f64)
            .min(1.0);

        let total = self.tree.total();
        let segment = total / batch_size as f64;
        let n = self.tree.len() as f64;

        let mut experiences = Vec::with_capacity(batch_size);
        let mut indices = Vec::with_capacity(batch_size);
        let mut priorities = Vec::with_capacity(batch_size);
        let mut rng = rand::thread_rng();

        for i in 0..batch_size {
            let lo = segment * i as f64;
            let hi = segment * (i + 1) as f64;
            let value = rng.gen_range(lo..hi);
            let (data_idx, priority) = self.tree.sample(value);

            if let Some(exp) = &self.data[data_idx] {
                experiences.push(Experience {
                    state: exp.state.shallow_clone(),
                    action: exp.action,
                    reward: exp.reward,
                    next_state: exp.next_state.shallow_clone(),
                    done: exp.done,
                });
                indices.push(data_idx);
                priorities.push(priority);
            } else {
                // Fallback: resample from the full range
                let value2 = rng.gen_range(0.0..total);
                let (idx2, p2) = self.tree.sample(value2);
                if let Some(exp) = &self.data[idx2] {
                    experiences.push(Experience {
                        state: exp.state.shallow_clone(),
                        action: exp.action,
                        reward: exp.reward,
                        next_state: exp.next_state.shallow_clone(),
                        done: exp.done,
                    });
                    indices.push(idx2);
                    priorities.push(p2);
                }
            }
        }

        // Compute IS weights: w_i = (N * P(i))^(-beta)
        let is_weights: Vec<f32> = priorities
            .iter()
            .map(|&p| {
                let prob = p / total;
                let w = (n * prob).powf(-self.beta);
                (w as f32).min(100.0)
            })
            .collect();

        // Normalize by max weight
        let max_w = is_weights.iter().copied().fold(f32::MIN, f32::max);
        let normalized: Vec<f32> = is_weights.iter().map(|&w| w / max_w).collect();

        PrioritizedBatch {
            experiences,
            indices,
            is_weights: Tensor::from_slice(&normalized).to_device(device),
        }
    }

    /// Update priorities after computing TD errors.
    pub fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) {
        for (&idx, &td) in indices.iter().zip(td_errors.iter()) {
            let priority = (td as f64 + self.epsilon).powf(self.alpha);
            self.tree.update(idx, priority);
            if td as f64 + self.epsilon > self.max_priority {
                self.max_priority = td as f64 + self.epsilon;
            }
        }
    }

    /// Number of experiences stored.
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Check if buffer has enough experiences for training.
    pub fn is_ready(&self, min_size: usize) -> bool {
        self.tree.len() >= min_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Tensor;

    fn create_dummy_experience(action: i64) -> Experience {
        Experience {
            state: Tensor::zeros([1, 3, 15, 15], (tch::Kind::Float, Device::Cpu)),
            action,
            reward: 0.0,
            next_state: Tensor::zeros([1, 3, 15, 15], (tch::Kind::Float, Device::Cpu)),
            done: false,
        }
    }

    #[test]
    fn test_replay_buffer_push() {
        let mut buffer = ReplayBuffer::new(100);
        assert_eq!(buffer.len(), 0);

        buffer.push(create_dummy_experience(0));
        assert_eq!(buffer.len(), 1);

        buffer.push(create_dummy_experience(1));
        assert_eq!(buffer.len(), 2);
    }

    #[test]
    fn test_replay_buffer_capacity() {
        let mut buffer = ReplayBuffer::new(10);

        // Fill beyond capacity
        for i in 0..15 {
            buffer.push(create_dummy_experience(i));
        }

        // Should be capped at capacity
        assert_eq!(buffer.len(), 10);
    }

    #[test]
    fn test_replay_buffer_sample() {
        let mut buffer = ReplayBuffer::new(100);

        // Not enough samples
        let batch = buffer.sample(10);
        assert_eq!(batch.len(), 0);

        // Add experiences
        for i in 0..50 {
            buffer.push(create_dummy_experience(i));
        }

        // Sample batch
        let batch = buffer.sample(10);
        assert_eq!(batch.len(), 10);
    }

    #[test]
    fn test_replay_buffer_is_ready() {
        let mut buffer = ReplayBuffer::new(100);
        assert!(!buffer.is_ready(10));

        for i in 0..10 {
            buffer.push(create_dummy_experience(i));
        }

        assert!(buffer.is_ready(10));
        assert!(!buffer.is_ready(11));
    }

    #[test]
    fn test_replay_buffer_clear() {
        let mut buffer = ReplayBuffer::new(100);
        for i in 0..10 {
            buffer.push(create_dummy_experience(i));
        }

        assert_eq!(buffer.len(), 10);

        buffer.clear();
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
    }

    // --- PrioritizedReplayBuffer tests ---

    fn create_per_experience(action: i64, reward: f32) -> Experience {
        Experience {
            state: Tensor::zeros([1, 28], (tch::Kind::Float, Device::Cpu)),
            action,
            reward,
            next_state: Tensor::zeros([1, 28], (tch::Kind::Float, Device::Cpu)),
            done: false,
        }
    }

    #[test]
    fn test_per_push_sample() {
        let mut buf = PrioritizedReplayBuffer::new(100, 0.6, 0.4, 100_000);
        for i in 0..20 {
            buf.push(create_per_experience(i % 3, i as f32));
        }
        assert_eq!(buf.len(), 20);

        let batch = buf.sample(8, Device::Cpu);
        assert_eq!(batch.experiences.len(), 8);
        assert_eq!(batch.indices.len(), 8);
        assert_eq!(batch.is_weights.size(), vec![8]);
    }

    #[test]
    fn test_per_is_weights_bounded() {
        let mut buf = PrioritizedReplayBuffer::new(100, 0.6, 0.4, 100_000);
        for i in 0..50 {
            buf.push(create_per_experience(i % 3, i as f32));
        }

        let batch = buf.sample(16, Device::Cpu);
        let n = batch.is_weights.size()[0];
        for i in 0..n {
            let w = f64::try_from(batch.is_weights.get(i)).unwrap() as f32;
            assert!(w > 0.0, "IS weight should be positive, got {w}");
            assert!(w <= 100.0, "IS weight should be <= 100, got {w}");
        }
    }

    #[test]
    fn test_per_priority_update() {
        let mut buf = PrioritizedReplayBuffer::new(100, 0.6, 0.4, 100_000);
        for i in 0..20 {
            buf.push(create_per_experience(i % 3, 0.0));
        }

        let batch = buf.sample(8, Device::Cpu);
        let td_errors: Vec<f32> = vec![10.0; batch.indices.len()];
        buf.update_priorities(&batch.indices, &td_errors);

        // After update, total priority should have changed
        // Just verify no panic and buffer still works
        let batch2 = buf.sample(8, Device::Cpu);
        assert_eq!(batch2.experiences.len(), 8);
    }

    #[test]
    fn test_per_beta_anneals() {
        let mut buf = PrioritizedReplayBuffer::new(100, 0.6, 0.4, 100);
        for i in 0..20 {
            buf.push(create_per_experience(i % 3, 0.0));
        }

        // Sample many times to advance frame counter
        for _ in 0..50 {
            let _ = buf.sample(4, Device::Cpu);
        }

        // Beta should have increased from 0.4 toward 1.0
        assert!(buf.beta > 0.4, "Beta should anneal up, got {}", buf.beta);
    }

    #[test]
    fn test_per_high_priority_bias() {
        let mut buf = PrioritizedReplayBuffer::new(100, 0.6, 0.4, 100_000);

        // Add 10 low-priority items
        for i in 0..10 {
            buf.push(create_per_experience(0, 0.0));
            buf.update_priorities(&[i], &[0.1]);
        }

        // Add 1 high-priority item at index 10
        buf.push(create_per_experience(1, 0.0));
        buf.update_priorities(&[10], &[10.0]);

        // Sample many times and count how often index 10 appears
        let mut high_count = 0;
        let trials = 1000;
        for _ in 0..trials {
            let batch = buf.sample(1, Device::Cpu);
            if batch.indices[0] == 10 {
                high_count += 1;
            }
        }

        // High priority item should be sampled significantly more than 1/11
        let expected_uniform = trials as f64 / 11.0;
        assert!(
            high_count as f64 > expected_uniform * 2.0,
            "High priority item sampled {} times, expected >> {:.0}",
            high_count, expected_uniform
        );
    }
}
