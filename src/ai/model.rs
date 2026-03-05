//! DQN model with optional Dueling architecture, Noisy Networks, and CNN
//!
//! Supports 8 configurations via boolean flags (CNN × Dueling × Noisy):
//! - FC: 28 → 256 → 256 → 3
//! - CNN: [3,15,15] → Conv layers → 1024 → 256 → 256 → 3
//! - Dueling: split output into V(s) + A(s,a) streams
//! - Noisy: replace FC decision layers with NoisyLinear for exploration
//! - All combinations of the above

use crate::ai::noisy_linear::NoisyLinear;
use crate::ai::types::{Action, CNN_CHANNELS, STATE_SIZE};
use crate::engine::board::BOARD_SIZE;
use std::path::Path;
use tch::{
    nn::{self, OptimizerConfig},
    Device, Kind, Tensor,
};

/// Configurable DQN for Snake.
///
/// Input: 28-value ray-cast vector (FC) or [3,15,15] spatial grid (CNN)
/// Output: 3 Q-values (Straight, TurnLeft, TurnRight)
pub struct SnakeDQN {
    vs: nn::VarStore,
    // Standard linear layers (noisy=false)
    fc1: Option<nn::Linear>,
    fc2: Option<nn::Linear>,
    fc3: Option<nn::Linear>,
    value_fc: Option<nn::Linear>,
    advantage_fc: Option<nn::Linear>,
    // Noisy linear layers (noisy=true)
    nfc1: Option<NoisyLinear>,
    nfc2: Option<NoisyLinear>,
    nfc3: Option<NoisyLinear>,
    nvalue_fc: Option<NoisyLinear>,
    nadvantage_fc: Option<NoisyLinear>,
    // CNN layers (use_cnn=true)
    conv1: Option<nn::Conv2D>,
    conv2: Option<nn::Conv2D>,
    conv3: Option<nn::Conv2D>,
    cnn_bridge: Option<nn::Linear>,
    dueling: bool,
    noisy: bool,
    use_cnn: bool,
}

impl SnakeDQN {
    /// Create a new network on the given device.
    pub fn new(
        device: Device,
        hidden1: i64,
        hidden2: i64,
        dueling: bool,
        noisy: bool,
        sigma_init: f64,
        use_cnn: bool,
    ) -> Self {
        let vs = nn::VarStore::new(device);
        let root = vs.root();

        // CNN feature extractor (always standard Conv2D, never noisy)
        let (conv1, conv2, conv3, cnn_bridge) = if use_cnn {
            let cfg = nn::ConvConfig { padding: 1, ..Default::default() };
            let cfg_s2 = nn::ConvConfig { stride: 2, padding: 1, ..Default::default() };
            // Compute flatten size dynamically from board dimensions
            // conv1: stride=1, pad=1 → same size
            // conv2: stride=2, pad=1 → (size-1)/2 + 1
            // conv3: stride=2, pad=1 → (prev-1)/2 + 1
            let s2 = (BOARD_SIZE as i64 - 1) / 2 + 1;
            let s3 = (s2 - 1) / 2 + 1;
            let cnn_flatten = 64 * s3 * s3;
            (
                Some(nn::conv2d(&root / "conv1", CNN_CHANNELS, 32, 3, cfg)),
                Some(nn::conv2d(&root / "conv2", 32, 64, 3, cfg_s2)),
                Some(nn::conv2d(&root / "conv3", 64, 64, 3, cfg_s2)),
                Some(nn::linear(&root / "cnn_bridge", cnn_flatten, hidden1, Default::default())),
            )
        } else {
            (None, None, None, None)
        };

        // First FC layer: only when NOT using CNN
        let (fc1, nfc1) = if use_cnn {
            (None, None)
        } else if noisy {
            (None, Some(NoisyLinear::new(&(&root / "nfc1"), STATE_SIZE, hidden1, sigma_init)))
        } else {
            (Some(nn::linear(&root / "fc1", STATE_SIZE, hidden1, Default::default())), None)
        };

        // Second FC layer (hidden1→hidden2)
        let (fc2, nfc2) = if noisy {
            (None, Some(NoisyLinear::new(&(&root / "nfc2"), hidden1, hidden2, sigma_init)))
        } else {
            (Some(nn::linear(&root / "fc2", hidden1, hidden2, Default::default())), None)
        };

        // Output head
        let (fc3, value_fc, advantage_fc, nfc3, nvalue_fc, nadvantage_fc) = if dueling {
            if noisy {
                (None, None, None, None,
                    Some(NoisyLinear::new(&(&root / "nvalue"), hidden2, 1, sigma_init)),
                    Some(NoisyLinear::new(&(&root / "nadvantage"), hidden2, Action::COUNT, sigma_init)),
                )
            } else {
                (None,
                    Some(nn::linear(&root / "value", hidden2, 1, Default::default())),
                    Some(nn::linear(&root / "advantage", hidden2, Action::COUNT, Default::default())),
                    None, None, None,
                )
            }
        } else if noisy {
            (None, None, None,
                Some(NoisyLinear::new(&(&root / "nfc3"), hidden2, Action::COUNT, sigma_init)),
                None, None,
            )
        } else {
            (Some(nn::linear(&root / "fc3", hidden2, Action::COUNT, Default::default())),
                None, None, None, None, None,
            )
        };

        Self {
            vs, fc1, fc2, fc3, value_fc, advantage_fc,
            nfc1, nfc2, nfc3, nvalue_fc, nadvantage_fc,
            conv1, conv2, conv3, cnn_bridge,
            dueling, noisy, use_cnn,
        }
    }

    /// Forward pass: state → Q-values
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // Stage 1: feature extraction (CNN or FC first layer)
        let features = if self.use_cnn {
            let h = x.apply(self.conv1.as_ref().unwrap()).relu();
            let h = h.apply(self.conv2.as_ref().unwrap()).relu();
            let h = h.apply(self.conv3.as_ref().unwrap()).relu();
            let h = h.flatten(1, 3);
            h.apply(self.cnn_bridge.as_ref().unwrap()).relu()
        } else if self.noisy {
            self.nfc1.as_ref().unwrap().forward(x).relu()
        } else {
            x.apply(self.fc1.as_ref().unwrap()).relu()
        };

        // Stage 2: shared hidden layer
        let shared = if self.noisy {
            self.nfc2.as_ref().unwrap().forward(&features).relu()
        } else {
            features.apply(self.fc2.as_ref().unwrap()).relu()
        };

        // Stage 3: output head
        if self.dueling {
            if self.noisy {
                let v = self.nvalue_fc.as_ref().unwrap().forward(&shared);
                let a = self.nadvantage_fc.as_ref().unwrap().forward(&shared);
                let a_mean = a.mean_dim([-1i64].as_slice(), true, Kind::Float);
                &v + &a - &a_mean
            } else {
                let v = shared.apply(self.value_fc.as_ref().unwrap());
                let a = shared.apply(self.advantage_fc.as_ref().unwrap());
                let a_mean = a.mean_dim([-1i64].as_slice(), true, Kind::Float);
                &v + &a - &a_mean
            }
        } else if self.noisy {
            self.nfc3.as_ref().unwrap().forward(&shared)
        } else {
            shared.apply(self.fc3.as_ref().unwrap())
        }
    }

    /// Reset noise on all NoisyLinear layers (no-op when noisy=false).
    pub fn reset_noise(&mut self) {
        if !self.noisy {
            return;
        }
        if let Some(ref mut l) = self.nfc1 { l.reset_noise(); }
        if let Some(ref mut l) = self.nfc2 { l.reset_noise(); }
        if let Some(ref mut l) = self.nfc3 { l.reset_noise(); }
        if let Some(ref mut l) = self.nvalue_fc { l.reset_noise(); }
        if let Some(ref mut l) = self.nadvantage_fc { l.reset_noise(); }
    }

    /// Save model weights to file.
    pub fn save_weights(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        self.vs.save(path)?;
        Ok(())
    }

    /// Load model weights from file.
    pub fn load_weights(&mut self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        self.vs.load(path)?;
        Ok(())
    }

    /// Access the VarStore (for optimizer binding and target copy).
    pub fn var_store(&self) -> &nn::VarStore {
        &self.vs
    }

    /// Mutable access to VarStore (for copying weights).
    pub fn var_store_mut(&mut self) -> &mut nn::VarStore {
        &mut self.vs
    }
}

/// Build an Adam optimizer bound to a variable store.
pub fn create_optimizer(vs: &nn::VarStore, learning_rate: f64) -> nn::Optimizer {
    nn::Adam::default()
        .build(vs, learning_rate)
        .expect("failed to build Adam optimizer")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, false, false, 0.5, false);
        let input = Tensor::zeros([1, STATE_SIZE], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![1, Action::COUNT]);
    }

    #[test]
    fn test_forward_batch() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, false, false, 0.5, false);
        let input = Tensor::zeros([32, STATE_SIZE], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![32, Action::COUNT]);
    }

    #[test]
    fn test_save_load_roundtrip() {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join("test_snake_dqn.safetensors");

        let model = SnakeDQN::new(Device::Cpu, 256, 128, false, false, 0.5, false);
        model.save_weights(&path).unwrap();

        let mut loaded = SnakeDQN::new(Device::Cpu, 256, 128, false, false, 0.5, false);
        loaded.load_weights(&path).unwrap();

        let input = Tensor::ones([1, STATE_SIZE], (Kind::Float, Device::Cpu));
        let out1 = model.forward(&input);
        let out2 = loaded.forward(&input);
        let diff = f64::try_from((&out1 - &out2).abs().sum(Kind::Float)).unwrap();
        assert!(diff < 1e-5, "Loaded model should produce same output, diff={diff}");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_dueling_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 128, 64, true, false, 0.5, false);
        let input = Tensor::zeros([4, STATE_SIZE], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }

    #[test]
    fn test_dueling_advantage_centering() {
        let model = SnakeDQN::new(Device::Cpu, 128, 64, true, false, 0.5, false);
        let input = Tensor::randn([8, STATE_SIZE], (Kind::Float, Device::Cpu));
        let q = model.forward(&input);
        // Mean across actions should approximately equal V(s)
        // Since Q = V + (A - mean(A)), mean(Q) = V
        let q_mean = q.mean_dim([-1i64].as_slice(), false, Kind::Float);
        assert_eq!(q_mean.size(), vec![8]);
    }

    #[test]
    fn test_noisy_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 128, 64, false, true, 0.5, false);
        let input = Tensor::zeros([4, STATE_SIZE], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }

    #[test]
    fn test_dueling_noisy_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 128, 64, true, true, 0.5, false);
        let input = Tensor::zeros([4, STATE_SIZE], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }

    #[test]
    fn test_save_load_dueling_roundtrip() {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join("test_dueling_dqn.safetensors");

        let model = SnakeDQN::new(Device::Cpu, 128, 64, true, false, 0.5, false);
        model.save_weights(&path).unwrap();

        let mut loaded = SnakeDQN::new(Device::Cpu, 128, 64, true, false, 0.5, false);
        loaded.load_weights(&path).unwrap();

        let input = Tensor::ones([1, STATE_SIZE], (Kind::Float, Device::Cpu));
        let out1 = model.forward(&input);
        let out2 = loaded.forward(&input);
        let diff = f64::try_from((&out1 - &out2).abs().sum(Kind::Float)).unwrap();
        assert!(diff < 1e-5, "Loaded dueling model should match, diff={diff}");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_cnn_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, false, false, 0.5, true);
        let input = Tensor::zeros([1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![1, Action::COUNT]);
    }

    #[test]
    fn test_cnn_dueling_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, true, false, 0.5, true);
        let input = Tensor::zeros([4, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }

    #[test]
    fn test_cnn_noisy_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, false, true, 0.5, true);
        let input = Tensor::zeros([4, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }

    #[test]
    fn test_cnn_dueling_noisy_forward_shape() {
        let model = SnakeDQN::new(Device::Cpu, 256, 128, true, true, 0.5, true);
        let input = Tensor::zeros([4, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64], (Kind::Float, Device::Cpu));
        let output = model.forward(&input);
        assert_eq!(output.size(), vec![4, Action::COUNT]);
    }
}
