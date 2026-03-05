//! Factorized Gaussian Noisy Linear layer for exploration
//!
//! Replaces epsilon-greedy with learned noise parameters.
//! Mu and sigma weights are registered in the VarStore (trained by optimizer).
//! Epsilon (noise) tensors are ephemeral and regenerated each forward pass.

use tch::{nn, Kind, Tensor};

/// Noisy linear layer with factorized Gaussian noise.
pub struct NoisyLinear {
    mu_weight: Tensor,
    sigma_weight: Tensor,
    mu_bias: Tensor,
    sigma_bias: Tensor,
    weight_epsilon: Tensor,
    bias_epsilon: Tensor,
    in_features: i64,
    out_features: i64,
}

impl NoisyLinear {
    /// Create a new NoisyLinear layer registered in the given VarStore path.
    pub fn new(vs: &nn::Path, in_f: i64, out_f: i64, sigma_init: f64) -> Self {
        let bound = 1.0 / (in_f as f64).sqrt();
        let sigma_val = sigma_init / (in_f as f64).sqrt();

        let mu_weight = vs.var(
            "mu_weight",
            &[out_f, in_f],
            nn::Init::Uniform { lo: -bound, up: bound },
        );
        let sigma_weight = vs.var(
            "sigma_weight",
            &[out_f, in_f],
            nn::Init::Const(sigma_val),
        );
        let mu_bias = vs.var(
            "mu_bias",
            &[out_f],
            nn::Init::Uniform { lo: -bound, up: bound },
        );
        let sigma_bias = vs.var(
            "sigma_bias",
            &[out_f],
            nn::Init::Const(sigma_val),
        );

        let device = vs.device();
        let weight_epsilon = Tensor::zeros([out_f, in_f], (Kind::Float, device));
        let bias_epsilon = Tensor::zeros([out_f], (Kind::Float, device));

        let mut layer = Self {
            mu_weight,
            sigma_weight,
            mu_bias,
            sigma_bias,
            weight_epsilon,
            bias_epsilon,
            in_features: in_f,
            out_features: out_f,
        };
        layer.reset_noise();
        layer
    }

    /// Resample factorized noise.
    pub fn reset_noise(&mut self) {
        let device = self.mu_weight.device();
        let eps_p = Self::scale_noise(self.in_features, device);
        let eps_q = Self::scale_noise(self.out_features, device);
        self.weight_epsilon = eps_q.unsqueeze(1) * eps_p.unsqueeze(0);
        self.bias_epsilon = eps_q;
    }

    /// Forward pass: x @ (mu_w + sigma_w * eps_w)^T + (mu_b + sigma_b * eps_b)
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let weight = &self.mu_weight + &self.sigma_weight * &self.weight_epsilon;
        let bias = &self.mu_bias + &self.sigma_bias * &self.bias_epsilon;
        x.matmul(&weight.tr()) + &bias
    }

    /// Factorized noise: f(x) = sign(x) * sqrt(|x|)
    fn scale_noise(size: i64, device: tch::Device) -> Tensor {
        let x = Tensor::randn([size], (Kind::Float, device));
        x.sign() * x.abs().sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    #[test]
    fn test_output_shape() {
        let vs = nn::VarStore::new(Device::Cpu);
        let layer = NoisyLinear::new(&vs.root(), 28, 64, 0.5);
        let input = Tensor::zeros([4, 28], (Kind::Float, Device::Cpu));
        let output = layer.forward(&input);
        assert_eq!(output.size(), vec![4, 64]);
    }

    #[test]
    fn test_different_after_reset() {
        let vs = nn::VarStore::new(Device::Cpu);
        let mut layer = NoisyLinear::new(&vs.root(), 28, 64, 0.5);
        let input = Tensor::ones([1, 28], (Kind::Float, Device::Cpu));

        let out1 = layer.forward(&input);
        layer.reset_noise();
        let out2 = layer.forward(&input);

        let diff = f64::try_from((&out1 - &out2).abs().sum(Kind::Float)).unwrap();
        assert!(diff > 1e-6, "Outputs should differ after reset_noise, diff={diff}");
    }

    #[test]
    fn test_gradient_flows() {
        let vs = nn::VarStore::new(Device::Cpu);
        let layer = NoisyLinear::new(&vs.root(), 28, 3, 0.5);
        let input = Tensor::ones([1, 28], (Kind::Float, Device::Cpu));

        let output = layer.forward(&input);
        let loss = output.sum(Kind::Float);
        loss.backward();

        // Check that mu_weight has gradients
        let grad = layer.mu_weight.grad();
        assert!(grad.defined(), "mu_weight should have gradients");
        let grad_sum = f64::try_from(grad.abs().sum(Kind::Float)).unwrap();
        assert!(grad_sum > 0.0, "mu_weight gradient should be non-zero");

        // Check that sigma_weight has gradients
        let sgrad = layer.sigma_weight.grad();
        assert!(sgrad.defined(), "sigma_weight should have gradients");
    }

    #[test]
    fn test_no_grad_safe() {
        let vs = nn::VarStore::new(Device::Cpu);
        let layer = NoisyLinear::new(&vs.root(), 28, 3, 0.5);
        let input = Tensor::ones([1, 28], (Kind::Float, Device::Cpu));

        let output = tch::no_grad(|| layer.forward(&input));
        assert_eq!(output.size(), vec![1, 3]);
        let val = f64::try_from(output.abs().sum(Kind::Float)).unwrap();
        assert!(val.is_finite(), "Output should be finite in no_grad mode");
    }
}
