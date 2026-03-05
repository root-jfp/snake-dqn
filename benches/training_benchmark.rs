//! Training performance benchmarks

#[cfg(feature = "ai")]
use criterion::{black_box, criterion_group, criterion_main, Criterion};

#[cfg(feature = "ai")]
use snake_game::ai::{DQNAgent, Trainer, TrainingConfig};
#[cfg(feature = "ai")]
use snake_game::Game;

#[cfg(feature = "ai")]
fn benchmark_episode_throughput(c: &mut Criterion) {
    let config = TrainingConfig::default();
    let agent = DQNAgent::new(config);
    let mut trainer = Trainer::new(agent);

    c.bench_function("episode_throughput", |b| {
        b.iter(|| {
            let mut game = Game::new();
            trainer.run_episode(black_box(&mut game), 1000)
        })
    });
}

#[cfg(feature = "ai")]
fn benchmark_training_step(c: &mut Criterion) {
    let config = TrainingConfig::default();
    let mut agent = DQNAgent::new(config);

    // Fill replay buffer
    use snake_game::ai::observation::encode_state;
    use snake_game::ai::types::Experience;
    use tch::Tensor;

    use snake_game::ai::types::STATE_SIZE;

    for i in 0..2000 {
        let game = Game::new_with_seed(i);
        let state_arr = encode_state(&game);
        let state = Tensor::from_slice(&state_arr)
            .to_device(agent.device())
            .view([1, STATE_SIZE]);
        let next_state = state.shallow_clone();

        agent.store_experience(Experience {
            state,
            action: (i % 3) as i64,
            reward: 0.0,
            next_state,
            done: false,
        });
    }

    c.bench_function("training_step", |b| {
        b.iter(|| {
            agent.train_step()
        })
    });
}

#[cfg(feature = "ai")]
criterion_group!(benches, benchmark_episode_throughput, benchmark_training_step);

#[cfg(feature = "ai")]
criterion_main!(benches);

#[cfg(not(feature = "ai"))]
fn main() {
    println!("AI benchmarks require the 'ai' feature");
    println!("Run with: cargo bench --features ai");
}
