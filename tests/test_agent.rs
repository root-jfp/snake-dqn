//! Integration tests for AI agent

#[cfg(feature = "ai")]
mod ai_tests {
    use snake_game::ai::*;
    use snake_game::ai::types::{STATE_SIZE, CNN_CHANNELS};
    use snake_game::Game;
    use tch::{Device, Kind, Tensor};

    #[test]
    fn test_observation_encoding_size() {
        let game = Game::new_with_seed(42);
        let state = snake_game::ai::observation::encode_state(&game);
        assert_eq!(state.len(), 28);
    }

    #[test]
    fn test_observation_all_normalized() {
        let game = Game::new_with_seed(42);
        let state = snake_game::ai::observation::encode_state(&game);
        for (i, &val) in state.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&val),
                "Feature {} out of [0,1] range: {}",
                i,
                val
            );
        }
    }

    #[test]
    fn test_observation_initial_direction_right() {
        let game = Game::new_with_seed(42);
        let state = snake_game::ai::observation::encode_state(&game);
        // Direction one-hot at indices 24..28: [up, down, left, right]
        assert_eq!(state[24], 0.0); // not up
        assert_eq!(state[25], 0.0); // not down
        assert_eq!(state[26], 0.0); // not left
        assert_eq!(state[27], 1.0); // right
    }

    #[test]
    fn test_observation_ray_data() {
        let game = Game::new_with_seed(42);
        let state = snake_game::ai::observation::encode_state(&game);
        // Snake starts at (5,5) on 10x10 board
        // Up: 6 steps to OOB = 6/10
        let expected_up = 6.0 / 10.0;
        // Right: 5 steps to OOB = 5/10
        let expected_right = 5.0 / 10.0;
        // Down: 5 steps to OOB = 5/10
        let expected_down = 5.0 / 10.0;
        // Left: 6 steps to OOB = 6/10
        let expected_left = 6.0 / 10.0;
        assert!((state[0] - expected_up).abs() < 0.01, "Up wall: {}", state[0]);
        assert!((state[6] - expected_right).abs() < 0.01, "Right wall: {}", state[6]);
        assert!((state[12] - expected_down).abs() < 0.01, "Down wall: {}", state[12]);
        assert!((state[18] - expected_left).abs() < 0.01, "Left wall: {}", state[18]);
    }

    #[test]
    fn test_food_distance() {
        let game = Game::new_with_seed(42);
        let dist = snake_game::ai::observation::food_distance(&game);
        assert!(dist >= 0.0);
        assert!(dist < 20.0); // Max manhattan distance on 10x10 is 18
    }

    #[test]
    fn test_action_from_index_all() {
        assert_eq!(Action::from_index(0), Action::Straight);
        assert_eq!(Action::from_index(1), Action::TurnLeft);
        assert_eq!(Action::from_index(2), Action::TurnRight);
    }

    #[test]
    fn test_action_to_direction_all_headings() {
        use snake_game::Direction;

        // Straight preserves direction
        assert_eq!(Action::Straight.to_direction(Direction::Up), Direction::Up);
        assert_eq!(Action::Straight.to_direction(Direction::Right), Direction::Right);

        // TurnLeft rotates CCW
        assert_eq!(Action::TurnLeft.to_direction(Direction::Up), Direction::Left);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Right), Direction::Up);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Down), Direction::Right);
        assert_eq!(Action::TurnLeft.to_direction(Direction::Left), Direction::Down);

        // TurnRight rotates CW
        assert_eq!(Action::TurnRight.to_direction(Direction::Up), Direction::Right);
        assert_eq!(Action::TurnRight.to_direction(Direction::Right), Direction::Down);
        assert_eq!(Action::TurnRight.to_direction(Direction::Down), Direction::Left);
        assert_eq!(Action::TurnRight.to_direction(Direction::Left), Direction::Up);
    }

    #[test]
    fn test_replay_buffer_capacity() {
        use snake_game::ai::replay_buffer::ReplayBuffer;

        let mut buffer = ReplayBuffer::new(10);

        for i in 0..20_i64 {
            buffer.push(Experience {
                state: Tensor::zeros([1, STATE_SIZE], (Kind::Float, Device::Cpu)),
                action: i % 3,
                reward: 0.0,
                next_state: Tensor::zeros([1, STATE_SIZE], (Kind::Float, Device::Cpu)),
                done: false,
            });
        }

        assert_eq!(buffer.len(), 10);
    }

    #[test]
    fn test_replay_buffer_sampling() {
        use snake_game::ai::replay_buffer::ReplayBuffer;

        let mut buffer = ReplayBuffer::new(100);

        for i in 0..50_i64 {
            buffer.push(Experience {
                state: Tensor::zeros([1, STATE_SIZE], (Kind::Float, Device::Cpu)),
                action: i % 3,
                reward: 0.0,
                next_state: Tensor::zeros([1, STATE_SIZE], (Kind::Float, Device::Cpu)),
                done: false,
            });
        }

        let batch = buffer.sample(10);
        assert_eq!(batch.len(), 10);
    }

    #[test]
    fn test_agent_creation() {
        let config = TrainingConfig::default();
        let agent = DQNAgent::new(config);
        assert_eq!(agent.training_steps(), 0);
        assert_eq!(agent.buffer_len(), 0);
    }

    #[test]
    fn test_action_selection_bounds() {
        let config = TrainingConfig::default();
        let mut agent = DQNAgent::new(config);
        let state = Tensor::zeros([1, STATE_SIZE], (Kind::Float, agent.device()));

        for _ in 0..10 {
            let (action, q_values) = agent.select_action(&state, 1.0);
            assert!((0..3).contains(&action));
            assert_eq!(q_values.len(), 3);
        }
    }

    #[test]
    fn test_action_selection_greedy() {
        let config = TrainingConfig::default();
        let mut agent = DQNAgent::new(config);
        let state = Tensor::zeros([1, STATE_SIZE], (Kind::Float, agent.device()));
        let (action, _) = agent.select_action(&state, 0.0);
        assert!((0..3).contains(&action));
    }

    #[test]
    fn test_compute_reward_death() {
        let mut game = Game::new_with_seed(42);

        for _ in 0..20 {
            if !game.tick() {
                break;
            }
        }

        if game.state() == snake_game::GameState::GameOver {
            let prev_game = Game::new_with_seed(42);
            let reward = DQNAgent::compute_reward(&prev_game, &game, 1, 0);
            assert_eq!(reward, -50.0);
        }
    }

    #[test]
    fn test_compute_reward_survival() {
        let prev_game = Game::new_with_seed(42);
        let mut new_game = prev_game.clone();
        new_game.tick();

        if new_game.state() == snake_game::GameState::Playing {
            let reward = DQNAgent::compute_reward(&prev_game, &new_game, 1, 0);
            // At length 1, scale = max(1/sqrt(1), 0.3) = 1.0, so reward should be ±1.0
            assert!(reward == 1.0 || reward == -1.0, "reward was {}", reward);
        }
    }

    #[test]
    fn test_compute_reward_length_scaling() {
        let prev_game = Game::new_with_seed(42);
        let mut new_game = prev_game.clone();
        new_game.tick();

        if new_game.state() == snake_game::GameState::Playing {
            // At length 25, scale = max(1/sqrt(25), 0.3) = max(0.2, 0.3) = 0.3
            let reward = DQNAgent::compute_reward(&prev_game, &new_game, 25, 0);
            assert!(
                (reward.abs() - 0.3).abs() < 0.01,
                "Expected ~±0.3 at length 25, got {}",
                reward
            );
        }
    }

    #[test]
    fn test_compute_reward_idle_penalty() {
        let prev_game = Game::new_with_seed(42);
        let mut new_game = prev_game.clone();
        new_game.tick();

        if new_game.state() == snake_game::GameState::Playing {
            // At length 1, idle threshold = 1*3+30 = 33
            // With steps_without_food = 100 (way past threshold)
            let reward = DQNAgent::compute_reward(&prev_game, &new_game, 1, 100);
            // Should be distance reward (±1.0) minus 1.0
            assert!(reward == 0.0 || reward == -2.0, "reward was {}", reward);
        }
    }

    #[test]
    fn test_full_episode() {
        let config = TrainingConfig::default();
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);

        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);

        assert!(result.steps > 0);
        assert!(result.steps <= 100);
    }

    #[test]
    fn test_training_step_without_replay() {
        let config = TrainingConfig::default();
        let mut agent = DQNAgent::new(config);

        // Without enough experiences, training should return None
        let loss = agent.train_step();
        assert!(loss.is_none());
    }

    #[test]
    fn test_checkpoint_save_load() {
        use tempfile::tempdir;

        let temp_dir = tempdir().unwrap();
        let checkpoint_path = temp_dir.path().join("test_checkpoint");

        let config = TrainingConfig::default();
        let agent = DQNAgent::new(config);

        agent.save(&checkpoint_path).unwrap();

        let loaded_agent = DQNAgent::load(&checkpoint_path).unwrap();

        assert_eq!(agent.config().learning_rate, loaded_agent.config().learning_rate);
        assert_eq!(agent.config().gamma, loaded_agent.config().gamma);
        assert_eq!(agent.config().hidden_size_1, loaded_agent.config().hidden_size_1);
        assert_eq!(agent.config().hidden_size_2, loaded_agent.config().hidden_size_2);
    }

    #[test]
    fn test_observation_normalized_at_edge() {
        let mut game = Game::new_with_seed(42);
        // Tick right towards wall (head starts at x=5, 4 ticks → x=9)
        for _ in 0..4 {
            if !game.tick() {
                break;
            }
        }
        let state = snake_game::ai::observation::encode_state(&game);
        for (i, &val) in state.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&val),
                "Feature {} out of [0,1] at edge: {}",
                i,
                val
            );
        }
    }

    #[test]
    fn test_episode_ends_on_death() {
        let config = TrainingConfig::default();
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);

        // Use a seed where snake will hit wall going right
        let mut game = Game::new_with_seed(42);
        let result = trainer.run_episode(&mut game, 10000);

        // Should end before max_steps (death or loop detection)
        assert!(result.steps < 10000);
    }

    // --- Phase 4: Variant integration tests ---

    #[test]
    fn test_dueling_only_episode() {
        let config = TrainingConfig { dueling: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        assert_eq!(agent.training_steps(), 0);

        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
        assert!(result.steps <= 100);
    }

    #[test]
    fn test_per_only_episode() {
        let config = TrainingConfig { prioritized_replay: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        assert_eq!(agent.buffer_len(), 0);

        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_noisy_only_episode() {
        let config = TrainingConfig { noisy_nets: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);

        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);

        // Epsilon should not decay with noisy nets
        let epsilon_before = trainer.epsilon();
        // Run another episode — epsilon should stay the same
        let mut game2 = Game::new();
        trainer.run_episode(&mut game2, 50);
        assert_eq!(trainer.epsilon(), epsilon_before);
    }

    #[test]
    fn test_all_variants_combined_episode() {
        let config = TrainingConfig {
            dueling: true, prioritized_replay: true, noisy_nets: true,
            ..TrainingConfig::default()
        };
        let agent = DQNAgent::new(config);

        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_all_variants_checkpoint_roundtrip() {
        use tempfile::tempdir;

        let temp_dir = tempdir().unwrap();
        let checkpoint_path = temp_dir.path().join("all_variants");

        let config = TrainingConfig {
            dueling: true, prioritized_replay: true, noisy_nets: true,
            ..TrainingConfig::default()
        };

        let agent = DQNAgent::new(config);
        agent.save(&checkpoint_path).unwrap();

        let loaded = DQNAgent::load(&checkpoint_path).unwrap();
        assert!(loaded.config().dueling);
        assert!(loaded.config().prioritized_replay);
        assert!(loaded.config().noisy_nets);
        assert_eq!(loaded.config().hidden_size_1, 256);

        // Verify loaded agent can run
        let mut trainer = Trainer::new(loaded);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 50);
        assert!(result.steps > 0);
    }

    // --- Phase 5: CNN spatial grid observation tests ---

    #[test]
    fn test_cnn_observation_shape() {
        use snake_game::BOARD_SIZE;
        let game = Game::new_with_seed(42);
        let tensor = snake_game::ai::observation::encode_state_grid(&game, Device::Cpu);
        assert_eq!(tensor.size(), vec![1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64]);
    }

    #[test]
    fn test_cnn_observation_head_direction() {
        let game = Game::new_with_seed(42);
        let tensor = snake_game::ai::observation::encode_state_grid(&game, Device::Cpu);
        let head = game.snake_head();
        // Initial direction is Right → head value = 0.5
        let val = f64::try_from(
            tensor.get(0).get(0).get(head.y as i64).get(head.x as i64),
        ).unwrap();
        assert!((val - 0.5).abs() < 1e-5, "head val={val}, expected 0.5 for Right");
    }

    #[test]
    fn test_cnn_observation_body_gradient() {
        // Grow the snake so body gradient is meaningful
        let mut game = Game::new_with_seed(42);
        for _ in 0..5 {
            if !game.tick() { break; }
        }
        let tensor = snake_game::ai::observation::encode_state_grid(&game, Device::Cpu);
        // Channel 1 body gradient: values should be in [0, 1]
        let body_channel = tensor.get(0).get(1);
        let max_val = f64::try_from(body_channel.max()).unwrap();
        let min_val = f64::try_from(body_channel.min()).unwrap();
        assert!(min_val >= 0.0, "body min={min_val}");
        assert!(max_val <= 1.0, "body max={max_val}");
    }

    #[test]
    fn test_cnn_observation_bounded() {
        let game = Game::new_with_seed(42);
        let tensor = snake_game::ai::observation::encode_state_grid(&game, Device::Cpu);
        let min_val = f64::try_from(tensor.min()).unwrap();
        let max_val = f64::try_from(tensor.max()).unwrap();
        assert!(min_val >= 0.0, "min={min_val}");
        assert!(max_val <= 1.0, "max={max_val}");
    }

    #[test]
    fn test_cnn_agent_creation() {
        let config = TrainingConfig { use_cnn: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        assert_eq!(agent.training_steps(), 0);
        assert!(agent.config().use_cnn);
    }

    #[test]
    fn test_cnn_episode() {
        let config = TrainingConfig { use_cnn: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
        assert!(result.steps <= 100);
    }

    #[test]
    fn test_cnn_dueling_episode() {
        let config = TrainingConfig { use_cnn: true, dueling: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_cnn_noisy_episode() {
        let config = TrainingConfig { use_cnn: true, noisy_nets: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_cnn_all_variants_episode() {
        let config = TrainingConfig {
            use_cnn: true, dueling: true, prioritized_replay: true, noisy_nets: true,
            ..TrainingConfig::default()
        };
        let agent = DQNAgent::new(config);
        let mut trainer = Trainer::new(agent);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 100);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_cnn_checkpoint_roundtrip() {
        use tempfile::tempdir;

        let temp_dir = tempdir().unwrap();
        let checkpoint_path = temp_dir.path().join("cnn_checkpoint");

        let config = TrainingConfig { use_cnn: true, ..TrainingConfig::default() };
        let agent = DQNAgent::new(config);
        agent.save(&checkpoint_path).unwrap();

        let loaded = DQNAgent::load(&checkpoint_path).unwrap();
        assert!(loaded.config().use_cnn);

        let mut trainer = Trainer::new(loaded);
        let mut game = Game::new();
        let result = trainer.run_episode(&mut game, 50);
        assert!(result.steps > 0);
    }

    #[test]
    fn test_encode_game_state_dispatch() {
        use snake_game::BOARD_SIZE;
        let game = Game::new_with_seed(42);
        let fc = snake_game::ai::observation::encode_game_state(&game, false, Device::Cpu);
        assert_eq!(fc.size(), vec![1, STATE_SIZE]);
        let cnn = snake_game::ai::observation::encode_game_state(&game, true, Device::Cpu);
        assert_eq!(cnn.size(), vec![1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64]);
    }

    #[test]
    fn test_backward_compat_old_config() {
        // Old JSON without use_cnn should deserialize with use_cnn=false
        let json = r#"{"hidden_size_1":256,"hidden_size_2":256,"learning_rate":0.0005,"gamma":0.99,"epsilon_start":1.0,"epsilon_end":0.01,"epsilon_decay":0.998,"buffer_capacity":100000,"batch_size":64,"min_replay_size":1000,"target_update_freq":200}"#;
        let config: TrainingConfig = serde_json::from_str(json).unwrap();
        assert!(!config.use_cnn);
        assert!(!config.dueling);
        assert!(!config.noisy_nets);
        assert!(!config.prioritized_replay);
    }
}
