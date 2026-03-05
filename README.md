# Snake DQN

A Snake game AI trained with **Dueling Deep Q-Network (DQN)** in Rust, using `tch-rs` (PyTorch C++ bindings).

Achieves an average score of ~28 food items eaten on a 10×10 board after ~14,000 episodes.

## Architecture

**Algorithm:** Dueling DQN with experience replay and epsilon-greedy exploration

**Neural network (MLP):**
- Input: flattened spatial observation (snake head, body, food, distance channels)
- Hidden: 256 → 256 (ReLU)
- Output: dueling streams → value + advantage → Q-values for 4 actions (UP/DOWN/LEFT/RIGHT)

**Hyperparameters:**
| Parameter | Value |
|---|---|
| Learning rate | 0.0003 |
| Discount (γ) | 0.99 |
| Replay buffer | 100,000 |
| Batch size | 64 |
| Target network update | every 500 steps |
| ε start / end / decay | 1.0 / 0.02 / 0.9995 |

**Reward shaping:**
- Eat food: `+10`
- Move closer to food: `+max(0.3, 1/√length)`
- Move away from food: `-max(0.3, 1/√length)`
- Die: `-50`
- Idle too long: `-1.0` (after `length×3 + 30` steps)

## Game Rules

- Board: 10×10 grid
- Snake starts at center (5,5), length 1, facing RIGHT
- 5 food items always present
- Wall or self collision → game over
- Cannot reverse 180°

## Requirements

- Rust stable (≥ 1.70)
- [libtorch](https://pytorch.org/get-started/locally/) (PyTorch C++ library, CPU build sufficient)

### Set up libtorch (Windows)

1. Download the CPU build from [pytorch.org](https://pytorch.org/)
2. Extract and set environment variables:
```bat
set LIBTORCH=C:\path\to\libtorch
set PATH=%LIBTORCH%\lib;%PATH%
```

## Usage

### Train

```bash
cargo run --release --features ai -- train --episodes 20000
```

Or use the included batch file on Windows:
```bat
train.bat
```

### Watch trained agent play

```bash
cargo run --release --features ai -- watch
```

```bat
watch.bat
```

### Test game engine

```bash
cargo test
```

### Benchmark

```bash
cargo bench --features ai
```

## Performance

- Training throughput: **10,000+ episodes/minute** (release build, CPU)
- Best single-episode score: **38 food** (out of 95 possible on a 10×10 board)
- Average score after 14,000 episodes: **~28 food**

## Project Structure

```
src/
├── engine/          # Pure game state machine (no I/O)
│   ├── types.rs     # Position, Direction, CellState, GameState
│   ├── snake.rs     # VecDeque-based snake entity
│   ├── board.rs     # 10×10 grid, food management
│   └── game.rs      # tick() → new state
├── ai/              # DQN agent (feature-gated: --features ai)
│   ├── model.rs     # Dueling DQN network (tch-rs)
│   ├── agent.rs     # Action selection, learning step
│   ├── trainer.rs   # Training loop, checkpointing
│   ├── replay_buffer.rs
│   ├── observation.rs
│   └── types.rs
└── main.rs          # CLI: train / watch / benchmark
checkpoints/best/    # Pretrained weights (~580KB)
```

## Checkpoints

A pretrained checkpoint is included in `checkpoints/best/` (policy and target networks in SafeTensors format).

Load it automatically by running `watch` without arguments — it defaults to `./checkpoints/best`.

## License

MIT
