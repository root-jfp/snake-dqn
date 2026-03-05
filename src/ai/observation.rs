//! Game state observation encoding for neural network input
//!
//! Two encoding modes:
//! - **Ray-cast (FC):** 28-value feature vector (8 directions × 3 features + 4 direction one-hot)
//! - **Spatial grid (CNN):** 3-channel BOARD_SIZE×BOARD_SIZE tensor (head, body gradient, food)

use crate::ai::types::{CNN_CHANNELS, STATE_SIZE};
use crate::engine::board::BOARD_SIZE;
use crate::{CellState, Direction, Game, Position};

/// 8 ray-cast directions: Up, Up-Right, Right, Down-Right, Down, Down-Left, Left, Up-Left
const DIRS: [(i8, i8); 8] = [
    (0, -1),   // Up
    (1, -1),   // Up-Right
    (1, 0),    // Right
    (1, 1),    // Down-Right
    (0, 1),    // Down
    (-1, 1),   // Down-Left
    (-1, 0),   // Left
    (-1, -1),  // Up-Left
];

/// Maximum normalized distance (board is BOARD_SIZE×BOARD_SIZE)
const MAX_DIST: f32 = BOARD_SIZE as f32;

/// Encode game state as a 28-value ray-cast feature vector.
///
/// Features (per direction, 8 directions):
/// - distance to wall (normalized 0-1)
/// - distance to food (normalized, 1.0 if none in that ray)
/// - distance to body (normalized, 1.0 if none in that ray)
///
/// Plus 4 direction one-hot values at indices 24-27.
#[inline]
pub fn encode_state(game: &Game) -> [f32; 28] {
    let head = game.snake_head();
    let dir = game.snake_direction();

    let mut state = [0.0f32; 28];

    // Cast 8 rays
    for (i, &(dx, dy)) in DIRS.iter().enumerate() {
        let (wall_dist, food_dist, body_dist) = cast_ray(head, dx, dy, game);
        state[i * 3]     = wall_dist;
        state[i * 3 + 1] = food_dist;
        state[i * 3 + 2] = body_dist;
    }

    // Direction one-hot at [24..28]
    match dir {
        Direction::Up    => state[24] = 1.0,
        Direction::Down  => state[25] = 1.0,
        Direction::Left  => state[26] = 1.0,
        Direction::Right => state[27] = 1.0,
    }

    state
}

/// Cast a ray from head in direction (dx, dy).
///
/// Returns (wall_dist, food_dist, body_dist), all normalized to [0, 1].
/// wall_dist is always found; food_dist and body_dist are 1.0 if not found.
#[inline]
fn cast_ray(head: Position, dx: i8, dy: i8, game: &Game) -> (f32, f32, f32) {
    let mut food_dist = 1.0f32;
    let mut body_dist = 1.0f32;

    let mut x = head.x as i16;
    let mut y = head.y as i16;
    let mut steps = 0u16;

    let wall_dist = loop {
        x += dx as i16;
        y += dy as i16;
        steps += 1;

        // Out of bounds = wall
        if !(0..BOARD_SIZE as i16).contains(&x) || !(0..BOARD_SIZE as i16).contains(&y) {
            break steps as f32 / MAX_DIST;
        }

        let pos = Position::new(x as u8, y as u8);
        let cell = game.board().get_cell(pos);

        // Record first food hit
        if food_dist == 1.0 && cell == CellState::Food {
            food_dist = steps as f32 / MAX_DIST;
        }

        // Record first body hit
        if body_dist == 1.0 && (cell == CellState::SnakeBody || cell == CellState::SnakeHead) {
            body_dist = steps as f32 / MAX_DIST;
        }
    };

    (wall_dist, food_dist, body_dist)
}

/// Encode game state as a [1, 3, BOARD_SIZE, BOARD_SIZE] spatial grid tensor for CNN input.
///
/// Channels:
/// - 0: Snake head (direction-encoded value: Up=0.25, Right=0.5, Down=0.75, Left=1.0)
/// - 1: Snake body gradient (1.0 near head → 0.0 at tail tip)
/// - 2: Food positions (1.0 at each food cell)
pub fn encode_state_grid(game: &Game, device: tch::Device) -> tch::Tensor {
    const GRID_CELLS: usize = BOARD_SIZE * BOARD_SIZE;
    let mut grid = vec![0.0f32; CNN_CHANNELS as usize * GRID_CELLS];
    let head = game.snake_head();
    let dir = game.snake_direction();

    // Channel 0: head with direction-encoded value
    let dir_val = match dir {
        Direction::Up => 0.25,
        Direction::Right => 0.5,
        Direction::Down => 0.75,
        Direction::Left => 1.0,
    };
    grid[head.y as usize * BOARD_SIZE + head.x as usize] = dir_val;

    // Channel 1: body gradient (skip head at index 0)
    let body: Vec<Position> = game.snake_body().collect();
    let body_len = body.len();
    if body_len > 1 {
        for (i, pos) in body.iter().enumerate().skip(1) {
            let value = 1.0 - (i as f32 / (body_len - 1) as f32);
            grid[GRID_CELLS + pos.y as usize * BOARD_SIZE + pos.x as usize] = value;
        }
    }

    // Channel 2: food
    for food in game.board().food_positions() {
        grid[2 * GRID_CELLS + food.y as usize * BOARD_SIZE + food.x as usize] = 1.0;
    }

    tch::Tensor::from_slice(&grid)
        .view([1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64])
        .to_device(device)
}

/// Dispatch encoding based on config: CNN grid or FC ray-cast.
pub fn encode_game_state(game: &Game, use_cnn: bool, device: tch::Device) -> tch::Tensor {
    if use_cnn {
        encode_state_grid(game, device)
    } else {
        let arr = encode_state(game);
        tch::Tensor::from_slice(&arr)
            .to_device(device)
            .view([1, STATE_SIZE])
    }
}

/// Manhattan distance from head to nearest food.
pub fn food_distance(game: &Game) -> f32 {
    let head = game.snake_head();
    game.board()
        .food_positions()
        .map(|food| {
            (head.x as f32 - food.x as f32).abs() + (head.y as f32 - food.y as f32).abs()
        })
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Game;

    #[test]
    fn test_encode_state_length() {
        let game = Game::new_with_seed(42);
        let state = encode_state(&game);
        assert_eq!(state.len(), 28);
    }

    #[test]
    fn test_ray_wall_distances_center() {
        // Snake starts at (5,5) on 10x10 board
        let game = Game::new_with_seed(42);
        let state = encode_state(&game);

        // Up: 6 steps to OOB (y: 4,3,2,1,0,-1) = 6/10
        let expected_up = 6.0 / 10.0;
        // Right: 5 steps to OOB (x: 6,7,8,9,10) = 5/10
        let expected_right = 5.0 / 10.0;
        // Down: 5 steps to OOB (y: 6,7,8,9,10) = 5/10
        let expected_down = 5.0 / 10.0;
        // Left: 6 steps to OOB (x: 4,3,2,1,0,-1) = 6/10
        let expected_left = 6.0 / 10.0;

        assert!((state[0] - expected_up).abs() < 0.01, "Up wall dist: {}", state[0]);
        assert!((state[6] - expected_right).abs() < 0.01, "Right wall dist: {}", state[6]);
        assert!((state[12] - expected_down).abs() < 0.01, "Down wall dist: {}", state[12]);
        assert!((state[18] - expected_left).abs() < 0.01, "Left wall dist: {}", state[18]);
    }

    #[test]
    fn test_all_values_normalized() {
        let game = Game::new_with_seed(42);
        let state = encode_state(&game);
        for (i, &val) in state.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&val),
                "Feature {} out of range: {}",
                i,
                val
            );
        }
    }

    #[test]
    fn test_direction_one_hot() {
        let game = Game::new_with_seed(42);
        let state = encode_state(&game);
        // Initial direction is Right
        assert_eq!(state[24], 0.0); // not up
        assert_eq!(state[25], 0.0); // not down
        assert_eq!(state[26], 0.0); // not left
        assert_eq!(state[27], 1.0); // right
    }

    #[test]
    fn test_wall_distance_near_edge() {
        let mut game = Game::new_with_seed(42);
        // Move right 4 times towards edge (from x=5 to x=9)
        for _ in 0..4 {
            if !game.tick() {
                break;
            }
        }
        let state = encode_state(&game);
        let head = game.snake_head();
        // Right ray: steps to go OOB = (BOARD_SIZE - head.x), normalize by BOARD_SIZE
        let expected = (BOARD_SIZE as u16 - head.x as u16) as f32 / BOARD_SIZE as f32;
        let right_wall = state[6]; // direction index 2 (Right), feature 0 (wall)
        assert!(
            (right_wall - expected).abs() < 0.01,
            "Right wall dist: {} expected: {} head.x: {}",
            right_wall,
            expected,
            head.x
        );
    }

    #[test]
    fn test_food_distance() {
        let game = Game::new_with_seed(42);
        let dist = food_distance(&game);
        assert!(dist >= 0.0);
        assert!(dist < 20.0); // Max manhattan distance on 10x10 is 18
    }

    #[test]
    fn test_cnn_grid_shape() {
        let game = Game::new_with_seed(42);
        let tensor = encode_state_grid(&game, tch::Device::Cpu);
        assert_eq!(tensor.size(), vec![1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64]);
    }

    #[test]
    fn test_cnn_head_direction_encoding() {
        let game = Game::new_with_seed(42);
        let tensor = encode_state_grid(&game, tch::Device::Cpu);
        let head = game.snake_head();
        // Initial direction is Right → head value = 0.5
        let val = f64::try_from(
            tensor.get(0).get(0).get(head.y as i64).get(head.x as i64),
        ).unwrap();
        assert!((val - 0.5).abs() < 1e-5, "head val={val}, expected 0.5 for Right");
    }

    #[test]
    fn test_cnn_grid_bounded() {
        let game = Game::new_with_seed(42);
        let tensor = encode_state_grid(&game, tch::Device::Cpu);
        let min_val = f64::try_from(tensor.min()).unwrap();
        let max_val = f64::try_from(tensor.max()).unwrap();
        assert!(min_val >= 0.0, "min={min_val}");
        assert!(max_val <= 1.0, "max={max_val}");
    }

    #[test]
    fn test_encode_game_state_dispatch() {
        let game = Game::new_with_seed(42);
        let fc = encode_game_state(&game, false, tch::Device::Cpu);
        assert_eq!(fc.size(), vec![1, STATE_SIZE]);
        let cnn = encode_game_state(&game, true, tch::Device::Cpu);
        assert_eq!(cnn.size(), vec![1, CNN_CHANNELS, BOARD_SIZE as i64, BOARD_SIZE as i64]);
    }
}
