//! Game board and food management

use super::types::{CellState, Position};

pub const BOARD_SIZE: usize = 10;
const NUM_FOOD: usize = 5;

/// Game board with 10x10 grid and food management
#[derive(Debug, Clone)]
pub struct Board {
    grid: [[CellState; BOARD_SIZE]; BOARD_SIZE],
    food_positions: Vec<Position>,
    rng: fastrand::Rng,
}

impl Board {
    /// Creates a new board with system entropy
    pub fn new() -> Self {
        Self::new_with_seed(fastrand::u64(..))
    }

    /// Creates a new board with a specific seed (for testing)
    ///
    /// Using the same seed will produce identical food spawning patterns,
    /// enabling deterministic testing and reproducible AI training runs.
    pub fn new_with_seed(seed: u64) -> Self {
        let grid = [[CellState::Empty; BOARD_SIZE]; BOARD_SIZE];
        let food_positions = Vec::with_capacity(NUM_FOOD);
        let rng = fastrand::Rng::with_seed(seed);

        Board {
            grid,
            food_positions,
            rng,
        }
    }

    /// Returns a reference to the grid
    #[inline]
    pub fn grid(&self) -> &[[CellState; BOARD_SIZE]; BOARD_SIZE] {
        &self.grid
    }

    /// Returns an iterator over food positions
    pub fn food_positions(&self) -> impl Iterator<Item = &Position> {
        self.food_positions.iter()
    }

    /// Returns the number of food items currently on the board
    #[inline]
    pub fn food_count(&self) -> usize {
        self.food_positions.len()
    }

    /// Gets the state of a cell at a position
    #[inline]
    pub fn get_cell(&self, pos: Position) -> CellState {
        self.grid[pos.y as usize][pos.x as usize]
    }

    /// Sets the state of a cell at a position
    #[inline]
    fn set_cell(&mut self, pos: Position, state: CellState) {
        self.grid[pos.y as usize][pos.x as usize] = state;
    }

    /// Clears the entire board to Empty
    pub fn clear(&mut self) {
        for row in &mut self.grid {
            for cell in row {
                *cell = CellState::Empty;
            }
        }
    }

    /// Checks if a position contains food
    #[inline]
    pub fn has_food_at(&self, pos: Position) -> bool {
        self.food_positions.contains(&pos)
    }

    /// Removes food at a position, returns true if food was removed
    pub fn remove_food_at(&mut self, pos: Position) -> bool {
        if let Some(index) = self.food_positions.iter().position(|&p| p == pos) {
            self.food_positions.swap_remove(index);
            self.set_cell(pos, CellState::Empty);
            true
        } else {
            false
        }
    }

    /// Spawns food on random empty cells until there are NUM_FOOD items
    ///
    /// Takes an iterator of occupied positions (snake body) to avoid spawning on the snake.
    ///
    /// # Edge Case: Full Board
    /// If the board is completely full (no empty cells), this function will continue attempting
    /// to find an empty cell. In normal gameplay, this is impossible since:
    /// - Max snake length is 95 (10×10 - 5 food = 95)
    /// - There are always 5 food items
    /// - This leaves at minimum 0 empty cells only when snake fills entire board
    ///
    /// The game should end before reaching this state through normal collision detection.
    pub fn spawn_food<I>(&mut self, occupied_positions: I)
    where
        I: Iterator<Item = Position>,
    {
        // Collect occupied positions into a temporary vec for checking
        let occupied: Vec<Position> = occupied_positions.collect();

        while self.food_positions.len() < NUM_FOOD {
            let pos = self.random_empty_position(&occupied);
            if let Some(pos) = pos {
                self.food_positions.push(pos);
                self.set_cell(pos, CellState::Food);
            } else {
                // No empty cells available (board full) - should never happen in normal play
                break;
            }
        }
    }

    /// Finds a random empty position on the board
    ///
    /// Returns None if the board is full (no empty cells available).
    fn random_empty_position(&mut self, occupied_positions: &[Position]) -> Option<Position> {
        let mut attempts = 0;
        let max_attempts = BOARD_SIZE * BOARD_SIZE * 2; // Prevent infinite loop

        while attempts < max_attempts {
            let x = self.rng.u8(0..BOARD_SIZE as u8);
            let y = self.rng.u8(0..BOARD_SIZE as u8);
            let pos = Position::new(x, y);

            // Check if position is empty
            if self.get_cell(pos) == CellState::Empty
                && !occupied_positions.contains(&pos)
                && !self.food_positions.contains(&pos)
            {
                return Some(pos);
            }

            attempts += 1;
        }

        // Fallback: exhaustive search for empty cell
        for y in 0..BOARD_SIZE {
            for x in 0..BOARD_SIZE {
                let pos = Position::new(x as u8, y as u8);
                if self.get_cell(pos) == CellState::Empty
                    && !occupied_positions.contains(&pos)
                    && !self.food_positions.contains(&pos)
                {
                    return Some(pos);
                }
            }
        }

        None
    }

    /// Updates the grid to reflect current game state
    ///
    /// Marks snake positions and food positions on the grid.
    /// Call this after each game state change to keep the grid in sync.
    pub fn update_grid<I>(&mut self, _snake_head: Position, snake_body: I)
    where
        I: Iterator<Item = Position>,
    {
        // Clear previous state
        self.clear();

        // Mark food (collect first to avoid borrow checker issues)
        let food_positions = self.food_positions.clone();
        for pos in food_positions {
            self.set_cell(pos, CellState::Food);
        }

        // Mark snake body
        for (i, pos) in snake_body.enumerate() {
            if i == 0 {
                self.set_cell(pos, CellState::SnakeHead);
            } else {
                self.set_cell(pos, CellState::SnakeBody);
            }
        }
    }
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_new() {
        let board = Board::new();
        assert_eq!(board.food_count(), 0);

        // Check all cells are empty
        for y in 0..BOARD_SIZE {
            for x in 0..BOARD_SIZE {
                let pos = Position::new(x as u8, y as u8);
                assert_eq!(board.get_cell(pos), CellState::Empty);
            }
        }
    }

    #[test]
    fn board_new_with_seed() {
        let board1 = Board::new_with_seed(12345);
        let board2 = Board::new_with_seed(12345);

        // Boards with same seed should behave identically
        assert_eq!(board1.food_count(), board2.food_count());
    }

    #[test]
    fn board_spawn_food() {
        let mut board = Board::new_with_seed(42);
        let occupied = [Position::new(5, 5)];

        board.spawn_food(occupied.iter().copied());

        assert_eq!(board.food_count(), NUM_FOOD);

        // All food positions should be marked on the grid
        for &pos in board.food_positions() {
            assert_eq!(board.get_cell(pos), CellState::Food);
            assert_ne!(pos, Position::new(5, 5)); // Should not spawn on occupied position
        }
    }

    #[test]
    fn board_has_food_at() {
        let mut board = Board::new_with_seed(42);
        let occupied = [Position::new(5, 5)];

        board.spawn_food(occupied.iter().copied());

        let food_pos = *board.food_positions().next().unwrap();
        assert!(board.has_food_at(food_pos));
        assert!(!board.has_food_at(Position::new(0, 0)));
    }

    #[test]
    fn board_remove_food_at() {
        let mut board = Board::new_with_seed(42);
        let occupied = [Position::new(5, 5)];

        board.spawn_food(occupied.iter().copied());

        let food_pos = *board.food_positions().next().unwrap();
        assert_eq!(board.food_count(), NUM_FOOD);

        let removed = board.remove_food_at(food_pos);
        assert!(removed);
        assert_eq!(board.food_count(), NUM_FOOD - 1);
        assert_eq!(board.get_cell(food_pos), CellState::Empty);
        assert!(!board.has_food_at(food_pos));
    }

    #[test]
    fn board_update_grid() {
        let mut board = Board::new_with_seed(42);

        let snake_head = Position::new(5, 5);
        let snake_body = [
            Position::new(5, 5),
            Position::new(4, 5),
            Position::new(3, 5),
        ];

        board.spawn_food(snake_body.iter().copied());
        board.update_grid(snake_head, snake_body.iter().copied());

        // Check snake positions
        assert_eq!(board.get_cell(Position::new(5, 5)), CellState::SnakeHead);
        assert_eq!(board.get_cell(Position::new(4, 5)), CellState::SnakeBody);
        assert_eq!(board.get_cell(Position::new(3, 5)), CellState::SnakeBody);

        // Check food is still marked
        assert_eq!(board.food_count(), NUM_FOOD);
        for &pos in board.food_positions() {
            assert_eq!(board.get_cell(pos), CellState::Food);
        }
    }

    #[test]
    fn board_clear() {
        let mut board = Board::new_with_seed(42);
        board.spawn_food(std::iter::empty());

        board.clear();

        for y in 0..BOARD_SIZE {
            for x in 0..BOARD_SIZE {
                let pos = Position::new(x as u8, y as u8);
                assert_eq!(board.get_cell(pos), CellState::Empty);
            }
        }
    }

    #[test]
    fn board_deterministic_with_seed() {
        let mut board1 = Board::new_with_seed(999);
        let mut board2 = Board::new_with_seed(999);

        let occupied = [Position::new(5, 5)];

        board1.spawn_food(occupied.iter().copied());
        board2.spawn_food(occupied.iter().copied());

        // Same seed should produce same food positions
        let food1: Vec<_> = board1.food_positions().copied().collect();
        let food2: Vec<_> = board2.food_positions().copied().collect();

        assert_eq!(food1.len(), food2.len());
        for i in 0..food1.len() {
            assert_eq!(food1[i], food2[i]);
        }
    }
}
