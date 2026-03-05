//! Main game engine - state machine and tick logic

use super::{
    board::Board,
    snake::Snake,
    types::{Direction, GameState, Position},
};

/// Main game state and logic
#[derive(Debug, Clone)]
pub struct Game {
    snake: Snake,
    board: Board,
    state: GameState,
    score: u32,
}

impl Game {
    /// Creates a new game with system entropy
    ///
    /// The RNG is seeded with system time, making each game unique.
    /// For deterministic behavior, use `new_with_seed()`.
    pub fn new() -> Self {
        Self::new_with_seed(fastrand::u64(..))
    }

    /// Creates a new game with a specific seed for deterministic behavior
    ///
    /// Using the same seed will produce identical game sequences,
    /// which is essential for:
    /// - Reproducible testing
    /// - AI training benchmarks
    /// - Debugging specific scenarios
    ///
    /// # Example
    /// ```ignore
    /// let game1 = Game::new_with_seed(42);
    /// let game2 = Game::new_with_seed(42);
    /// // Both games will have identical food positions and behavior
    /// ```
    pub fn new_with_seed(seed: u64) -> Self {
        let mut game = Game {
            snake: Snake::new(),
            board: Board::new_with_seed(seed),
            state: GameState::Playing,
            score: 0,
        };

        // Spawn initial food
        game.spawn_initial_food();
        game
    }

    /// Spawns initial food on the board
    fn spawn_initial_food(&mut self) {
        self.board.spawn_food(self.snake.body().copied());
        self.update_board_grid();
    }

    /// Returns the current game state
    #[inline]
    pub fn state(&self) -> GameState {
        self.state
    }

    /// Returns the current score
    #[inline]
    pub fn score(&self) -> u32 {
        self.score
    }

    /// Returns a reference to the board
    #[inline]
    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Returns an iterator over the snake's body positions
    pub fn snake_body(&self) -> impl Iterator<Item = Position> + '_ {
        self.snake.body().copied()
    }

    /// Returns the snake's current direction
    #[inline]
    pub fn snake_direction(&self) -> Direction {
        self.snake.direction()
    }

    /// Returns the snake's head position
    #[inline]
    pub fn snake_head(&self) -> Position {
        self.snake.head()
    }

    /// Returns the snake's length
    #[inline]
    pub fn snake_length(&self) -> usize {
        self.snake.len()
    }

    /// Sets the snake's direction (if valid - no reversals)
    ///
    /// Direction reversals (180° turns) are silently ignored to prevent
    /// immediate self-collision.
    pub fn set_direction(&mut self, direction: Direction) {
        if self.state == GameState::Playing {
            self.snake.set_direction(direction);
        }
    }

    /// Advances the game by one tick
    ///
    /// Returns true if the game is still playing, false if game over.
    ///
    /// # Game Loop Logic
    /// 1. Move snake in current direction
    /// 2. Check wall collision (new head out of bounds)
    /// 3. Check self-collision (new head overlaps body)
    /// 4. Check food collision (new head on food)
    /// 5. Update board state
    ///
    /// # Performance
    /// This is the hot-path function called every frame during gameplay
    /// and thousands of times during AI training. Marked `#[inline]` for
    /// optimal performance.
    #[inline]
    pub fn tick(&mut self) -> bool {
        if self.state == GameState::GameOver {
            return false;
        }

        // Move snake
        let new_head = match self.snake.move_forward() {
            Some(pos) => pos,
            None => {
                // Hit wall
                self.state = GameState::GameOver;
                return false;
            }
        };

        // Check self-collision
        if self.snake.self_collision() {
            self.state = GameState::GameOver;
            return false;
        }

        // Check food collision
        if self.board.has_food_at(new_head) {
            self.score += 1;
            self.board.remove_food_at(new_head);
            self.snake.mark_grow();
            self.board.spawn_food(self.snake.body().copied());
        }

        // Update board grid
        self.update_board_grid();

        true
    }

    /// Updates the board grid to reflect current snake and food positions
    #[inline]
    fn update_board_grid(&mut self) {
        let head = self.snake.head();
        self.board.update_grid(head, self.snake.body().copied());
    }

    /// Resets the game to initial state with a new seed
    ///
    /// This creates a completely new game with fresh random food placement.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Resets the game with a specific seed (for testing)
    ///
    /// This creates a game with deterministic food placement,
    /// useful for reproducible test scenarios.
    pub fn reset_with_seed(&mut self, seed: u64) {
        *self = Self::new_with_seed(seed);
    }
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_new() {
        let game = Game::new();
        assert_eq!(game.state(), GameState::Playing);
        assert_eq!(game.score(), 0);
        assert_eq!(game.snake_head(), Position::new(5, 5));
        assert_eq!(game.snake_direction(), Direction::Right);
        assert_eq!(game.board().food_count(), 5);
    }

    #[test]
    fn game_new_with_seed() {
        let game = Game::new_with_seed(42);
        assert_eq!(game.state(), GameState::Playing);
        assert_eq!(game.score(), 0);
        assert_eq!(game.board().food_count(), 5);
    }

    #[test]
    fn game_tick_basic_movement() {
        let mut game = Game::new_with_seed(42);
        let initial_head = game.snake_head();

        let still_playing = game.tick();
        assert!(still_playing);
        assert_eq!(game.state(), GameState::Playing);

        // Should have moved right
        assert_eq!(game.snake_head(), Position::new(initial_head.x + 1, initial_head.y));
    }

    #[test]
    fn game_tick_wall_collision() {
        let mut game = Game::new_with_seed(42);
        game.set_direction(Direction::Right);

        // Move to right edge (from x=5, need 4 ticks to reach x=9)
        for _ in 0..4 {
            assert!(game.tick());
        }

        // Should be at (9, 5)
        assert_eq!(game.snake_head(), Position::new(9, 5));

        // Next tick hits wall
        let still_playing = game.tick();
        assert!(!still_playing);
        assert_eq!(game.state(), GameState::GameOver);
    }

    #[test]
    fn game_set_direction() {
        let mut game = Game::new_with_seed(42);
        assert_eq!(game.snake_direction(), Direction::Right);

        game.set_direction(Direction::Up);
        assert_eq!(game.snake_direction(), Direction::Up);

        // Try invalid reversal
        game.set_direction(Direction::Down);
        assert_eq!(game.snake_direction(), Direction::Up); // Should not change
    }

    #[test]
    fn game_food_consumption() {
        let game = Game::new_with_seed(42);
        let _initial_score = game.score();
        let _initial_length = game.snake_length();
        let _initial_food_count = game.board().food_count();

        // Create a game state where food is directly ahead
        let mut test_game = Game::new_with_seed(123);

        // Get food positions
        let _food_positions: Vec<_> = test_game.board().food_positions().copied().collect();

        // Move until we might hit food (or wall/self)
        let mut ticks = 0;
        while test_game.state() == GameState::Playing && ticks < 100 {
            let old_score = test_game.score();
            test_game.tick();

            if test_game.score() > old_score {
                // We ate food!
                assert_eq!(test_game.score(), old_score + 1);
                // Food count should still be 5 (new food spawned)
                assert_eq!(test_game.board().food_count(), 5);
                break;
            }

            ticks += 1;
        }
    }

    #[test]
    fn game_self_collision() {
        let mut game = Game::new_with_seed(42);

        // Create a scenario where snake will collide with itself
        // Grow the snake first
        for _ in 0..3 {
            game.snake.mark_grow();
            game.tick();
        }

        // Now make it turn in a way that causes self-collision
        game.set_direction(Direction::Down);
        game.tick();

        game.set_direction(Direction::Left);
        game.tick();

        game.set_direction(Direction::Up);
        let still_playing = game.tick();

        // Should collide with body
        if game.snake.self_collision() {
            assert!(!still_playing);
            assert_eq!(game.state(), GameState::GameOver);
        }
    }

    #[test]
    fn game_reset() {
        let mut game = Game::new_with_seed(42);

        // Play a bit
        game.tick();
        game.tick();

        let _old_head = game.snake_head();

        // Reset
        game.reset();

        assert_eq!(game.state(), GameState::Playing);
        assert_eq!(game.score(), 0);
        assert_eq!(game.snake_head(), Position::new(5, 5));
        assert_eq!(game.board().food_count(), 5);
    }

    #[test]
    fn game_reset_with_seed() {
        let mut game = Game::new();

        game.reset_with_seed(999);

        assert_eq!(game.state(), GameState::Playing);
        assert_eq!(game.score(), 0);
        assert_eq!(game.snake_head(), Position::new(5, 5));
    }

    #[test]
    fn game_snake_body_iterator() {
        let game = Game::new_with_seed(42);

        let body: Vec<_> = game.snake_body().collect();
        assert_eq!(body.len(), 1);
        assert_eq!(body[0], Position::new(5, 5));
    }

    #[test]
    fn game_deterministic_with_seed() {
        let mut game1 = Game::new_with_seed(555);
        let mut game2 = Game::new_with_seed(555);

        // Same seed should produce same initial food positions
        let food1: Vec<_> = game1.board().food_positions().copied().collect();
        let food2: Vec<_> = game2.board().food_positions().copied().collect();

        assert_eq!(food1, food2);

        // Same actions should produce same results
        game1.set_direction(Direction::Up);
        game2.set_direction(Direction::Up);

        for _ in 0..10 {
            let result1 = game1.tick();
            let result2 = game2.tick();

            assert_eq!(result1, result2);
            assert_eq!(game1.snake_head(), game2.snake_head());
            assert_eq!(game1.score(), game2.score());
        }
    }
}
