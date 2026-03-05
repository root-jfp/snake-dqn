//! Core game types and enums

use super::board::BOARD_SIZE;

/// Position on the 10x10 grid (0-indexed)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Position {
    pub x: u8,
    pub y: u8,
}

impl Position {
    /// Creates a new Position
    ///
    /// # Panics
    /// Panics if x or y >= BOARD_SIZE
    #[inline]
    pub fn new(x: u8, y: u8) -> Self {
        assert!((x as usize) < BOARD_SIZE, "x coordinate must be < {}, got {}", BOARD_SIZE, x);
        assert!((y as usize) < BOARD_SIZE, "y coordinate must be < {}, got {}", BOARD_SIZE, y);
        Position { x, y }
    }

    /// Checks if position is within board bounds (0 to BOARD_SIZE-1 inclusive)
    #[inline]
    pub fn is_valid(&self) -> bool {
        (self.x as usize) < BOARD_SIZE && (self.y as usize) < BOARD_SIZE
    }

    /// Returns position after moving in given direction
    ///
    /// Returns None if move would go out of bounds
    #[inline]
    pub fn move_in_direction(&self, direction: Direction) -> Option<Position> {
        let max_coord = BOARD_SIZE as u8 - 1;
        match direction {
            Direction::Up => {
                if self.y > 0 {
                    Some(Position::new(self.x, self.y - 1))
                } else {
                    None
                }
            }
            Direction::Down => {
                if self.y < max_coord {
                    Some(Position::new(self.x, self.y + 1))
                } else {
                    None
                }
            }
            Direction::Left => {
                if self.x > 0 {
                    Some(Position::new(self.x - 1, self.y))
                } else {
                    None
                }
            }
            Direction::Right => {
                if self.x < max_coord {
                    Some(Position::new(self.x + 1, self.y))
                } else {
                    None
                }
            }
        }
    }
}

/// Movement direction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

impl Direction {
    /// Returns the opposite direction
    #[inline]
    pub fn opposite(&self) -> Direction {
        match self {
            Direction::Up => Direction::Down,
            Direction::Down => Direction::Up,
            Direction::Left => Direction::Right,
            Direction::Right => Direction::Left,
        }
    }

    /// Check if a direction change is valid (not a reversal)
    ///
    /// Returns false if the new direction is opposite to the current direction,
    /// preventing the snake from reversing into itself.
    #[inline]
    pub fn is_valid_change(&self, new_direction: Direction) -> bool {
        *self != new_direction.opposite()
    }
}

/// State of a cell on the board
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellState {
    Empty,
    SnakeHead,
    SnakeBody,
    Food,
}

/// Overall game state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameState {
    Playing,
    GameOver,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_new_valid() {
        let pos = Position::new(7, 7);
        assert_eq!(pos.x, 7);
        assert_eq!(pos.y, 7);
    }

    #[test]
    #[should_panic(expected = "x coordinate must be < 10")]
    fn position_new_invalid_x() {
        Position::new(10, 0);
    }

    #[test]
    #[should_panic(expected = "y coordinate must be < 10")]
    fn position_new_invalid_y() {
        Position::new(0, 10);
    }

    #[test]
    fn position_is_valid() {
        assert!(Position::new(0, 0).is_valid());
        assert!(Position::new(9, 9).is_valid());
        assert!(Position::new(5, 5).is_valid());
    }

    #[test]
    fn position_move_in_direction() {
        let pos = Position::new(7, 7);

        assert_eq!(pos.move_in_direction(Direction::Up), Some(Position::new(7, 6)));
        assert_eq!(pos.move_in_direction(Direction::Down), Some(Position::new(7, 8)));
        assert_eq!(pos.move_in_direction(Direction::Left), Some(Position::new(6, 7)));
        assert_eq!(pos.move_in_direction(Direction::Right), Some(Position::new(8, 7)));
    }

    #[test]
    fn position_move_out_of_bounds() {
        let top_left = Position::new(0, 0);
        let bottom_right = Position::new(9, 9);

        assert_eq!(top_left.move_in_direction(Direction::Up), None);
        assert_eq!(top_left.move_in_direction(Direction::Left), None);
        assert_eq!(bottom_right.move_in_direction(Direction::Down), None);
        assert_eq!(bottom_right.move_in_direction(Direction::Right), None);
    }

    #[test]
    fn direction_opposite() {
        assert_eq!(Direction::Up.opposite(), Direction::Down);
        assert_eq!(Direction::Down.opposite(), Direction::Up);
        assert_eq!(Direction::Left.opposite(), Direction::Right);
        assert_eq!(Direction::Right.opposite(), Direction::Left);
    }

    #[test]
    fn direction_is_valid_change() {
        assert!(Direction::Up.is_valid_change(Direction::Left));
        assert!(Direction::Up.is_valid_change(Direction::Right));
        assert!(Direction::Up.is_valid_change(Direction::Up));
        assert!(!Direction::Up.is_valid_change(Direction::Down));

        assert!(Direction::Right.is_valid_change(Direction::Up));
        assert!(Direction::Right.is_valid_change(Direction::Down));
        assert!(Direction::Right.is_valid_change(Direction::Right));
        assert!(!Direction::Right.is_valid_change(Direction::Left));
    }
}
