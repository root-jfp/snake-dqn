//! Snake entity and behavior

use std::collections::VecDeque;
use super::types::{Direction, Position};

/// Snake entity with VecDeque-based body for O(1) operations
#[derive(Debug, Clone)]
pub struct Snake {
    body: VecDeque<Position>,
    direction: Direction,
    grow_next: bool,
}

impl Snake {
    /// Creates a new snake at the starting position
    ///
    /// Snake starts at center (5,5), length 1, facing RIGHT
    pub fn new() -> Self {
        let mut body = VecDeque::new();
        body.push_back(Position::new(5, 5));

        Snake {
            body,
            direction: Direction::Right,
            grow_next: false,
        }
    }

    /// Returns the current direction
    #[inline]
    pub fn direction(&self) -> Direction {
        self.direction
    }

    /// Returns the head position
    #[inline]
    pub fn head(&self) -> Position {
        *self.body.front().expect("Snake body should never be empty")
    }

    /// Returns an iterator over the snake's body positions (head to tail)
    pub fn body(&self) -> impl Iterator<Item = &Position> {
        self.body.iter()
    }

    /// Returns the current length of the snake
    #[inline]
    pub fn len(&self) -> usize {
        self.body.len()
    }

    /// Checks if the snake is empty (should never happen in normal gameplay)
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }

    /// Sets the direction if it's a valid change (not a reversal)
    ///
    /// Direction reversals (180° turns) are silently ignored to prevent
    /// the snake from immediately colliding with itself.
    ///
    /// # Example
    /// ```ignore
    /// let mut snake = Snake::new(); // facing RIGHT
    /// snake.set_direction(Direction::Left); // Ignored - would reverse
    /// assert_eq!(snake.direction(), Direction::Right); // Still facing RIGHT
    /// ```
    pub fn set_direction(&mut self, new_direction: Direction) {
        if self.direction.is_valid_change(new_direction) {
            self.direction = new_direction;
        }
    }

    /// Marks the snake to grow on the next move
    ///
    /// This is typically called when the snake eats food. The growth
    /// takes effect on the next call to `move_forward()`.
    pub fn mark_grow(&mut self) {
        self.grow_next = true;
    }

    /// Moves the snake one step in its current direction
    ///
    /// Returns the new head position, or None if it would be out of bounds.
    ///
    /// # Behavior
    /// - Adds a new head segment in the current direction
    /// - Removes the tail segment UNLESS `grow_next` is true
    /// - Resets `grow_next` flag after growing
    ///
    /// # Returns
    /// - `Some(Position)` - New head position after successful move
    /// - `None` - Move would go out of bounds (wall collision)
    ///
    /// # Example
    /// ```ignore
    /// let mut snake = Snake::new(); // at (7,7), length 1
    /// let new_pos = snake.move_forward(); // moves to (8,7)
    /// assert_eq!(new_pos, Some(Position::new(8, 7)));
    /// assert_eq!(snake.len(), 1); // tail removed, still length 1
    /// ```
    #[inline]
    pub fn move_forward(&mut self) -> Option<Position> {
        let current_head = self.head();
        let new_head = current_head.move_in_direction(self.direction)?;

        // Add new head
        self.body.push_front(new_head);

        // Remove tail unless growing
        if self.grow_next {
            self.grow_next = false;
        } else {
            self.body.pop_back();
        }

        Some(new_head)
    }

    /// Checks if a position collides with the snake's body (excluding head)
    ///
    /// Used to detect food spawning on snake body and self-collision detection.
    #[inline]
    pub fn collides_with_body(&self, pos: Position) -> bool {
        self.body.iter().skip(1).any(|&p| p == pos)
    }

    /// Checks if the snake's head collides with its body
    ///
    /// Returns true if the head position overlaps with any body segment.
    /// This indicates a self-collision and game over condition.
    #[inline]
    pub fn self_collision(&self) -> bool {
        let head = self.head();
        self.collides_with_body(head)
    }
}

impl Default for Snake {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snake_new() {
        let snake = Snake::new();
        assert_eq!(snake.head(), Position::new(5, 5));
        assert_eq!(snake.direction(), Direction::Right);
        assert_eq!(snake.len(), 1);
    }

    #[test]
    fn snake_set_direction_valid() {
        let mut snake = Snake::new();
        assert_eq!(snake.direction(), Direction::Right);

        snake.set_direction(Direction::Up);
        assert_eq!(snake.direction(), Direction::Up);

        snake.set_direction(Direction::Right);
        assert_eq!(snake.direction(), Direction::Right);
    }

    #[test]
    fn snake_set_direction_invalid_reversal() {
        let mut snake = Snake::new();
        assert_eq!(snake.direction(), Direction::Right);

        // Try to reverse - should be ignored
        snake.set_direction(Direction::Left);
        assert_eq!(snake.direction(), Direction::Right);
    }

    #[test]
    fn snake_move_forward() {
        let mut snake = Snake::new();
        // Starts at (5, 5) facing right

        let new_head = snake.move_forward();
        assert_eq!(new_head, Some(Position::new(6, 5)));
        assert_eq!(snake.head(), Position::new(6, 5));
        assert_eq!(snake.len(), 1); // Still length 1 (tail removed)
    }

    #[test]
    fn snake_move_forward_and_grow() {
        let mut snake = Snake::new();
        snake.mark_grow();

        let new_head = snake.move_forward();
        assert_eq!(new_head, Some(Position::new(6, 5)));
        assert_eq!(snake.len(), 2); // Grew to length 2
    }

    #[test]
    fn snake_move_out_of_bounds() {
        let mut snake = Snake::new();
        snake.set_direction(Direction::Up);

        // Move to top edge
        for _ in 0..5 {
            assert!(snake.move_forward().is_some());
        }

        // Should be at (5, 0) now
        assert_eq!(snake.head(), Position::new(5, 0));

        // Try to move up out of bounds
        let result = snake.move_forward();
        assert_eq!(result, None);
    }

    #[test]
    fn snake_collides_with_body() {
        let mut snake = Snake::new();
        snake.mark_grow();
        snake.move_forward(); // (6, 5) and (5, 5)
        snake.mark_grow();
        snake.move_forward(); // (7, 5), (6, 5), (5, 5)

        assert!(snake.collides_with_body(Position::new(6, 5)));
        assert!(snake.collides_with_body(Position::new(5, 5)));
        assert!(!snake.collides_with_body(Position::new(7, 5))); // Head doesn't count
        assert!(!snake.collides_with_body(Position::new(4, 5))); // Empty cell
    }

    #[test]
    fn snake_self_collision() {
        let mut snake = Snake::new();

        // Create a snake that will collide with itself
        // Move right and grow
        snake.mark_grow();
        snake.move_forward(); // (8, 7), (7, 7)

        snake.mark_grow();
        snake.move_forward(); // (9, 7), (8, 7), (7, 7)

        // Turn down
        snake.set_direction(Direction::Down);
        snake.mark_grow();
        snake.move_forward(); // (9, 8), (9, 7), (8, 7), (7, 7)

        // Turn left
        snake.set_direction(Direction::Left);
        snake.mark_grow();
        snake.move_forward(); // (8, 8), (9, 8), (9, 7), (8, 7), (7, 7)

        // Turn up - head at (8, 7) which is in body
        snake.set_direction(Direction::Up);
        snake.move_forward(); // (8, 7) is now head, but also in body

        assert!(snake.self_collision());
    }

    #[test]
    fn snake_body_iterator() {
        let mut snake = Snake::new();
        snake.mark_grow();
        snake.move_forward();
        snake.mark_grow();
        snake.move_forward();

        let positions: Vec<_> = snake.body().copied().collect();
        assert_eq!(positions.len(), 3);
        assert_eq!(positions[0], Position::new(7, 5)); // Head
        assert_eq!(positions[1], Position::new(6, 5));
        assert_eq!(positions[2], Position::new(5, 5));
    }
}
