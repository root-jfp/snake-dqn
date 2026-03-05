//! Binary sum tree for Prioritized Experience Replay
//!
//! A complete binary tree where leaves store priorities and internal nodes
//! store the sum of their children. Supports O(log n) add, update, and
//! proportional sampling via prefix-sum lookup.

/// Binary sum tree for efficient proportional sampling.
pub struct SumTree {
    capacity: usize,
    tree: Vec<f64>,
    data_pointer: usize,
    count: usize,
}

impl SumTree {
    /// Create a new SumTree with the given leaf capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            tree: vec![0.0; 2 * capacity - 1],
            data_pointer: 0,
            count: 0,
        }
    }

    /// Total priority (root node value).
    pub fn total(&self) -> f64 {
        self.tree[0]
    }

    /// Minimum leaf priority among occupied leaves.
    pub fn min_leaf(&self) -> f64 {
        let leaf_start = self.capacity - 1;
        let n = self.count.min(self.capacity);
        if n == 0 {
            return 0.0;
        }
        self.tree[leaf_start..leaf_start + n]
            .iter()
            .copied()
            .fold(f64::MAX, f64::min)
    }

    /// Add a new priority, returning the data index (0..capacity).
    ///
    /// Wraps around when capacity is exceeded.
    pub fn add(&mut self, priority: f64) -> usize {
        let data_idx = self.data_pointer;
        let tree_idx = data_idx + self.capacity - 1;

        self.tree[tree_idx] = priority;
        self.propagate_up(tree_idx);

        self.data_pointer = (self.data_pointer + 1) % self.capacity;
        if self.count < self.capacity {
            self.count += 1;
        }

        data_idx
    }

    /// Update priority for an existing data index.
    pub fn update(&mut self, data_idx: usize, priority: f64) {
        let tree_idx = data_idx + self.capacity - 1;
        self.tree[tree_idx] = priority;
        self.propagate_up(tree_idx);
    }

    /// Sample a leaf by prefix-sum lookup.
    ///
    /// Given a random value in [0, total()), returns (data_idx, priority).
    pub fn sample(&self, value: f64) -> (usize, f64) {
        let mut idx = 0; // root
        let mut val = value;

        loop {
            let left = 2 * idx + 1;
            let right = 2 * idx + 2;

            if left >= self.tree.len() {
                break;
            }

            if val <= self.tree[left] {
                idx = left;
            } else {
                val -= self.tree[left];
                idx = right;
            }
        }

        let data_idx = idx - (self.capacity - 1);
        (data_idx, self.tree[idx])
    }

    /// Number of items stored.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the tree is empty.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn propagate_up(&mut self, mut idx: usize) {
        while idx > 0 {
            idx = (idx - 1) / 2;
            let left = 2 * idx + 1;
            let right = 2 * idx + 2;
            self.tree[idx] = self.tree[left]
                + if right < self.tree.len() { self.tree[right] } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_and_total() {
        let mut tree = SumTree::new(4);
        tree.add(1.0);
        tree.add(2.0);
        tree.add(3.0);
        assert!((tree.total() - 6.0).abs() < 1e-10);
        assert_eq!(tree.len(), 3);
    }

    #[test]
    fn test_update() {
        let mut tree = SumTree::new(4);
        tree.add(1.0);
        tree.add(2.0);
        assert!((tree.total() - 3.0).abs() < 1e-10);

        tree.update(0, 5.0);
        assert!((tree.total() - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_sample_proportional() {
        let mut tree = SumTree::new(4);
        tree.add(1.0);
        tree.add(3.0);

        let mut counts = [0usize; 2];
        let n = 10_000;
        for i in 0..n {
            let val = (i as f64 / n as f64) * tree.total();
            let (idx, _) = tree.sample(val);
            counts[idx] += 1;
        }

        // Item 1 has 3x the priority of item 0
        let ratio = counts[1] as f64 / counts[0] as f64;
        assert!(
            (ratio - 3.0).abs() < 0.5,
            "Expected ~3:1 ratio, got {:.2}:1",
            ratio
        );
    }

    #[test]
    fn test_capacity_wraparound() {
        let mut tree = SumTree::new(4);
        for i in 0..8 {
            tree.add((i + 1) as f64);
        }
        // Should have 4 items (capacity), oldest overwritten
        assert_eq!(tree.len(), 4);
        // Last 4 added: 5, 6, 7, 8 → total = 26
        assert!((tree.total() - 26.0).abs() < 1e-10);
    }

    #[test]
    fn test_min_leaf() {
        let mut tree = SumTree::new(4);
        tree.add(3.0);
        tree.add(1.0);
        tree.add(5.0);
        assert!((tree.min_leaf() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_empty() {
        let tree = SumTree::new(4);
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
        assert!((tree.total() - 0.0).abs() < 1e-10);
        assert!((tree.min_leaf() - 0.0).abs() < 1e-10);
    }
}
