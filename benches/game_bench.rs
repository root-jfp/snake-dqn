use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use snake_game::{Direction, Game};

fn bench_tick(c: &mut Criterion) {
    let mut group = c.benchmark_group("game_tick");

    group.bench_function("single_tick", |b| {
        let mut game = Game::new_with_seed(42);
        b.iter(|| {
            game.tick();
        });
    });

    group.bench_function("100_ticks", |b| {
        b.iter(|| {
            let mut game = Game::new_with_seed(42);
            for _ in 0..100 {
                if !game.tick() {
                    break;
                }
            }
        });
    });

    group.finish();
}

fn bench_full_game(c: &mut Criterion) {
    c.benchmark_group("full_game")
        .bench_function("until_game_over", |b| {
            b.iter(|| {
                let mut game = Game::new_with_seed(42);
                let mut ticks = 0;
                while game.tick() && ticks < 1000 {
                    ticks += 1;
                }
                black_box(ticks)
            });
        });
}

fn bench_episodes_per_second(c: &mut Criterion) {
    c.benchmark_group("throughput")
        .bench_function("10_games", |b| {
            b.iter(|| {
                for seed in 0..10 {
                    let mut game = Game::new_with_seed(seed);
                    let mut ticks = 0;
                    while game.tick() && ticks < 500 {
                        ticks += 1;
                    }
                }
            });
        });
}

fn bench_direction_changes(c: &mut Criterion) {
    c.benchmark_group("direction_changes")
        .bench_function("alternating_directions", |b| {
            let mut game = Game::new_with_seed(42);
            b.iter(|| {
                game.set_direction(Direction::Up);
                game.tick();
                game.set_direction(Direction::Right);
                game.tick();
                game.set_direction(Direction::Down);
                game.tick();
                game.set_direction(Direction::Left);
                game.tick();
            });
        });
}

criterion_group!(
    benches,
    bench_tick,
    bench_full_game,
    bench_episodes_per_second,
    bench_direction_changes
);
criterion_main!(benches);
