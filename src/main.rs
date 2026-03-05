//! Snake Game Entry Point
//!
//! CLI interface for the Snake game.

use snake_game::Game;
use std::env;

#[cfg(feature = "ai")]
use std::path::PathBuf;


fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        #[cfg(feature = "ai")]
        "train" => train_command(&args[2..]),
        #[cfg(feature = "ai")]
        "watch" => watch_command(&args[2..]),
        #[cfg(feature = "ai")]
        "benchmark" => benchmark_command(&args[2..]),
        "demo" => demo_command(),
        "help" | "--help" | "-h" => print_usage(),
        _ => {
            eprintln!("Error: Unknown command '{}'", args[1]);
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!("Snake Game - AI Training CLI");
    println!();
    println!("USAGE:");
    println!("    snake_game <COMMAND> [OPTIONS]");
    println!();
    println!("COMMANDS:");
    println!("    demo                    Run a simple game demo");
    #[cfg(feature = "ai")]
    {
        println!("    train                   Train the AI agent");
        println!("    watch                   Watch a trained agent play (terminal UI)");
        println!("    benchmark               Benchmark training performance");
    }
    println!("    help                    Print this help message");
    println!();
    #[cfg(feature = "ai")]
    {
        println!("TRAIN OPTIONS:");
        println!("    --episodes <N>          Number of episodes to train (default: 1000)");
        println!("    --checkpoint-dir <PATH> Directory for checkpoints (default: ./checkpoints)");
        println!("    --dueling               Enable Dueling DQN architecture");
        println!("    --per                   Enable Prioritized Experience Replay");
        println!("    --noisy                 Enable Noisy Networks (replaces epsilon-greedy)");
        println!("    --cnn                   Enable CNN spatial grid observation");
        println!("    --resume                Resume training from latest checkpoint");
        println!();
        println!("WATCH OPTIONS:");
        println!("    --checkpoint-dir <PATH> Directory with trained model (default: ./checkpoints)");
        println!("    --episodes <N>          Number of episodes to watch (default: 10)");
        println!();
        println!("EXAMPLES:");
        println!("    # Train for 2000 episodes");
        println!("    cargo run --release --features ai -- train --episodes 2000");
        println!();
        println!("    # Watch trained agent with terminal UI");
        println!("    cargo run --release --features ai -- watch");
    }
}

fn demo_command() {
    println!("Snake Game - Demo Mode");
    println!();

    let mut game = Game::new_with_seed(42);
    println!("Initial state:");
    println!("  Score: {}", game.score());
    println!("  Snake head: {:?}", game.snake_head());
    println!("  Snake length: {}", game.snake_length());
    println!("  Food count: {}", game.board().food_count());
    println!();

    println!("Running 5 ticks...");
    for i in 1..=5 {
        if game.tick() {
            println!("  Tick {}: head at {:?}, score: {}", i, game.snake_head(), game.score());
        } else {
            println!("  Tick {}: Game Over!", i);
            break;
        }
    }
}

#[cfg(feature = "ai")]
fn train_command(args: &[String]) {
    use snake_game::ai::{DQNAgent, Trainer, TrainingConfig};

    env_logger::init();

    let mut episodes = 1000;
    let mut checkpoint_dir = PathBuf::from("./checkpoints");
    let mut dueling = false;
    let mut per = false;
    let mut noisy = false;
    let mut cnn = false;
    let mut resume = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--episodes" => {
                if i + 1 < args.len() {
                    episodes = args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Error: Invalid episode count");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("Error: --episodes requires a value");
                    std::process::exit(1);
                }
            }
            "--checkpoint-dir" => {
                if i + 1 < args.len() {
                    checkpoint_dir = PathBuf::from(&args[i + 1]);
                    i += 2;
                } else {
                    eprintln!("Error: --checkpoint-dir requires a value");
                    std::process::exit(1);
                }
            }
            "--dueling" => { dueling = true; i += 1; }
            "--per" => { per = true; i += 1; }
            "--noisy" => { noisy = true; i += 1; }
            "--cnn" => { cnn = true; i += 1; }
            "--resume" => { resume = true; i += 1; }
            _ => {
                eprintln!("Error: Unknown option '{}'", args[i]);
                std::process::exit(1);
            }
        }
    }

    println!("Training Configuration:");
    let config = TrainingConfig {
        dueling,
        prioritized_replay: per,
        noisy_nets: noisy,
        use_cnn: cnn,
        ..TrainingConfig::default()
    };
    println!("  Episodes: {}", episodes);
    println!("  Hidden layers: {} -> {}", config.hidden_size_1, config.hidden_size_2);
    println!("  Learning rate: {}", config.learning_rate);
    println!("  Gamma: {}", config.gamma);
    println!("  Epsilon: {} -> {} (decay {})", config.epsilon_start, config.epsilon_end, config.epsilon_decay);
    println!("  Buffer: {} (min {})", config.buffer_capacity, config.min_replay_size);
    println!("  Batch size: {}", config.batch_size);
    println!("  Target update: every {} steps", config.target_update_freq);
    println!("  Dueling: {}", config.dueling);
    println!("  PER: {}", config.prioritized_replay);
    println!("  Noisy nets: {}", config.noisy_nets);
    println!("  CNN: {}", config.use_cnn);
    println!("  Checkpoint dir: {:?}", checkpoint_dir);
    println!("  Resume: {}", resume);
    println!();

    let mut trainer = if resume {
        let latest = find_latest_checkpoint(&checkpoint_dir);
        match latest {
            Some(cp) => {
                println!("Resuming from checkpoint: {:?}", cp);
                match Trainer::load_checkpoint(&cp) {
                    Ok(t) => {
                        println!("  Loaded successfully (epsilon={:.4})", t.epsilon());
                        t
                    }
                    Err(e) => {
                        eprintln!("Error loading checkpoint: {}", e);
                        std::process::exit(1);
                    }
                }
            }
            None => {
                eprintln!("Error: No checkpoint found in {:?} to resume from", checkpoint_dir);
                std::process::exit(1);
            }
        }
    } else {
        let agent = DQNAgent::new(config);
        Trainer::new(agent)
    };

    let checkpoint_freq = (episodes / 10).max(100);

    if let Err(e) = trainer.train(episodes, checkpoint_freq, &checkpoint_dir) {
        eprintln!("Training error: {}", e);
        std::process::exit(1);
    }

    println!("Training complete!");
}

#[cfg(feature = "ai")]
fn watch_command(args: &[String]) {
    use crossterm::{
        cursor,
        event::{self, Event, KeyCode, KeyEvent},
        execute, queue,
        style::{Color, Print, ResetColor, SetForegroundColor},
        terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
    };
    use snake_game::ai::{agent::DQNAgent, observation::{encode_state, encode_game_state}, types::*};
    use std::io::{self, Write};
    use std::time::{Duration, Instant};

    env_logger::init();

    let mut checkpoint_dir = PathBuf::from("./checkpoints");
    let mut num_episodes: usize = 10;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint-dir" => {
                if i + 1 < args.len() {
                    checkpoint_dir = PathBuf::from(&args[i + 1]);
                    i += 2;
                } else {
                    eprintln!("Error: --checkpoint-dir requires a value");
                    std::process::exit(1);
                }
            }
            "--episodes" => {
                if i + 1 < args.len() {
                    num_episodes = args[i + 1].parse().unwrap_or_else(|_| {
                        eprintln!("Error: Invalid episode count");
                        std::process::exit(1);
                    });
                    i += 2;
                } else {
                    eprintln!("Error: --episodes requires a value");
                    std::process::exit(1);
                }
            }
            _ => {
                eprintln!("Error: Unknown option '{}'", args[i]);
                std::process::exit(1);
            }
        }
    }

    // Find latest checkpoint
    let latest_checkpoint = find_latest_checkpoint(&checkpoint_dir);
    if latest_checkpoint.is_none() {
        eprintln!("Error: No checkpoint found in {:?}", checkpoint_dir);
        eprintln!("Train a model first with: cargo run --release --features ai -- train");
        std::process::exit(1);
    }

    let checkpoint_path = latest_checkpoint.unwrap();
    eprintln!("Loading model from: {:?}", checkpoint_path);

    let mut agent = match DQNAgent::load(&checkpoint_path) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error loading checkpoint: {}", e);
            std::process::exit(1);
        }
    };

    // Setup terminal
    terminal::enable_raw_mode().expect("Failed to enable raw mode");
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, cursor::Hide).expect("Failed to setup terminal");

    let mut frame_delay = Duration::from_millis(150);
    let mut episode = 0;
    let mut quit = false;

    while episode < num_episodes && !quit {
        episode += 1;
        let mut game = Game::new();
        let mut step = 0;
        let max_steps = 2000;

        let use_cnn = agent.config().use_cnn;
        while game.state() == snake_game::GameState::Playing && step < max_steps && !quit {
            // Encode state for model (CNN grid or FC ray-cast)
            let state = encode_game_state(&game, use_cnn, agent.device());
            // Always compute ray-cast features for display panel
            let state_arr = encode_state(&game);

            // Select greedy action
            let (action_idx, q_values) = agent.select_action(&state, 0.0);
            let action = Action::from_index(action_idx);
            let current_dir = game.snake_direction();
            let new_dir = action.to_direction(current_dir);

            // Take action
            game.set_direction(new_dir);
            game.tick();
            step += 1;

            // Render frame
            let _ = render_frame(
                &mut stdout, &game, episode, num_episodes, step,
                &q_values, action_idx, &state_arr, current_dir, frame_delay,
            );

            // Handle input (non-blocking)
            let deadline = Instant::now() + frame_delay;
            while Instant::now() < deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if event::poll(remaining.min(Duration::from_millis(10))).unwrap_or(false) {
                    if let Ok(Event::Key(KeyEvent { code, .. })) = event::read() {
                        match code {
                            KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc => {
                                quit = true;
                                break;
                            }
                            KeyCode::Char('+') | KeyCode::Char('=') => {
                                let ms = frame_delay.as_millis().saturating_sub(25).max(25);
                                frame_delay = Duration::from_millis(ms as u64);
                            }
                            KeyCode::Char('-') | KeyCode::Char('_') => {
                                let ms = (frame_delay.as_millis() + 25).min(500);
                                frame_delay = Duration::from_millis(ms as u64);
                            }
                            _ => {}
                        }
                    }
                } else {
                    break;
                }
            }
        }

        if !quit {
            // Show episode end summary
            let _ = queue!(
                stdout,
                cursor::MoveTo(0, 26),
                SetForegroundColor(Color::Yellow),
                Print(format!(
                    " Episode {} ended: Score={}, Steps={}, Reason={}        ",
                    episode, game.score(), step,
                    if game.state() == snake_game::GameState::GameOver { "Death" }
                    else if step >= max_steps { "MaxSteps" }
                    else { "Loop" }
                )),
                ResetColor,
            );
            let _ = stdout.flush();
            std::thread::sleep(Duration::from_secs(2));
        }
    }

    // Cleanup terminal
    let _ = execute!(stdout, cursor::Show, LeaveAlternateScreen);
    let _ = terminal::disable_raw_mode();
}

#[cfg(feature = "ai")]
#[allow(clippy::too_many_arguments)]
fn render_frame(
    stdout: &mut impl std::io::Write,
    game: &Game,
    episode: usize,
    total_episodes: usize,
    step: usize,
    q_values: &[f32; 3],
    action_idx: i64,
    features: &[f32; 28],
    heading: snake_game::Direction,
    frame_delay: std::time::Duration,
) -> std::io::Result<()> {
    use crossterm::{
        cursor, queue,
        style::{Color, Print, ResetColor, SetBackgroundColor, SetForegroundColor},
        terminal::{self, ClearType},
    };
    use snake_game::CellState;

    queue!(stdout, cursor::MoveTo(0, 0), terminal::Clear(ClearType::All))?;

    // Header
    let header = format!(
        " AI SNAKE - Episode {}/{} ",
        episode, total_episodes
    );
    queue!(
        stdout,
        SetForegroundColor(Color::Cyan),
        Print(format!("{:=^42}\n", header)),
        ResetColor,
    )?;

    // Stats
    queue!(
        stdout,
        Print(format!(
            " Score: {:<6} Length: {:<6} Step: {:<6}\n",
            game.score(), game.snake_length(), step
        )),
        SetForegroundColor(Color::Cyan),
        Print(format!("{:=^42}\n", "")),
        ResetColor,
    )?;

    // Board
    let board = game.board().grid();
    for row in board {
        queue!(stdout, Print(" "))?;
        for &cell in row {
            match cell {
                CellState::Empty => {
                    queue!(stdout, SetForegroundColor(Color::DarkGrey), Print(".."), ResetColor)?;
                }
                CellState::SnakeHead => {
                    queue!(
                        stdout,
                        SetBackgroundColor(Color::Green),
                        SetForegroundColor(Color::White),
                        Print("@@"),
                        ResetColor,
                    )?;
                }
                CellState::SnakeBody => {
                    queue!(
                        stdout,
                        SetBackgroundColor(Color::DarkGreen),
                        SetForegroundColor(Color::Green),
                        Print("##"),
                        ResetColor,
                    )?;
                }
                CellState::Food => {
                    queue!(
                        stdout,
                        SetForegroundColor(Color::Red),
                        Print("**"),
                        ResetColor,
                    )?;
                }
            }
        }
        queue!(stdout, Print("\n"))?;
    }

    // Legend
    queue!(
        stdout,
        SetForegroundColor(Color::Cyan),
        Print(format!("{:=^42}\n", "")),
        ResetColor,
        SetForegroundColor(Color::DarkGrey),
        Print(" @@ = head   ## = body   ** = food\n"),
        ResetColor,
    )?;

    // Q-values
    let heading_arrow = match heading {
        snake_game::Direction::Up => "^",
        snake_game::Direction::Down => "v",
        snake_game::Direction::Left => "<",
        snake_game::Direction::Right => ">",
    };

    let action_labels = ["Straight", "TurnLeft", "TurnRight"];
    queue!(
        stdout,
        SetForegroundColor(Color::Cyan),
        Print(format!("{:=^42}\n", "")),
        ResetColor,
        Print(format!(" Q-Values (heading {}):\n", heading_arrow)),
    )?;

    for i in 0..3 {
        let marker = if i as i64 == action_idx { " << CHOSEN" } else { "" };
        let color = if i as i64 == action_idx { Color::Green } else { Color::White };
        queue!(
            stdout,
            SetForegroundColor(color),
            Print(format!("   {:<10} {:>7.3}{}\n", action_labels[i], q_values[i], marker)),
            ResetColor,
        )?;
    }

    // Ray-cast summary
    let dir_labels = ["U", "UR", "R", "DR", "D", "DL", "L", "UL"];
    // Find nearest food ray and nearest body ray
    let mut nearest_food = 1.0f32;
    let mut nearest_food_dir = "";
    let mut nearest_body = 1.0f32;
    for (i, &label) in dir_labels.iter().enumerate() {
        let food_d = features[i * 3 + 1];
        let body_d = features[i * 3 + 2];
        if food_d < nearest_food {
            nearest_food = food_d;
            nearest_food_dir = label;
        }
        if body_d < nearest_body {
            nearest_body = body_d;
        }
    }
    queue!(
        stdout,
        SetForegroundColor(Color::Cyan),
        Print(format!("{:=^42}\n", "")),
        ResetColor,
        SetForegroundColor(Color::DarkGrey),
        Print(format!(
            " walls=[U:{:.2} R:{:.2} D:{:.2} L:{:.2}]\n",
            features[0], features[6], features[12], features[18],
        )),
        Print(format!(
            " food: {:.2} ({})  body: {:.2}\n",
            nearest_food, nearest_food_dir, nearest_body,
        )),
        Print(format!(" Speed: {}ms  +/- to adjust  Q to quit\n", frame_delay.as_millis())),
        ResetColor,
    )?;

    stdout.flush()?;
    Ok(())
}

#[cfg(feature = "ai")]
fn benchmark_command(_args: &[String]) {
    use snake_game::ai::{DQNAgent, Trainer, TrainingConfig};
    use std::time::Instant;

    env_logger::init();

    println!("Benchmarking training performance...");
    println!();

    let config = TrainingConfig::default();
    let agent = DQNAgent::new(config);
    let mut trainer = Trainer::new(agent);

    let num_episodes = 100;
    let start = Instant::now();

    for _ in 0..num_episodes {
        let mut game = Game::new();
        trainer.run_episode(&mut game, 1000);
    }

    let elapsed = start.elapsed();
    let episodes_per_sec = num_episodes as f64 / elapsed.as_secs_f64();
    let episodes_per_min = episodes_per_sec * 60.0;

    println!("Results:");
    println!("  Episodes: {}", num_episodes);
    println!("  Time: {:.2}s", elapsed.as_secs_f64());
    println!("  Speed: {:.1} episodes/second", episodes_per_sec);
    println!("  Speed: {:.1} episodes/minute", episodes_per_min);
}

#[cfg(feature = "ai")]
fn find_latest_checkpoint(dir: &PathBuf) -> Option<PathBuf> {
    if !dir.exists() {
        return None;
    }

    let mut checkpoints: Vec<(usize, PathBuf)> = Vec::new();

    for entry in std::fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();

        if path.is_dir() {
            if let Some(name) = path.file_name() {
                let name_str = name.to_string_lossy();
                // Check for "best" directory first
                if name_str == "best" {
                    // Prefer "best" checkpoint
                    return Some(path);
                }
                if let Some(num_str) = name_str.strip_prefix("checkpoint_") {
                    if let Ok(num) = num_str.parse::<usize>() {
                        checkpoints.push((num, path));
                    }
                }
            }
        }
    }

    checkpoints.sort_by_key(|(num, _)| *num);
    checkpoints.last().map(|(_, path)| path.clone())
}
