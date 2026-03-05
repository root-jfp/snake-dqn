//! Interactive Snake Game - Smooth Real-time Version

use crossterm::{
    cursor,
    event::{self, Event, KeyCode, KeyEvent},
    execute, queue,
    style::{Color, Print, ResetColor, SetBackgroundColor, SetForegroundColor},
    terminal::{self, ClearType, EnterAlternateScreen, LeaveAlternateScreen},
};
use snake_game::{CellState, Direction, Game, BOARD_SIZE};
use std::io::{self, Write};
use std::time::{Duration, Instant};

const TICK_RATE: Duration = Duration::from_millis(150); // Snake moves every 150ms (slower = easier)

struct LastBoard {
    cells: [[CellState; BOARD_SIZE]; BOARD_SIZE],
}

impl LastBoard {
    fn new() -> Self {
        Self {
            cells: [[CellState::Empty; BOARD_SIZE]; BOARD_SIZE],
        }
    }
}

fn draw_full_board(game: &Game) -> io::Result<()> {
    let mut stdout = io::stdout();
    let inner_width = BOARD_SIZE * 2 + 1; // width between box borders

    // Clear and draw header
    execute!(
        stdout,
        cursor::MoveTo(0, 0),
        terminal::Clear(ClearType::All)
    )?;

    let border_line = "═".repeat(inner_width);

    // Draw header
    queue!(
        stdout,
        cursor::MoveTo(0, 0),
        SetForegroundColor(Color::Cyan),
        Print(format!("╔{}╗", border_line)),
        ResetColor,
        cursor::MoveTo(0, 1),
        SetForegroundColor(Color::Cyan),
        Print("║"),
        ResetColor,
        SetForegroundColor(Color::Yellow),
        Print("  SNAKE GAME"),
        ResetColor,
        SetForegroundColor(Color::DarkGrey),
        Print(format!("{:>w$}", "Q=quit ║", w = inner_width - 12)),
        ResetColor,
        cursor::MoveTo(0, 2),
        SetForegroundColor(Color::Cyan),
        Print(format!("╠{}╣", border_line)),
        ResetColor,
    )?;

    // Score and length
    let score_pad = inner_width - 9; // "║" + " Score: " = 9 chars
    let len_pad = inner_width - 10; // "║" + " Length: " = 10 chars
    queue!(
        stdout,
        cursor::MoveTo(0, 3),
        SetForegroundColor(Color::Cyan),
        Print("║"),
        ResetColor,
        Print(" "),
        SetForegroundColor(Color::Yellow),
        Print("Score: "),
        ResetColor,
        SetForegroundColor(Color::Green),
        Print(format!("{:<w$}", game.score(), w = score_pad)),
        SetForegroundColor(Color::Cyan),
        Print("║"),
        ResetColor,
        cursor::MoveTo(0, 4),
        SetForegroundColor(Color::Cyan),
        Print("║"),
        ResetColor,
        Print(" "),
        SetForegroundColor(Color::Yellow),
        Print("Length: "),
        ResetColor,
        SetForegroundColor(Color::Green),
        Print(format!("{:<w$}", game.snake_length(), w = len_pad)),
        SetForegroundColor(Color::Cyan),
        Print("║"),
        ResetColor,
        cursor::MoveTo(0, 5),
        SetForegroundColor(Color::Cyan),
        Print(format!("╠{}╣", border_line)),
        ResetColor,
    )?;

    // Draw game board
    let board = game.board().grid();
    for (y, row) in board.iter().enumerate() {
        queue!(
            stdout,
            cursor::MoveTo(0, 6 + y as u16),
            SetForegroundColor(Color::Cyan),
            Print("║ "),
            ResetColor
        )?;

        for &cell in row {
            match cell {
                CellState::Empty => {
                    queue!(stdout, Print("  "))?;
                }
                CellState::SnakeHead => {
                    queue!(
                        stdout,
                        SetBackgroundColor(Color::Green),
                        SetForegroundColor(Color::White),
                        Print("██"),
                        ResetColor
                    )?;
                }
                CellState::SnakeBody => {
                    queue!(
                        stdout,
                        SetBackgroundColor(Color::DarkGreen),
                        Print("  "),
                        ResetColor
                    )?;
                }
                CellState::Food => {
                    queue!(
                        stdout,
                        SetForegroundColor(Color::Red),
                        Print("🔴"),
                        ResetColor
                    )?;
                }
            }
        }

        queue!(
            stdout,
            SetForegroundColor(Color::Cyan),
            Print("║"),
            ResetColor
        )?;
    }

    // Draw footer
    let footer_row = (6 + BOARD_SIZE) as u16;
    queue!(
        stdout,
        cursor::MoveTo(0, footer_row),
        SetForegroundColor(Color::Cyan),
        Print(format!("╚{}╝", "═".repeat(inner_width))),
        ResetColor,
        cursor::MoveTo(0, footer_row + 1),
        SetForegroundColor(Color::DarkGrey),
        Print("Controls: "),
        SetForegroundColor(Color::Yellow),
        Print("WASD/Arrows"),
        SetForegroundColor(Color::DarkGrey),
        Print(" | "),
        SetForegroundColor(Color::Yellow),
        Print("P/Space"),
        SetForegroundColor(Color::DarkGrey),
        Print("=Pause | "),
        SetForegroundColor(Color::Red),
        Print("Q"),
        SetForegroundColor(Color::DarkGrey),
        Print("=Quit"),
        ResetColor,
    )?;

    stdout.flush()?;
    Ok(())
}

fn update_cell(x: usize, y: usize, cell: CellState) -> io::Result<()> {
    let mut stdout = io::stdout();

    queue!(
        stdout,
        cursor::MoveTo(2 + (x * 2) as u16, 6 + y as u16)
    )?;

    match cell {
        CellState::Empty => {
            queue!(stdout, Print("  "))?;
        }
        CellState::SnakeHead => {
            queue!(
                stdout,
                SetBackgroundColor(Color::Green),
                SetForegroundColor(Color::White),
                Print("██"),
                ResetColor
            )?;
        }
        CellState::SnakeBody => {
            queue!(
                stdout,
                SetBackgroundColor(Color::DarkGreen),
                Print("  "),
                ResetColor
            )?;
        }
        CellState::Food => {
            queue!(
                stdout,
                SetForegroundColor(Color::Red),
                Print("🔴"),
                ResetColor
            )?;
        }
    }

    stdout.flush()?;
    Ok(())
}

fn update_score(game: &Game) -> io::Result<()> {
    let mut stdout = io::stdout();
    queue!(
        stdout,
        cursor::MoveTo(9, 3),
        SetForegroundColor(Color::Green),
        Print(format!("{:<23}", game.score())),
        ResetColor,
        cursor::MoveTo(10, 4),
        SetForegroundColor(Color::Green),
        Print(format!("{:<22}", game.snake_length())),
        ResetColor,
    )?;
    stdout.flush()?;
    Ok(())
}

fn main() -> io::Result<()> {
    // Setup terminal with alternate screen (no flickering!)
    terminal::enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(
        stdout,
        EnterAlternateScreen,
        cursor::Hide
    )?;

    // Initialize game
    let mut game = Game::new();
    let mut last_board = LastBoard::new();
    let mut last_tick = Instant::now();
    let mut last_score = 0;
    let mut paused = false;

    // Draw initial board
    draw_full_board(&game)?;

    // Game loop
    let result = loop {
        // Check for input (non-blocking)
        if event::poll(Duration::from_millis(5))? {
            if let Event::Key(KeyEvent { code, .. }) = event::read()? {
                match code {
                    KeyCode::Char('q') | KeyCode::Char('Q') | KeyCode::Esc => break Ok(()),
                    KeyCode::Char('p') | KeyCode::Char('P') | KeyCode::Char(' ') => {
                        paused = !paused;
                        let mut stdout = io::stdout();
                        if paused {
                            queue!(
                                stdout,
                                cursor::MoveTo(0, (8 + BOARD_SIZE) as u16),
                                SetForegroundColor(Color::Yellow),
                                Print("                PAUSED - Press P or SPACE to resume                "),
                                ResetColor,
                            )?;
                        } else {
                            queue!(
                                stdout,
                                cursor::MoveTo(0, (8 + BOARD_SIZE) as u16),
                                Print("                                                                   "),
                            )?;
                        }
                        stdout.flush()?;
                    }
                    KeyCode::Char('w') | KeyCode::Char('W') | KeyCode::Up => {
                        game.set_direction(Direction::Up);
                    }
                    KeyCode::Char('s') | KeyCode::Char('S') | KeyCode::Down => {
                        game.set_direction(Direction::Down);
                    }
                    KeyCode::Char('a') | KeyCode::Char('A') | KeyCode::Left => {
                        game.set_direction(Direction::Left);
                    }
                    KeyCode::Char('d') | KeyCode::Char('D') | KeyCode::Right => {
                        game.set_direction(Direction::Right);
                    }
                    _ => {}
                }
            }
        }

        // Update game at fixed tick rate (only if not paused)
        if !paused && last_tick.elapsed() >= TICK_RATE {
            if !game.tick() {
                // Game over - collect debug info
                let head = game.snake_head();
                let body: Vec<_> = game.snake_body().collect();

                draw_full_board(&game)?;
                let mut stdout = io::stdout();
                let go_row = (6 + BOARD_SIZE + 2) as u16;
                queue!(
                    stdout,
                    cursor::MoveTo(0, go_row),
                    SetForegroundColor(Color::Red),
                    Print("  === GAME OVER! ===\n"),
                    ResetColor,
                    SetForegroundColor(Color::Yellow),
                    Print(format!("  Final Score: {}\n", game.score())),
                    Print(format!("  Snake Length: {}\n", game.snake_length())),
                    ResetColor,
                    SetForegroundColor(Color::DarkGrey),
                    Print(format!("  Head: ({},{}) Dir: {:?}\n", head.x, head.y, game.snake_direction())),
                    ResetColor,
                    Print("\n\n"),
                    SetForegroundColor(Color::DarkGrey),
                    Print(format!("Debug - Body positions: {:?}", body)),
                    Print("\n\n"),
                    Print("Press any key to exit..."),
                    ResetColor,
                )?;
                stdout.flush()?;

                // Wait for keypress
                event::read()?;
                break Ok(());
            }

            // Only update changed cells
            let board = game.board().grid();
            for (y, row) in board.iter().enumerate() {
                for (x, &cell) in row.iter().enumerate() {
                    if cell != last_board.cells[y][x] {
                        update_cell(x, y, cell)?;
                        last_board.cells[y][x] = cell;
                    }
                }
            }

            // Update score if changed
            if game.score() != last_score {
                update_score(&game)?;
                last_score = game.score();
            }

            last_tick = Instant::now();
        }
    };

    // Cleanup terminal
    execute!(
        stdout,
        cursor::Show,
        LeaveAlternateScreen
    )?;
    terminal::disable_raw_mode()?;

    result
}
