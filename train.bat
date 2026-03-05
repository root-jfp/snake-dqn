@echo off
echo ============================================================
echo   Snake AI - Training (Rainbow-lite DQN)
echo ============================================================
echo.

set LIBTORCH_USE_PYTORCH=1
set LIBTORCH_BYPASS_VERSION_CHECK=1
set PATH=%USERPROFILE%\AppData\Roaming\Python\Python313\site-packages\torch\lib;%PATH%
set RUST_LOG=info

echo Training for 5000 episodes (release mode)...
echo   Dueling DQN + Prioritized Replay + Noisy Networks
echo   Checkpoints save to: checkpoints\
echo.

cargo run --release --features ai --bin snake_game -- train --episodes 5000 --dueling --per --noisy

echo.
echo Training complete! Run watch.bat to see it play.
pause
