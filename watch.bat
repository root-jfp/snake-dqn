@echo off
set LIBTORCH_USE_PYTORCH=1
set LIBTORCH_BYPASS_VERSION_CHECK=1
set PATH=%USERPROFILE%\AppData\Roaming\Python\Python313\site-packages\torch\lib;%PATH%

cargo run --release --features ai --bin snake_game -- watch --episodes 10 --checkpoint-dir ./checkpoints_fc_10k
pause
