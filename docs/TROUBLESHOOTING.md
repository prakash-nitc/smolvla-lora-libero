# Troubleshooting

Every setup error we hit and how it was fixed. Format: **symptom → cause → fix**.

### T1: System Python too old, no conda, no sudo
- **Symptom:** `python3 --version` → 3.10.7; `conda: not found`; `sudo: NO` (`outputs/check_server.txt`).
- **Cause:** lerobot 0.7.0 requires Python ≥ 3.12.
- **Fix:** install `uv` into `~/.local/bin` and create a Python 3.12 venv with it (`env/setup.sh`, decision D5).

### T2: "The NVIDIA driver on your system is too old (found version 12020)"
- **Symptom:** `torch.cuda.is_available()` is False / `torch.cuda.get_device_name(0)` raises this RuntimeError.
- **Cause:** `pip install lerobot` pulled the default PyPI torch 2.15.0+cu132 (CUDA 13.2). The server driver is 535.54.03 = CUDA 12.2.
- **Fix:** `uv pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126` (now step 4 of `env/setup.sh`, decision D6).

### T3: Large wheel download times out
- **Symptom:** `Failed to download nvidia-cublas-cu12==12.6.4.1 ... operation timed out` (`uv` default timeout).
- **Fix:** rerun with `UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=4`, inside `tmux` so it survives SSH drops.

### T4: Pasting several commands at once into PowerShell
- **Symptom:** after `ssh ...` timed out, the following lines (`curl -fsSL ...`) ran on the Windows laptop and failed (`Invoke-WebRequest: A parameter cannot be found`).
- **Fix:** run server commands one at a time, after the prompt shows `m251250cs@dellemc`.

### T5: `RuntimeError: operator torchvision::nms does not exist` (breaks `import peft`, `lerobot-eval --help`)
- **Cause:** after swapping torch to 2.14.1+cu126, torchvision stayed at 0.29.2 (built for the CUDA-13 torch 2.15), because the installer saw it as "already satisfied".
- **Fix:** pin the matching build: `torchvision==0.29.1` from the cu126 index.

### T6: torchcodec fails to load: `libnvrtc.so.13: cannot open shared object file`
- **Cause:** the PyPI torchcodec 0.17.0 is also built for CUDA 13. FFmpeg itself was fine (system FFmpeg 5.1, `libavcodec.so.59`).
- **Fix:** `torchcodec==0.17.0+cu126` from the cu126 index. **Lesson:** swap torch, torchvision and torchcodec *together* (`env/setup.sh` step 4).
