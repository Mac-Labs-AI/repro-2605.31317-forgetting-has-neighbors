# Platform

x86_64 Linux, Python 3.12, CUDA 12.8 wheels (driver 595), RTX 4070 Laptop GPU 8 GB

`requirements.lock.txt` is `uv pip freeze` of the venv used for every run in `logs/`.

## Modal rerun (December 5, 2026)
NVIDIA A10 24 GB on Modal, 4 vCPU, 16 GiB RAM per container, debian-slim + Python 3.12, same lock file. See `modal_app.py` and DEVIATIONS.md.
