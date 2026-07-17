# Z-Image Studio — Generation Engine

The native Apple-Silicon service that actually runs the image models. It exposes
a small HTTP API on `127.0.0.1:8056` that the Studio web app calls.

**Why it runs outside Docker:** Metal Performance Shaders (Apple's GPU backend)
aren't available inside a Docker container on macOS. Docker would fall back to
CPU and be ~100x slower. So the engine runs natively on the host, and the
Studio (in Docker) reaches it via `host.docker.internal`.

## What it serves

- **Z-Image Turbo** — fast generation (9 steps, guidance baked in)
- **Z-Image Base** — higher quality with CFG + negative prompts
- **img2img** for both models
- **Real-ESRGAN upscaling** (`/upscale`)

Models are pulled from the HuggingFace Hub on first use
(`Tongyi-MAI/Z-Image-Turbo`, `Tongyi-MAI/Z-Image`, and the Real-ESRGAN weights).

## Run it

```bash
cd engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: keep weights on an external drive instead of ~/.cache/huggingface
# export HF_HOME=/Volumes/YourSSD/huggingface_models

# Must match OUTPUT_DIR in ../studio/docker-compose.yml
export ENGINE_OUTPUT_DIR=../studio/outputs

python local_generator_service.py
```

The service binds to `127.0.0.1` only (localhost) by default. To use this machine
as a **dedicated generation device** for a Studio running on another host, set
`ENGINE_HOST` to bind to a reachable address (bind it to your Tailscale interface,
not the open LAN). See [../docs/REMOTE-DEVICES.md](../docs/REMOTE-DEVICES.md).

## Requirements

- Apple Silicon Mac (M-series). MPS is required; there is no CUDA/CPU fast path.
- Python 3.10+
- Enough RAM/VRAM for the model you load (Z-Image Turbo is the lightest).

## Troubleshooting

- **`basicsr` fails to import** (`functional_tensor`): newer torchvision moved
  `torchvision.transforms.functional_tensor`. Patch the one import in
  `basicsr/data/degradations.py` to `torchvision.transforms.functional`, or pin
  an older torchvision in a dedicated venv.
- **First generation is slow:** the model is downloading/loading. Watch the
  engine logs; subsequent runs are fast.
