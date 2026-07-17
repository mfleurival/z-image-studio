# Z-Image Studio

**Nano Banana at home.** A local image-generation studio you run on your own
Apple-Silicon Mac — generate with [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo),
track every prompt, upscale with Real-ESRGAN, and reach it from your phone over
Tailscale when you're away from home. No cloud, no per-image billing, no images
leaving your machine.

> Bring-your-own-models, MIT-licensed. The Studio orchestrates image models; it
> doesn't ship the weights.

## Preview

![The Z-Image Studio interface](docs/images/studio.jpg)

Everything below was generated locally with Z-Image Turbo. No cloud calls, no
touch-ups. These started as an experiment to see how far Z-Image could go with
long, highly detailed prompts (more on that in the
[case study](https://mandelson.co/case-studies/z-image-studio/)):

![Sample images generated with Z-Image Studio](docs/images/samples.jpg)

Every generation lands in a searchable gallery with its prompt attached:

![The Z-Image Studio gallery](docs/images/gallery.jpg)

## What it does

- **Generate** with Z-Image Turbo (fast) or Z-Image Base (CFG + negative prompts)
- **img2img** — start from an existing image
- **Upscale** any result with built-in Real-ESRGAN (requires the upscale model)
- **Prompt enhancement** — rewrite/expand prompts with a local LLM via LM Studio
  (or optionally Google Gemini)
- **Gallery + prompt history** — every generation is saved and searchable (SQLite)
- **Rate and compare** — keep the keepers, find them later
- **Dedicated devices** — offload generation to a second Mac (or a fleet) over the
  network so your main machine stays light — see [docs/REMOTE-DEVICES.md](docs/REMOTE-DEVICES.md)

## How it fits together

Two processes, by necessity:

```
  Browser / phone ──▶  Studio (Docker, :8055)  ──▶  Engine (native, :8056)
                        FastAPI web app               Apple MPS + Z-Image
                        gallery, prompts, UI          Real-ESRGAN upscaler
```

The **engine** runs natively because Apple's Metal GPU backend (MPS) isn't
available inside Docker on macOS. The **Studio** runs in Docker and talks to the
engine over `host.docker.internal`. See [`engine/README.md`](engine/README.md).

## Requirements

- **Apple Silicon Mac** (M-series). The engine needs Metal — there's no fast
  CPU/CUDA path.
- **Docker Desktop** (for the Studio).
- **Python 3.10+** (for the engine).
- **Models**, pulled automatically from HuggingFace on first use:
  - `Tongyi-MAI/Z-Image-Turbo` and/or `Tongyi-MAI/Z-Image`
  - Real-ESRGAN weights (needed for the upscale feature)
- **Optional:** [LM Studio](https://lmstudio.ai) for local prompt enhancement,
  or a Google Gemini API key.

## Quickstart

**1. Start the engine (native):**

```bash
cd engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ENGINE_OUTPUT_DIR=../studio/outputs   # shared with the Studio
python local_generator_service.py            # serves on 127.0.0.1:8056
```

**2. Start the Studio (Docker):**

```bash
cd studio
cp .env.example .env        # optional — defaults work out of the box
docker compose up --build   # serves on http://localhost:8055
```

Open **http://localhost:8055** and generate.

## Reach it from your phone (Tailscale)

The Studio is a normal web app, so any device on your
[Tailscale](https://tailscale.com) network can use it — no ports exposed to the
public internet. Install Tailscale on your Mac and phone, then browse to your
Mac's Tailscale hostname:

```
http://your-mac-name.tailnet-name.ts.net:8055
```

Your Mac keeps generating at home; you drive it from anywhere.

## Offload to a dedicated device

Running a lot of generations, or want your main desktop to stay responsive? Point
the Studio at the engine running on a **second Apple-Silicon Mac** and jobs run
there instead — reachable over Tailscale, results downloaded back to your gallery
automatically. Register several devices and the Studio can round-robin across them.
Full walkthrough: [docs/REMOTE-DEVICES.md](docs/REMOTE-DEVICES.md).

## Configuration

All optional — see [`studio/.env.example`](studio/.env.example):

| Variable | What it does | Default |
|----------|--------------|---------|
| `OUTPUT_DIR` | Host folder for generated images | `./outputs` |
| `LOCAL_GENERATOR_URL` | Where the engine lives | `http://host.docker.internal:8056` |
| `LMSTUDIO_API_BASE` | LM Studio server for prompt enhance | `http://host.docker.internal:1234` |
| `GEMINI_API_KEY` | Cloud prompt-enhance (optional) | *(unset — stays local)* |
| `ENGINE_OUTPUT_DIR` | Engine's copy of `OUTPUT_DIR` (native side) | `./outputs` |
| `ENGINE_HOST` | Engine bind address; set to a Tailscale IP to use as a remote device | `127.0.0.1` |
| `ENGINE_PORT` | Engine listen port | `8056` |

## License

MIT — see [LICENSE](LICENSE). Covers the Studio and engine code only. Model
weights are downloaded from their own sources under their own licenses.
