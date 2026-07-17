# Dedicated generation devices

Z-Image Studio can offload generation to one or more **separate machines** so your
main desktop stays light. You run the [engine](../engine/README.md) on a second
Apple-Silicon Mac (say a MacBook), point the Studio at it over the network, and
generations run there instead of locally. The Studio POSTs the prompt, then
downloads the finished PNG over HTTP — nothing is shared on disk, so this works
over a LAN or, better, over [Tailscale](https://tailscale.com) from anywhere.

You can register several devices and let the Studio round-robin across them (plus
your local machine), or pin a job to a specific device.

```
   Main Mac                          Dedicated Mac (e.g. a MacBook)
   ┌─────────────────┐   HTTP        ┌──────────────────────────┐
   │ Studio (:8055)  │ ───────────▶  │ Engine (:8056)           │
   │  gallery, UI    │  prompt       │  Apple MPS + Z-Image      │
   │                 │ ◀───────────  │  Real-ESRGAN              │
   └─────────────────┘  PNG bytes    └──────────────────────────┘
```

## On the dedicated device

1. **Install the engine** (same steps as [`engine/README.md`](../engine/README.md)):

   ```bash
   cd engine
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Each device pulls its own copy of the models from HuggingFace on first use, so
   the dedicated machine needs the Z-Image (and Real-ESRGAN) weights locally too.
   Set `HF_HOME` if you want them on an external drive.

2. **Bind the engine to a reachable address.** By default the engine listens on
   `127.0.0.1` (localhost only). To let another machine reach it, set
   `ENGINE_HOST`. **Bind it to your Tailscale interface**, not the open LAN:

   ```bash
   # Recommended: bind to this machine's Tailscale IP
   export ENGINE_HOST=100.x.y.z          # from `tailscale ip -4`
   export ENGINE_OUTPUT_DIR=./outputs
   python local_generator_service.py     # now serving on 100.x.y.z:8056
   ```

   On a fully trusted LAN you can use `ENGINE_HOST=0.0.0.0`, but see the security
   note below first.

## On the main Studio

1. Open **Settings → Remote Devices → Add device**.
2. Enter:
   - **Name** — anything, e.g. `MacBook`
   - **Hostname** — the device's Tailscale name (`my-macbook.tailnet.ts.net`) or IP
   - **Port** — `8056` (or whatever `ENGINE_PORT` you set)
3. Click **Test** to confirm the Studio can reach it, then **enable** it.
4. On the generate screen, use **"Generate on:"** to pick that device, `Auto`
   (round-robin across this Mac + enabled devices), or `Remote only`.

That's it — jobs you send to a remote device run there, and the results land in
your gallery just like local ones.

## Security note

The engine has **no authentication** — anything that can reach `host:8056` can
drive it. So:

- **Prefer Tailscale.** Binding `ENGINE_HOST` to the Tailscale interface keeps the
  engine reachable only from your own devices, encrypted, with no ports opened to
  the public internet.
- **Avoid `0.0.0.0` on untrusted networks** (coffee shops, shared offices). On a
  LAN you control it's fine; anywhere else, use Tailscale.
- Don't port-forward `8056` through your router.

## Notes

- Each device runs its own engine and its own model weights; there's no central
  model store.
- A device can be a generation target and your everyday machine at the same time —
  it just needs the engine running and reachable.
- If a device is unreachable when you generate, that job fails; the Studio keeps
  serving and other devices are unaffected.
