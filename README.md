# Campus LLM Service Installation

Reference + Claude Code skill for deploying `Qwen3.6-35B-A3B-NVFP4` inference on
NVIDIA DGX Spark (Blackwell GB10) with vLLM Nightly + FlashInfer, fronted by
a Jetson Orin NX nginx load balancer.

This repository collects the deployment know-how from a production cluster of
two DGX Spark nodes serving 30+ concurrent users at ~893 tok/s aggregate.

## Quick start

### For Claude Code users

Copy the skill into your Claude Code project and invoke it by describing your task:

```bash
# install the skill in your project
mkdir -p .claude/skills/qwen36-deploy
cp skills/qwen36-deploy/SKILL.md .claude/skills/qwen36-deploy/
```

Then in Claude Code:

> "Use the qwen36-deploy skill to add a third DGX node to the cluster."

The skill encodes the full procedure, including the gotchas (sudo expanding
`~` to `/root`, ufw lockout order, `--reasoning-parser` breaking some clients,
EnvironmentFile rejecting `export` syntax, etc.).

### For humans

Read [`docs/校園LLM服務安裝手冊.md`](docs/) for the long-form Traditional
Chinese installation guide.

## Architecture

```
                 Internet
                    |
                    v
        +--------------------------+
        |  Jetson Orin NX 16GB     |  <-- only public entry
        |  nginx load balancer     |
        |  listen :<LB_PORT>       |
        |  least_conn + keepalive  |
        +----------+---------------+
                   | LAN
        +----------+----------+
        v          v          v
   +-------+  +-------+  +-------+
   | DGX#1 |  | DGX#2 |  |  ...  |  vLLM Nightly + FlashInfer
   +-------+  +-------+  +-------+
```

| Role | Host | Address pattern |
|---|---|---|
| LB entry | Jetson Orin NX 16GB | `<LB_HOST>:<LB_PORT>` |
| Inference #N | DGX Spark GB10 | `<LAN_IP_N>:8000` |

## What this repository contains

| Path | Purpose |
|---|---|
| `skills/qwen36-deploy/SKILL.md` | Claude Code skill (drop into `.claude/skills/`) |
| `docs/校園LLM服務安裝手冊.md` | Long-form Traditional Chinese installation guide |
| `scripts/systemd/qwen36.service` | Sanitized systemd unit template |
| `scripts/python/ssh_run.py` | Generic non-interactive SSH runner |
| `scripts/python/ssh_sudo_run.py` | SSH runner that auto-feeds sudo password |
| `scripts/python/check_dgx_example.py` | Example: probe N DGX nodes for health |

## What is NOT in this repository

This repo intentionally does **not** contain:

- Any real IP addresses, hostnames, or subnets
- Any real SSH password, API key, or bearer token
- The private deployment notes (passwords, internal config, fine-tuning
  data, benchmark raw numbers from the production cluster)
- The `node安裝plan*.md` internal node-installation logs

All sensitive values are placeholders (`<LB_HOST>`, `<LAN_IP>`,
`<VLLM_API_KEY>`, etc.). The full redacted source document lives
elsewhere; this repo is the public-safe subset.

## Design decisions encoded in the skill

These are non-obvious choices the production cluster has settled on.
If you fork this skill, **do not** change them without a measured reason.

1. **`--reasoning-parser` is DELIBERATELY OMITTED.** Enabling Qwen3 reasoning
   extraction breaks some streaming clients (notably Claude Code) with
   HTTP 499. Enable it only if your clients handle `reasoning_content`
   correctly.
2. **systemd unit drops `--gpu-memory-utilization`, `--max-model-len`,
   `--max-num-seqs`, `--max-num-batched-tokens`, `--enable-chunked-prefill`,
   `--async-scheduling`, `--enable-prefix-caching`.** These are either
   vLLM defaults or were tuned out in production.
3. **`--host` binds to the LAN IP (not `0.0.0.0`).** ufw is the only
   thing standing between the internet and the inference port.
4. **`proxy_set_header Authorization $http_authorization;` in nginx.**
   Forwards the client bearer token verbatim; the LB never sees the
   key, all DGX share the same one.
5. **ufw order: allow SSH FIRST, then `default deny incoming`.** Otherwise
   the next command locks you out of the box.

## License

[CC BY-SA 4.0](LICENSE). You may use, modify, and redistribute -- including
commercially -- as long as you attribute and share alike.

## Companion / related

- vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B>
- Model on Hugging Face: <https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4>
- vLLM Nightly wheels: <https://wheels.vllm.ai/nightly>
- FlashInfer: <https://github.com/flashinfer-ai/flashinfer>