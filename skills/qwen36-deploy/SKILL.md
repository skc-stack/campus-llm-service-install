---
name: qwen36-deploy
description: Deploy and operate a Qwen3.6-35B-A3B-NVFP4 inference service on NVIDIA DGX Spark (Blackwell GB10) with vLLM Nightly + FlashInfer, fronted by a Jetson Orin NX nginx load balancer. Use when installing a new DGX node, adding a node to an existing cluster, recovering a node after reboot, or verifying the deployment. Encodes the exact flags, env vars, systemd unit, firewall rules, and LB config that the project owner has tuned in production.
allowed-tools: Bash(ssh:*) Bash(scp:*) Bash(curl:*) Bash(sudo:*) Bash(systemctl:*) Bash(uv:*) Bash(python:*) Bash(nginx:*) Bash(nvidia-smi:*) Read Write Edit Glob Grep
---

# Qwen3.6 DGX Spark vLLM Deployment

This skill encodes the **complete, opinionated** deployment procedure for serving `Qwen3.6-35B-A3B-NVFP4` on DGX Spark (Blackwell GB10) with vLLM Nightly + FlashInfer, fronted by a Jetson Orin NX nginx load balancer. Every flag, env var, and unit setting here was tuned in production; do not substitute without reason.

## Critical: secret handling

**This skill does NOT contain any real IPs, hostnames, passwords, or API keys.** All sensitive values are placeholders that the operator must supply at execution time. Before running anything, gather:

| Placeholder | Meaning | Example shape | Source |
|---|---|---|---|
| `<LAN_IP>` | DGX Spark LAN IP | `163.32.57.X` | Network plan |
| `<LB_HOST>` | Jetson Orin NX LAN IP | `163.32.57.Y` | Network plan |
| `<LB_PORT>` | LB listen port (non-root: 8080; root: 80) | `8080` | Operator preference |
| `<SSH_USER>` | SSH account on DGX / Jetson | `kghs` | Convention |
| `<SSH_PASSWORD>` | SSH password | — | Password manager |
| `<VLLM_API_KEY>` | Shared bearer token (all DGX must use **the same** key) | 64-hex | `openssl rand -hex 32` |
| `<HF_TOKEN>` | Hugging Face read token | `hf_xxx` | Hugging Face settings |

**If you find a literal IP, password, or API key in this skill, that is a bug — strip it.**

## Architecture (target state)

```
Internet
   |
   v
+--------------------------+
|  Jetson Orin NX 16GB     |  <- Only public-facing entry
|  nginx load balancer     |
|  listen :<LB_PORT>       |
|  least_conn + keepalive  |
+----------+---------------+
           | LAN
   +-------+-------+
   v       v       v
+-----+ +-----+ +-----+
|DGX#1| |DGX#2| | ... |  vLLM Nightly + FlashInfer
+-----+ +-----+ +-----+
```

| Role | Host | Address pattern |
|---|---|---|
| LB entry | Jetson Orin NX 16GB | `<LB_HOST>:<LB_PORT>` |
| Inference #N | DGX Spark GB10 | `<LAN_IP_N>:8000` |

---

## Phase 0: Pre-flight (every node)

Verify before installing anything.

```bash
# Driver
nvidia-smi
# Required: Driver >= 580, CUDA >= 13.0
# If older: upgrade driver first, then reboot
```

```bash
# Network
ping -c 3 <LB_HOST>          # LB reachable
ping -c 3 <PEER_DGX_LAN_IP>  # other DGX reachable
```

Stop if any of these fail.

---

## Phase 1: DGX node setup (per node)

Repeat for every DGX. Use `<LAN_IP>` for *this* node.

### 1.1 Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
```

### 1.2 Create venv

```bash
mkdir -p ~/vllm-qwen36
cd ~/vllm-qwen36
uv venv
source .venv/bin/activate
which python   # must show ~/vllm-qwen36/.venv/bin/python
```

### 1.3 Install vLLM Nightly

```bash
uv pip install -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

### 1.4 Install FlashInfer (Blackwell performance)

```bash
uv pip install flashinfer-python
python -c "import flashinfer; print('OK')"
```

> FlashInfer JIT needs `ninja` on the host. If you see `FileNotFoundError: 'ninja'` in vLLM logs later, run `sudo apt install -y ninja-build`.

### 1.5 Install Hugging Face CLI

```bash
uv pip install -U huggingface_hub
hf auth login    # paste <HF_TOKEN>
```

### 1.6 Pre-download model (optional but recommended)

```bash
hf download nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --local-dir ~/models/Qwen3.6-35B-A3B-NVFP4
```

### 1.7 Create environment file

```bash
# Generate the shared key ONCE and reuse on every DGX
KEY=$(openssl rand -hex 32)
# Persist it in a password manager NOW -- you will need it on every node

# systemd EnvironmentFile does NOT accept shell `export` syntax
cat > ~/.qwen36_env <<EOF
VLLM_FP8_MOE_BACKEND=flashinfer_cutlass
FLASHINFER_DISABLE_VERSION_CHECK=1
CUTE_DSL_ARCH=sm_121a
VLLM_API_KEY=${KEY}
EOF

chmod 600 ~/.qwen36_env
chown $(whoami):$(whoami) ~/.qwen36_env
```

| Var | Why |
|---|---|
| `VLLM_FP8_MOE_BACKEND=flashinfer_cutlass` | MoE inference path on Blackwell |
| `FLASHINFER_DISABLE_VERSION_CHECK=1` | Suppress ABI mismatch warning |
| `CUTE_DSL_ARCH=sm_121a` | GB10 is SM 12.1a |
| `VLLM_API_KEY` | Bearer token; **must match across all DGX** |

> **Pitfall:** `sudo` shell expands `~` to `/root`, so `cat > ~/.qwen36_env` under sudo writes to `/root/.qwen36_env` and systemd (which runs as the regular user) won't see it. Always use absolute paths in sudo contexts, and verify `/proc/<pid>/environ` after starting the service.

### 1.8 Interactive smoke test (one-shot, NOT daemonized)

```bash
source .venv/bin/activate
source ~/.qwen36_env
vllm serve nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --dtype auto \
  --quantization modelopt \
  --kv-cache-dtype fp8 \
  --attention-backend flashinfer \
  --moe-backend marlin \
  --gpu-memory-utilization 0.85 \
  --max-model-len 65536 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --async-scheduling \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --served-model-name nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --api-key "${VLLM_API_KEY}"
```

When you see `Application startup complete.`, in another shell:

```bash
curl -H "Authorization: Bearer ${VLLM_API_KEY}" http://localhost:8000/v1/models
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${VLLM_API_KEY}" \
  -d '{"model":"nvidia/Qwen3.6-35B-A3B-NVFP4","messages":[{"role":"user","content":"你好"}],"max_tokens":80}'
```

If `CUDA Out Of Memory` occurs at startup, see the OOM ladder in Troubleshooting.

### 1.9 systemd service

Stop the interactive `vllm serve` (Ctrl-C), then:

```bash
sudo tee /etc/systemd/system/qwen36.service > /dev/null <<EOF
[Unit]
Description=Qwen3.6 NVFP4 vLLM (DGX <N>, <LAN_IP>)
Documentation=file:///home/<SSH_USER>/dgx/校園LLM服務安裝手冊.md
After=network.target

[Service]
User=<SSH_USER>
WorkingDirectory=/home/<SSH_USER>/vllm-qwen36
EnvironmentFile=/home/<SSH_USER>/.qwen36_env

ExecStart=/home/<SSH_USER>/vllm-qwen36/.venv/bin/vllm serve \\
  nvidia/Qwen3.6-35B-A3B-NVFP4 \\
  --host <LAN_IP> \\
  --port 8000 \\
  --tensor-parallel-size 1 \\
  --trust-remote-code \\
  --dtype auto \\
  --quantization modelopt \\
  --kv-cache-dtype fp8 \\
  --attention-backend flashinfer \\
  --moe-backend marlin \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_xml \\
  --served-model-name nvidia/Qwen3.6-35B-A3B-NVFP4 \\
  --api-key "\${VLLM_API_KEY}"
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now qwen36
sudo systemctl status qwen36
```

**Note on flags:** the systemd unit drops the `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens`, `--enable-chunked-prefill`, `--async-scheduling`, `--enable-prefix-caching` flags from section 1.8. These are either vLLM defaults (chunked prefill, prefix caching) or were deliberately dropped after production tuning. Re-introduce them only with measured justification.

**Note on `--reasoning-parser`:** deliberately **NOT** set in the production unit. Enabling Qwen3 reasoning extraction breaks some streaming clients (notably Claude Code) with HTTP 499. Add it only if you have a specific use case that needs the `reasoning_content` field and you have tested the client.

**Note on `--host`:** bind to the LAN IP (not `0.0.0.0`). If you must bind to `0.0.0.0` (e.g., for local testing), enforce the firewall (section 1.10) strictly.

### 1.10 Firewall (ufw) -- every DGX

> WARNING: **Order matters.** Allow SSH FIRST, otherwise `ufw default deny incoming` will lock you out.

```bash
# 1. SSH lifeline
sudo ufw allow 22/tcp

# 2. Allow LB subnet to reach vLLM (NOT 192.168.0.0/16 -- that was a known misconfig)
sudo ufw allow from <LB_SUBNET> to any port 8000
# Example: <LB_SUBNET> = 10.0.0.0/24  (use your actual LB subnet)

# 3. Default deny
sudo ufw default deny incoming

# 4. Enable
sudo ufw enable
sudo ufw status verbose
```

**Lockout recovery:** if you get locked out, use BMC/console/IPMI. Do NOT reboot -- ufw rules persist.

---

## Phase 2: Jetson nginx LB setup

On the Jetson (assumes nginx already installed; if not: `sudo apt install -y nginx`).

### 2.1 Write config

```bash
sudo tee /etc/nginx/sites-available/qwen36-jetson.conf > /dev/null <<'EOF'
upstream vllm_backends {
    least_conn;
    keepalive 32;

    server <DGX_1_LAN_IP>:8000 max_fails=3 fail_timeout=30s;
    server <DGX_2_LAN_IP>:8000 max_fails=3 fail_timeout=30s;
    # Add one `server` line per DGX
}

server {
    listen <LB_PORT> default_server;
    listen [::]:<LB_PORT> default_server;

    server_name _;

    client_max_body_size 10m;

    location = /healthz {
        access_log off;
        return 200 "ok\n";
    }

    location / {
        proxy_pass http://vllm_backends;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Authorization     $http_authorization;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
EOF

sudo rm -f /etc/nginx/sites-enabled/default
sudo ln -sf /etc/nginx/sites-available/qwen36-jetson.conf /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

> `proxy_set_header Authorization $http_authorization;` is critical -- it forwards the client's bearer token verbatim to the backend. Since every DGX uses the same `<VLLM_API_KEY>`, the LB does not need to know the key.

### 2.2 Add or remove a DGX backend

```nginx
server <NEW_DGX_LAN_IP>:8000 max_fails=3 fail_timeout=30s;
# or to take one offline for maintenance:
server <DGX_LAN_IP>:8000 down;
```

Then `sudo nginx -t && sudo systemctl reload nginx`.

---

## Phase 3: Verification

```bash
# 1. LB healthcheck (no auth)
curl -o /dev/null -w '%{http_code}\n' http://<LB_HOST>:<LB_PORT>/healthz
# Expected: 200

# 2. Through LB (with auth, should reach a backend)
curl -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://<LB_HOST>:<LB_PORT>/v1/models
# Expected: 200 + JSON listing the served model

# 3. Direct to a specific DGX (verify firewall allows LB subnet)
curl -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://<DGX_LAN_IP>:8000/v1/models
# Expected: 200

# 4. End-to-end chat through LB
curl -X POST http://<LB_HOST>:<LB_PORT>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <VLLM_API_KEY>" \
  -d '{
    "model": "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "請用一句繁體中文回答：你好嗎？"}],
    "temperature": 0.3,
    "max_tokens": 80
  }'
# Expected: 200 with a `choices[0].message.content` reply
```

---

## Phase 4: Operations

### 4.1 Restart after config change

```bash
sudo systemctl restart qwen36
sleep 30   # wait for model load
curl -H "Authorization: Bearer <VLLM_API_KEY>" http://<LAN_IP>:8000/v1/models
```

### 4.2 Tail logs

```bash
sudo journalctl -u qwen36 -f
# For last 50 lines, look for error/fail/oom:
sudo journalctl -u qwen36 -n 200 --no-pager | grep -iE 'error|fail|kill|oom|traceback' | tail -20
```

### 4.3 GPU sanity

```bash
nvidia-smi --query-gpu=index,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
# Healthy: util varies 0-100% under load, temp < 85C, power < 250W
```

### 4.4 Update the API key (cluster-wide)

The key is shared by all DGX and embedded in the bearer token clients send. Rotating it requires:
1. Generate `<VLLM_API_KEY_NEW>`
2. On every DGX, `sed -i 's/^VLLM_API_KEY=.*/VLLM_API_KEY=<VLLM_API_KEY_NEW>/' ~/.qwen36_env`
3. `sudo systemctl restart qwen36` on every DGX
4. Update all clients

There is no need to reload nginx -- it forwards the Authorization header verbatim.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `nvidia-smi` not found | Driver < 580 | Upgrade NVIDIA driver, reboot |
| `flashinfer` import fails | ABI mismatch | Confirm `FLASHINFER_DISABLE_VERSION_CHECK=1` is in env |
| `CUTE_DSL_ARCH` error | Wrong arch code | Use `sm_121a` for GB10 |
| `CUDA Out Of Memory` at startup | Unified memory budget exceeded | See OOM ladder below |
| vLLM crashloops every ~3 min, `FileNotFoundError: 'ninja'` | `ninja-build` not installed | `sudo apt install -y ninja-build && sudo systemctl restart qwen36` |
| `Ignoring invalid environment assignment 'export ...'` and `api_key: [None]` | `EnvironmentFile` has shell `export` syntax | Edit `~/.qwen36_env`: use `KEY=VAL` (no `export`, no quotes) |
| Fixed env format but `curl` still returns 200 (no auth) | env file in wrong path because `sudo` expanded `~` to `/root` | Write to absolute `/home/<SSH_USER>/.qwen36_env`, `chown`, restart, verify `/proc/<pid>/environ` |
| `curl` returns 401 | Missing/wrong bearer | Add `-H "Authorization: Bearer <VLLM_API_KEY>"` |
| `curl` returns 502 | Backend DGX down or ufw blocked | Check `journalctl -u qwen36`, `ufw status` (must allow `<LB_SUBNET>` to 8000) |
| `curl` returns 504 | Inference > 600s | Raise `proxy_read_timeout` in nginx |
| All requests land on one DGX | `least_conn` not effective / sticky session | Verify reload succeeded; check client keep-alive |
| `502` from LB but DGX `/v1/models` works directly | ufw rule on DGX wrong subnet (e.g., `192.168.0.0/16` instead of `<LB_SUBNET>`) | `sudo ufw allow from <LB_SUBNET> to any port 8000` |
| Model replies in English to a Chinese prompt, or `finish_reason: "length"` at low `max_tokens` | Qwen3 reasoning content filling the budget | Either raise `max_tokens` substantially, or accept that `--reasoning-parser` is disabled by design |

### OOM ladder

If startup OOMs, step down in this order:

**Round 1 (mild):**
```
--gpu-memory-utilization 0.5
--max-model-len 32768
--max-num-seqs 2
--max-num-batched-tokens 4096
```

**Round 2 (aggressive):**
```
--gpu-memory-utilization 0.4
--max-model-len 16384
```

`--max-model-len` must be >= actual prompt + expected output length.

---

## Reference

- vLLM recipe: <https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B>
- Model on HF: <https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4>
- vLLM docs: <https://docs.vllm.ai>
- vLLM Nightly wheels: <https://wheels.vllm.ai/nightly>
- FlashInfer: <https://github.com/flashinfer-ai/flashinfer>
- nginx upstream module: <https://nginx.org/en/docs/http/ngx_http_upstream_module.html>

## Companion files in this project

- `校園LLM服務安裝手冊.md` -- long-form deployment guide with measured benchmarks
- `校園LLM服務安裝手冊(public).md` -- same guide, secrets redacted
- `.ssh-helper/` -- operational scripts:
  - `check_dgx.py` -- non-interactive health probe (uses `DGX_PASSWORD` env var)
  - `dump_units.py` -- read live systemd units and process cmdlines
  - `restart_and_verify.py` -- restart + verify post-restart consistency
  - `monitor_vllm_health.py` -- long-running health probe
  - `qwen36-canonical.service` -- single template for both DGX (sed `ADDRESS_PLACEHOLDER`)
