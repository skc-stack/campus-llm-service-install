# DGX Spark × Jetson Orin NX 校園 LLM 推論服務 — 完整安裝手冊
> 過去大型語言模型（LLM）只能在雲端執行，因為模型太大、硬體太貴。但近幾年出現了幾項重要技術突破，讓我們可以在個人電腦、筆電甚至迷你工作站上執行 LLM 推論。
> 本手冊詳細記錄如何用 **2 台 NVIDIA DGX Spark (Blackwell GB10)** 作為推論節點，搭配 **1 台 NVIDIA Jetson Orin NX 16GB** 作為內網負載平衡器，建置一套可服務數十位學生同時使用、穩定快速的 LLM API 服務。
>
> 適用於：高中、大學校園 vibe coding 教學、程式設計課程、研究實驗室、學生專題。
>
> **最後更新：2026-06**

---

## 目錄

1. [專案目的](#1-專案目的)
2. [硬體與拓樸](#2-硬體與拓樸)
3. [架構原理](#3-架構原理)
4. [前置作業](#4-前置作業)
5. [DGX Spark 安裝 vLLM](#5-dgx-spark-安裝-vllm)
6. [選擇模型：Qwen3.6-35B-A3B-NVFP4](#6-選擇模型qwen36-35b-a3b-nvfp4)
7. [vLLM 啟動設定](#7-vllm-啟動設定)
8. [Jetson nginx 負載平衡器](#8-jetson-nginx-負載平衡器)
9. [客戶端串接](#9-客戶端串接)
10. [效能實測](#10-效能實測)
11. [工具呼叫 (Tool Use) 設定](#11-工具呼叫-tool-use-設定)
12. [監控與維運](#12-監控與維運)
13. [故障排除速查](#13-故障排除速查)
14. [附錄：常用指令](#14-附錄常用指令)

---

## 1. 專案目的

### 1.1 為什麼自建 LLM 服務

校園程式設計 / Vibe Coding 教學場景對 LLM API 有獨特需求：

| 需求 | 商用 API 的問題 | 自建的好處 |
|------|--------------|----------|
| 學生人數多（30–100 人/班） | 按 token 計費，學期成本難以預估 | 一次硬體投資，無限次呼叫 |
| 同時上課、流量集中 | 商用 API rate limit 容易觸頂，免費API欠缺穩定性 | 內部資源，無外部限流 |
| 學生 prompt 可能含個資/作業 | 個資送出雲端有合規風險 | 全部留在校內 |
| 需自訂 system prompt / tool | 各家 API 規格不一 | 統一 OpenAI 格式 |
| 課程需要 7×24 可用 | 商用或免費 API 偶發中斷 | 自主可控 |

### 1.2 服務目標

- ✅ 提供 **OpenAI 相容 API** (`/v1/chat/completions`)
- ✅ 支援 **tool use** (function calling)，可串接 Claude Code、Cursor、Cline 等
- ✅ 30+ 學生同時使用，**平均回應時間 < 10 秒**
- ✅ 服務以 systemd 常駐，**開機自動啟動**
- ✅ 故障時**自動切換**到健康節點

### 1.3 服務對象用量估算

| 場景 | 學生數 | 每人每分鐘請求 | 同時併發峰值 |
|------|--------|---------------|-------------|
| 一般上課 | 30 | 2–3 個請求 | 8–15 |
| 專題/考試 | 50 | 5+ 個請求 | 30–50 |
| 多人 vibe coding | 100 | 3–5 個請求 | 40–80 |

本架構（2 台 DGX）目標可承載 **~32 併發 @ 256 tokens 輸出，aggregate ~890 tok/s**。

---

## 2. 硬體與拓樸

### 2.1 拓樸圖

```
                 Internet (校內網路)
                    │
                    ▼
        ┌──────────────────────────┐
        │  Jetson Orin NX 16GB     │  ← 唯一對外入口
        │  nginx load balancer     │
        │  xxx.yyy.zzz.a:8080      │
        └──────────┬───────────────┘
                   │ LAN (Gigabit+)
        ┌──────────┼──────────────┐
        ▼          ▼              ▼
   ┌─────────┐ ┌─────────┐  ┌─────────┐
   │ DGX #1  │ │ DGX #2  │  │ DGX #3  │  ...
   │ GB10    │ │ GB10    │  │ GB10    │
   │128GB UM │ │128GB UM │  │128GB UM │
   │.b:8000  │ │.c:8000  │  │.d:8000  │
   └─────────┘ └─────────┘  └─────────┘
```

### 2.2 硬體規格

| 角色 | 設備 | 數量 | 規格 | 用途 |
|------|------|------|------|------|
| LB 入口 | NVIDIA Jetson Orin NX 16GB | 1 | 8-core Arm Cortex-A78AE, 16GB RAM, 10GbE 可用 | nginx reverse proxy |
| 推論節點 | NVIDIA DGX Spark | 2+ | Blackwell GB10 (sm_121a), 128GB Unified Memory, ConnectX-7 | vLLM 推論 |
| 網路 | Gigabit 交換器 | 1 | 至少 Gigabit，建議 10GbE | 內網骨幹 |

> **預估單台成本（2026 年）：** Jetson Orin NX 16GB 約 USD 800，DGX Spark 約 USD 3,000–4,000。

### 2.3 軟體需求

| 軟體 | 版本 | 用途 |
|------|------|------|
| OS (DGX) | Ubuntu 24.04 | 推論節點 |
| OS (Jetson) | Ubuntu 22.04 (JetPack 6) | LB 節點 |
| NVIDIA Driver | ≥ 580 | GPU 支援 Blackwell |
| CUDA | ≥ 13.0 | NVFP4 加速 |
| Python | 3.12 | vLLM runtime |
| vLLM | nightly (≥ 0.23.1rc1) | 推論引擎 |
| FlashInfer | 0.x (Python 3.12) | Blackwell attention kernel |
| nginx | ≥ 1.18 | LB |

---

## 3. 架構原理

### 3.1 為什麼要 LB？

學生端通常透過 OpenAI 相容 client 連線（Claude Code、Cursor、自寫程式）。如果直接給他們多個 endpoint：
- 學生要自己手動切換
- 流量不均，某些節點過載、某些閒置
- 單一節點故障時要學生手動改 URL

**反向代理 + LB 解決所有問題：**

```
學生 ──→ 統一入口 (Jetson) ──→ least_conn 演算法 ──→ DGX #1
                                              └─→ DGX #2
```

學生只需要記 `http://xxx.yyy.zzz.a:8080/v1` 一個 URL。

### 3.2 為什麼用 Jetson 做 LB？

Jetson Orin NX 16GB 的角色定位：

| 優點 | 說明 |
|------|------|
| 省電 | 15–25W 即可，24/7 跑 LB 很划算 |
| 體積小 | 可藏在機櫃或散熱良好的角落 |
| ARM64 架構 | 與 DGX x86_64 互補，nginx 純軟體工作負載 |
| 單一職責 | 只跑 nginx，不混雜推論，問題容易隔離 |
| 連接埠預留 | kghsai 非 root 也能 bind 8080 |

LB 是純網路層服務，不需要 GPU、不需要強 CPU，Jetson 綽綽有餘。

### 3.3 為什麼要 `least_conn` + `keepalive`？

vLLM 是 **stateful 的 LLM 推論**，每個請求會消耗 GPU 數秒到數十秒。

- **`least_conn`**：把新請求送到「目前累積連線數最少」的後端，避免某一台過熱
- **`keepalive 32`**：nginx 與每台 DGX 維持 32 條 TCP 連線池，避免每個 HTTP 請求都重新建連線（vLLM 的 uvicorn 啟動慢，重連成本高）
- **`max_fails=3 fail_timeout=30s`**：連續 3 次失敗就把該 DGX 標記為 down 30 秒，自動避開故障節點

### 3.4 防火牆設計

**核心原則：DGX 對外不開 port。**

```
Jetson LB     xxx.yyy.zzz.a:8080   (對學生開放)
DGX #1        xxx.yyy.zzz.b:8000  (只允許 Jetson 同網段訪問)
DGX #2        xxx.yyy.zzz.c:8000  (只允許 Jetson 同網段訪問)
```

每台 DGX 的 ufw 設定：

```bash
# 1. 先放行 SSH
sudo ufw allow 22/tcp

# 2. 允許 Jetson 所在網段存取 8000
sudo ufw allow from xxx.yyy.zzz.0/24 to any port 8000

# 3. 預設拒絕其他 incoming（最後做）
sudo ufw default deny incoming
sudo ufw enable
```

> ⚠️ **極重要：** 順序不可顛倒。`default deny` 一定要在 allow 之後，否則會把自己 SSH 鎖在外面。

---

## 4. 前置作業

### 4.1 設備清單確認

- [ ] 2 台 DGX Spark 開機、灌好 Ubuntu 24.04
- [ ] 1 台 Jetson Orin NX 16GB 開機、灌好 JetPack 6
- [ ] 全部設備網路線接上同台交換器
- [ ] 每台設備設定固定 LAN IP
- [ ] 互通測試：從 Jetson `ping xxx.yyy.zzz.b` / `xxx.yyy.zzz.c`

### 4.2 帳號規劃

每台設備建立同名的非 root 帳號（這份手冊用 `kghs`，實際可自訂）：

```bash
# DGX #1 / #2
sudo adduser kghs
sudo usermod -aG sudo kghs
# 設定密碼（部署期間用，後續可改 SSH key）

# Jetson
sudo adduser kghsai
sudo usermod -aG sudo kghsai
```

> Jetson 的 LB 需要 bind 1024 以下的 port 必須 root，但我們用 8080 所以非 root 也行。

### 4.3 SSH 互通確認

```bash
# 從 Windows / 管理機測試
ssh kghs@xxx.yyy.zzz.b    # DGX #1
ssh kghs@xxx.yyy.zzz.c    # DGX #2
ssh kghsai@xxx.yyy.zzz.a  # Jetson
```

---

## 5. DGX Spark 安裝 vLLM

### 5.1 確認 GPU 與驅動

SSH 進 DGX：

```bash
nvidia-smi
```

預期看到（Driver 580+、CUDA 13.0+、GB10）：

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.159.03    Driver Version: 580.159.03    CUDA Version: 13.0               |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|=========================================+========================+======================|
|   0  NVIDIA GB10                     On |   00000001:01:00.0  On |                  N/A |
| N/A   36C    P0              15W / 240W |       0MiB /  97855MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
```

如果 `nvidia-smi` 失敗，常見原因：
- 驅動太舊 → 升級到 580+
- kernel 版本與模組不匹配 → `dpkg --configure -a` + 重啟到正確 kernel

### 5.2 安裝 Python 與 uv

vLLM 官方推薦用 `uv` 管 Python 環境：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
```

建立專案目錄與虛擬環境：

```bash
mkdir ~/vllm-qwen36
cd ~/vllm-qwen36
uv venv --python 3.12
source .venv/bin/activate
which python
# 應輸出：/home/kghs/vllm-qwen36/.venv/bin/python
```

### 5.3 安裝 Nightly vLLM

Blackwell + NVFP4 需要 vLLM nightly：

```bash
uv pip install -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

### 5.4 安裝 FlashInfer

```bash
uv pip install flashinfer-python
python -c "import flashinfer; print('OK')"
```

### 5.5 安裝 Hugging Face CLI

```bash
uv pip install -U huggingface_hub
hf auth login
# 貼上 hf_xxxxxxxxxxxx
```

> 第一次需要 HF 帳號 token（[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)）。模型 `nvidia/Qwen3.6-35B-A3B-NVFP4` 屬於 NVIDIA 官方，**不需要**額外申請授權。

### 5.6 預先下載模型（推薦）

避免首次啟動時等下載：

```bash
hf download nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --local-dir ~/models/Qwen3.6-35B-A3B-NVFP4
```

> 模型大小約 **21.82 GiB**。建議先下載到本地再啟動。

---

## 6. 選擇模型：Qwen3.6-35B-A3B-NVFP4

### 6.1 為什麼選這個模型

| 特性 | 數值 | 對教學的意義 |
|------|------|-------------|
| 類型 | MoE (Mixture of Experts) | 35B 總參數，~3B 啟動參數，速度快 |
| 量化 | NVFP4 (4-bit) | Blackwell 原生支援，記憶體只需 ~22GB |
| 上下文 | 262,144 tokens (256K) | 可放整份 code base 進 prompt |
| 語言 | 中英雙語優秀 | 繁體中文 OK |
| 授權 | Apache 2.0 | 商用、教學免費 |
| Tool use | ✅ 完整支援 | 可串接 Claude Code |

### 6.2 為什麼 NVFP4 在 DGX Spark 上特別適合

DGX Spark 的 GB10 晶片原生支援 FP4 計算（`compute_cap 12.1`）：

- 模型權重壓縮到 4-bit，21.82 GiB 即可載入
- 推理時 FP4 ↔ FP8 轉換由硬體負責，速度幾乎不打折
- 比起 FP8 量化，再省一半記憶體 → 可塞更長的 KV cache

### 6.3 替代方案比較

| 模型 | 大小 | 量化 | 速度 | 中文 | Tool use | 備註 |
|------|------|------|------|------|----------|------|
| Qwen3.6-35B-A3B-NVFP4 | 22GB | NVFP4 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ | **本手冊首選** |
| Qwen2.5-Coder-32B-Instruct | 65GB | FP16 | ⭐⭐ | ⭐⭐⭐⭐ | ✅ | 太大、跑不快 |
| Llama-3.3-70B-Instruct | 140GB | INT4 | ⭐ | ⭐⭐ | ✅ | 必須 2 台 TP=2 |
| DeepSeek-V3 (NVFP4) | 較大 | NVFP4 | ⭐⭐⭐ | ⭐⭐⭐ | ✅ | 需 2 台以上 |

對校園教學來說，**Qwen3.6-35B-A3B-NVFP4 是 CP 值最高的選擇**。

---

## 7. vLLM 啟動設定

### 7.1 環境變數

建立 `~/.qwen36_env`：

```bash
API_KEY=$(openssl rand -hex 32)
echo "${API_KEY}"   # 抄到密碼管理器

# ⚠️ systemd EnvironmentFile 不接受 shell export 語法
#    用 KEY=VALUE 格式（無 export、無引號）
cat > ~/.qwen36_env <<EOF
VLLM_FP8_MOE_BACKEND=flashinfer_cutlass
FLASHINFER_DISABLE_VERSION_CHECK=1
CUTE_DSL_ARCH=sm_121a
VLLM_API_KEY=${API_KEY}
EOF

chmod 600 ~/.qwen36_env
source ~/.qwen36_env
```

| 變數 | 用途 |
|------|------|
| `VLLM_FP8_MOE_BACKEND=flashinfer_cutlass` | MoE 推論使用 FlashInfer + CUTLASS 後端 |
| `FLASHINFER_DISABLE_VERSION_CHECK=1` | 略過版本檢查 |
| `CUTE_DSL_ARCH=sm_121a` | 對應 Blackwell GB10 |
| `VLLM_API_KEY` | API 認證金鑰，所有 DGX 必須一致 |

> ⚠️ **重要：兩台 DGX 的 `VLLM_API_KEY` 必須完全相同**，這樣 LB 透明轉發時才能讓兩台都驗證成功。

### 7.2 手動啟動測試

先以互動模式啟動一次，確認沒問題：

```bash
cd ~/vllm-qwen36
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
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --served-model-name nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --api-key "${VLLM_API_KEY}"
```

等待出現 `Application startup complete.`，大約 3–5 分鐘（首次含 torch.compile）。

### 7.3 驗證單機功能

另開一個 SSH 連線：

```bash
# 列出模型
curl -H "Authorization: Bearer ${VLLM_API_KEY}" \
  http://localhost:8000/v1/models

# 聊天測試
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${VLLM_API_KEY}" \
  -d '{
    "model": "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "請用繁體中文介紹 DGX Spark"}],
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

### 7.4 systemd 服務化

互動測試成功後，建立 systemd 服務：

```bash
sudo tee /etc/systemd/system/qwen36.service > /dev/null <<'EOF'
[Unit]
Description=Qwen3.6 NVFP4 vLLM
After=network.target

[Service]
User=kghs
WorkingDirectory=/home/kghs/vllm-qwen36
EnvironmentFile=/home/kghs/.qwen36_env
ExecStart=/home/kghs/vllm-qwen36/.venv/bin/vllm serve \
  nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --host xxx.yyy.zzz.a \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --dtype auto \
  --quantization modelopt \
  --kv-cache-dtype fp8 \
  --attention-backend flashinfer \
  --moe-backend marlin \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --served-model-name nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --api-key "${VLLM_API_KEY}"
Restart=always

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable qwen36
sudo systemctl start qwen36
sudo systemctl status qwen36
```

**第二台 DGX 改 `--host xxx.yyy.zzz.c`，其他完全相同。**

### 7.5 參數說明

| 參數 | 值 | 用途 |
|------|----|----|
| `--host` | LAN IP | 綁內網，避免公網直接存取 |
| `--tensor-parallel-size` | 1 | 單機單卡，無需分散 |
| `--quantization modelopt` | modelopt | NVIDIA ModelOpt NVFP4 量化格式 |
| `--kv-cache-dtype fp8` | fp8 | KV cache 用 FP8，節省記憶體 |
| `--attention-backend flashinfer` | flashinfer | Blackwell 最佳 attention kernel |
| `--moe-backend marlin` | marlin | MoE 推論用 Marlin 加速 |
| `--enable-auto-tool-choice` | flag | 開啟 tool use |
| `--tool-call-parser qwen3_xml` | qwen3_xml | Qwen3.6 用 XML 格式 tool call |
| `--served-model-name` | nvidia/Qwen3.6-35B-A3B-NVFP4 | 客戶端呼叫用的 model ID |
| `--api-key` | `${VLLM_API_KEY}` | 認證金鑰 |

### 7.6 我們試過但**不推薦**的參數

> 為了幫其他學校節省時間，這裡列出我們測試過但**反而降低效能**的參數：

| 參數 | 結果 | 結論 |
|------|------|------|
| `--enable-chunked-prefill` | aggregate -33% | 在 21GB 模型 + 128GB UM 下無助益，反而增加排程 overhead |
| `--enable-flashinfer-autotune` | aggregate -33% | 自動搜出來的 kernel 配置對 GB10 不理想 |
| `--max-num-batched-tokens 16384` | aggregate -33% | 預設值已足 |
| `--max-num-seqs 8 / 20` | 兩台 DGX 行為不均 | 預設值剛好 |
| `--max-model-len 65536` | 限制上下文 | 256K 預設更靈活 |
| `--gpu-memory-utilization 0.85` | 無明顯影響 | 預設 0.9 OK |
| `--load-format fastsafetensors` | 無明顯影響 | 預設 safetensors 已足 |
| `--reasoning-parser qwen3` | **會導致 client timeout** | 見第 11.4 節 |

---

## 8. Jetson nginx 負載平衡器

### 8.1 安裝 nginx

```bash
ssh kghsai@xxx.yyy.zzz.a
sudo apt update
sudo apt install -y nginx
```

### 8.2 nginx LB 設定

```bash
sudo nano /etc/nginx/sites-available/qwen36-jetson.conf
```

內容：

```nginx
upstream vllm_backends {
    least_conn;
    keepalive 32;

    server xxx.yyy.zzz.b:8000 max_fails=3 fail_timeout=30s;
    server xxx.yyy.zzz.c:8000 max_fails=3 fail_timeout=30s;
    # 依 DGX 數量增減 server 行
}

server {
    listen 8080 default_server;
    listen [::]:8080 default_server;

    server_name _;

    client_max_body_size 10m;

    # 簡單健康檢查端點（不轉發後端，避免 OOM 風險）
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
        # 把 API key 原封轉給後端（所有 DGX 共用同 key）
        proxy_set_header Authorization     $http_authorization;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
```

### 8.3 啟用設定

```bash
sudo rm -f /etc/nginx/sites-enabled/default
sudo ln -sf /etc/nginx/sites-available/qwen36-jetson.conf /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
sudo systemctl enable nginx
```

### 8.4 驗證

從 Windows / 管理機：

```bash
# 透過 LB
curl -H "Authorization: Bearer <API_KEY>" \
  http://xxx.yyy.zzz.a:8080/v1/models

# 健康檢查
curl http://xxx.yyy.zzz.a:8080/healthz
# 應輸出: ok
```

### 8.5 新增 / 下線 DGX

**新增一台 DGX：**
1. 在新 DGX 上重複第 5、7 節（改 `--host` 為新 IP）
2. 防火牆補 `sudo ufw allow from xxx.yyy.zzz.0/24 to any port 8000`
3. nginx 設定加 `server <新 IP>:8000 max_fails=3 fail_timeout=30s;`
4. `sudo nginx -t && sudo systemctl reload nginx`

**暫時下線維護某台：**

```nginx
server xxx.yyy.zzz.a:8000 down;   # 加 down 旗標
```

流量自動全部轉到其他 DGX，設定保留供日後恢復。

---

## 9. 客戶端串接

### 9.1 統一 Base URL

```
http://xxx.yyy.zzz.a:8080/v1
```

所有學生 client 都用這個，無需知道後端有幾台 DGX。

### 9.2 學生用 Claude Code (透過 Jan 轉接)

如果學生用 Claude Code，需先把 endpoint 接到 Jan：

**Jan Model 設定：**

```json
{
  "id": "nvidia/Qwen3.6-35B-A3B-NVFP4",
  "object": "model",
  "owned_by": "vllm",
  "max_model_len": 262144
}
```

**Jan Engine 設定：**
- Base URL: `http://xxx.yyy.zzz.a:8080/v1`
- API Key: `<VLLM_API_KEY>`

**Claude Code 設定 `~/.claude/settings.json`：**

```json
{
  "api": {
    "baseURL": "http://localhost:1337/v1",
    "apiKey": "any",
    "chatModel": "nvidia/Qwen3.6-35B-A3B-NVFP4"
  }
}
```

> 註：Claude Code 透過 Jan 轉接，Jan 監聽 1337，轉發到 Jetson LB 8080。

### 9.3 學生用 Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="<VLLM_API_KEY>",
    base_url="http://xxx.yyy.zzz.a:8080/v1",
)

response = client.chat.completions.create(
    model="nvidia/Qwen3.6-35B-A3B-NVFP4",
    messages=[{"role": "user", "content": "請介紹 DGX Spark"}],
)
print(response.choices[0].message.content)
```

### 9.4 學生用 curl

```bash
curl -X POST http://xxx.yyy.zzz.a:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <VLLM_API_KEY>" \
  -d '{
    "model": "nvidia/Qwen3.6-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "1+1=?"}],
    "temperature": 0,
    "max_tokens": 128
  }'
```

---

## 10. 效能實測

### 10.1 測試環境

- 2 台 DGX Spark（GB10, 128GB Unified Memory）
- 1 台 Jetson Orin NX 16GB（nginx LB）
- 客戶端：Windows 11，Python 3.12 + openai SDK
- Prompt：「列出 10 座台灣名山，每座一行，附海拔（公尺）」
- 每次請求 `max_tokens=256`

### 10.2 單機基線（透過 LB，1 個請求）

| 指標 | 數值 |
|------|------|
| TTFT (首字時間) | ~150 ms |
| Generation 速度 | ~70 tok/s |
| 回應長度 | 256 tokens |
| 總耗時 | ~4 秒 |

### 10.3 4 併發（透過 LB）

| 指標 | 數值 |
|------|------|
| Wall time | ~12 秒 |
| Aggregate | ~168 tok/s |
| 每 request | ~42 tok/s |

### 10.4 32 併發（透過 LB，最終參數組）

**最終採用參數（最佳結果）：**

| 指標 | 數值 |
|------|------|
| Wall time | 9.17 秒 |
| Aggregate | **893 tok/s** |
| Total tokens | 8,192 (32 × 256) |
| 每 request | 28–30 tok/s |
| LB 分流 | 兩台 DGX 各分 16 個請求 |

### 10.5 參數實驗完整對照

我們試過多組參數，結果如下：

| 參數組 | Wall | Aggregate | 評估 |
|--------|------|-----------|------|
| **最終（最少參數）** | **9.17s** | **893 tok/s** | ✅ 最佳 |
| + `--enable-chunked-prefill` | 14.05s | 582 tok/s | ❌ -35% |
| + `--enable-flashinfer-autotune` | 13.60s | 602 tok/s | ❌ -33% |
| ChatGPT 建議完整組（max-len 65536 / max-num-seqs 20 / fastsafetensors） | 12.78s | 641 tok/s | ❌ -28% |
| 移除 `--reasoning-parser` | 9.20s | 890 tok/s | ✅ 持平且更穩定 |

**結論：** 對這個模型 + GB10，**參數越少越好**。vLLM 預設值已最佳化。

### 10.6 工具呼叫 (Tool Use) 測試

啟用 `--enable-auto-tool-choice --tool-call-parser qwen3_xml` 後：

```bash
# 測試用 prompt：What is the weather in Taipei?
# 帶 function definition: get_weather(location)
```

回應：

```json
{
  "finish_reason": "tool_calls",
  "tool_calls": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "arguments": "{\"location\": \"Taipei\"}"
    }
  }]
}
```

模型正確識別意圖、抽取參數、發出 function call。Claude Code、Cursor、Cline 等客戶端可正常運作。

---

## 11. 工具呼叫 (Tool Use) 設定

### 11.1 必要參數

vLLM 預設不啟用 tool use，必須加：

```bash
--enable-auto-tool-choice \
--tool-call-parser qwen3_xml
```

> 注意：`--tool-call-parser` 的有效值是 `qwen3_xml`（不是 `qwen3`）。`qwen3_xml` 是 XML 格式，`qwen3_coder` 才是給 Qwen3-Coder 用的。

### 11.2 為什麼需要 `--reasoning-parser` 反而壞事

Qwen3.6 模型預設會輸出 thinking 文本（內部推理過程）。`--reasoning-parser qwen3` 會把 thinking 與 final answer 分離，但：

1. thinking 文本可能很長（數百到數千 tokens）
2. Claude Code 等 client 不知道要等 thinking 完成
3. Client HTTP timeout 到了會主動斷線，產生 **HTTP 499**
4. 即使 200 OK，client 看到的可能是空內容

**結論：對 client 端應用，不要加 `--reasoning-parser`**。讓模型直接輸出最終答案。

### 11.3 常見錯誤與修正

| 錯誤訊息 | 原因 | 修正 |
|---------|------|------|
| `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser` | vLLM 沒開啟 tool use | 加 `--enable-auto-tool-choice --tool-call-parser qwen3_xml` |
| `400 invalid tool call parser: qwen3` | parser 名稱錯誤 | 改用 `qwen3_xml` 或 `qwen3_coder` |
| 請求長時間無回應 | 啟用 reasoning-parser，client 等不到 | 移除 `--reasoning-parser` |
| HTTP 499 (Client Closed Request) | 客戶端 timeout 過短 | 不啟用 reasoning-parser；或延長 client timeout |

### 11.4 為什麼 HTTP 499 會間歇性出現

```
學生 1 → 短 prompt → 思考 100 tokens → 答案 → 200 OK ✅
學生 2 → 長 prompt → 思考 2000 tokens → 30 秒後 client timeout → 499 ❌
```

啟用 `--reasoning-parser` 時，thinking 長度不可預測，導致「短的可、長的 timeout」這種間歇錯誤。關閉它後，回應時間穩定。

---

## 12. 監控與維運

### 12.1 日常健康檢查

**Jetson 端：**

```bash
# nginx 狀態
sudo systemctl status nginx

# LB 本身可達
curl http://xxx.yyy.zzz.a:8080/healthz

# 看分流分佈
sudo tail -f /var/log/nginx/access.log
```

**DGX 端（每台）：**

```bash
# vLLM 狀態
sudo systemctl status qwen36

# 即時 log
sudo journalctl -u qwen36 -f

# 重啟
sudo systemctl restart qwen36

# GPU 狀態
nvidia-smi
```

### 12.2 效能監控關鍵指標

| 指標 | 健康範圍 | 警示 |
|------|---------|------|
| nvidia-smi GPU 記憶體 | < 80% | > 90% 可能 OOM |
| vLLM 啟動時間 | 3–5 分鐘 | > 10 分鐘檢查硬碟 |
| LB HTTP 5xx 比率 | < 1% | > 5% 檢查後端 |
| 平均回應時間 | < 10 秒 | > 30 秒考慮加 DGX |
| 並發數 | < 32 | > 50 評估升級 |

### 12.3 定期維護

| 週期 | 任務 |
|------|------|
| 每天 | `journalctl -u qwen36 --since "24 hours ago" | grep -i error` |
| 每週 | `nvidia-smi` 確認 VRAM 沒漏 |
| 每月 | `apt update && apt upgrade` 安全性更新 |
| 每學期 | 測試 `systemctl restart` 自動啟動、檢查 ufw 規則 |

---

## 13. 故障排除速查

| 症狀 | 可能原因 | 處理 |
|------|---------|------|
| `nvidia-smi` 找不到 | 驅動過舊或 kernel 不對 | 升級 Driver ≥ 580；重啟到正確 kernel |
| vLLM 啟動報 `FileNotFoundError: 'ninja'` | flashinfer JIT 需要 ninja | `sudo apt install -y ninja-build && sudo systemctl restart qwen36` |
| vLLM 啟動 log 出現 `Ignoring invalid environment assignment 'export ...'` 且 `api_key=[None]` | systemd EnvironmentFile 不接受 `export` 語法 | env 檔用 `KEY=VALUE` 格式（無 export、無引號） |
| 修了 env 後 curl 仍 200（無 auth） | env 檔被 sudo 寫到 `/root/...` | 明確寫到 `/home/kghs/.qwen36_env`，`chown kghs:kghs` |
| curl 回 `401 Unauthorized` | API key 沒帶 / 不對 | 確認 `-H "Authorization: Bearer <VLLM_API_KEY>"` |
| curl 回 `502 Bad Gateway` | 後端 DGX 沒起 / 網路不通 | `journalctl -u qwen36`、檢查 ufw、檢查 LAN IP |
| curl 回 `504 Gateway Timeout` | 推論時間超過 600s | 改 `proxy_read_timeout` 調高，或縮短 `--max-model-len` |
| LB 全部請求都到同一台 | least_conn 沒生效 | `sudo nginx -t && sudo systemctl reload nginx` |
| nginx error log 出現 `upstream timed out` | DGX 沒回應 | DGX 端 `systemctl status qwen36` |
| Claude Code 出現 `API Error: 400 "auto" tool choice` | vLLM 沒開 tool use | 加 `--enable-auto-tool-choice --tool-call-parser qwen3_xml` |
| Claude Code 出現 `API Error: 400 invalid tool call parser` | parser 名稱錯誤 | 改用 `qwen3_xml` |
| 學生說「用一段時間就 499」 | reasoning-parser 啟用，client timeout | **移除 `--reasoning-parser qwen3`** |
| 兩台 DGX 都被 LB 標記 down | 防火牆擋住 Jetson | DGX 上執行 `sudo ufw allow from xxx.yyy.zzz.0/24 to any port 8000` |
| ufw 把自己 SSH 鎖住 | `default deny` 在 SSH allow 之前 | 用 IPMI/BMC 登入執行 `sudo ufw allow 22/tcp` |

---

## 14. 附錄：常用指令

### 14.1 連線

```bash
ssh kghsai@xxx.yyy.zzz.a          # SSH 進 Jetson（LB）
ssh kghs@xxx.yyy.zzz.b             # SSH 進 DGX #1
ssh kghs@xxx.yyy.zzz.c             # SSH 進 DGX #2
```

### 14.2 Jetson (LB)

```bash
sudo systemctl status nginx
sudo nginx -t && sudo systemctl reload nginx   # 改設定後
sudo tail -f /var/log/nginx/access.log
sudo tail -f /var/log/nginx/error.log
```

### 14.3 DGX Spark (推論節點)

```bash
sudo systemctl status qwen36
sudo journalctl -u qwen36 -f
sudo systemctl restart qwen36
nvidia-smi
sudo ufw status verbose
```

### 14.4 透過 LB 呼叫

```bash
# 列出模型
curl -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://xxx.yyy.zzz.a:8080/v1/models

# 聊天
curl -X POST http://xxx.yyy.zzz.a:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <VLLM_API_KEY>" \
  -d '{"model":"nvidia/Qwen3.6-35B-A3B-NVFP4","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

### 14.5 Python SDK

```python
from openai import OpenAI
client = OpenAI(
    api_key="<VLLM_API_KEY>",
    base_url="http://xxx.yyy.zzz.a:8080/v1",
)
r = client.chat.completions.create(
    model="nvidia/Qwen3.6-35B-A3B-NVFP4",
    messages=[{"role": "user", "content": "hi"}],
)
print(r.choices[0].message.content)
```

### 14.6 完整測試 vLLM 設定是否生效

```bash
# 確認 max_model_len = 262144
curl -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://xxx.yyy.zzz.a:8080/v1/models | python3 -m json.tool

# 確認 tool call 啟用
curl -X POST http://xxx.yyy.zzz.a:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <VLLM_API_KEY>" \
  -d '{
    "model":"nvidia/Qwen3.6-35B-A3B-NVFP4",
    "messages":[{"role":"user","content":"What is the weather in Taipei?"}],
    "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}],
    "tool_choice":"auto","max_tokens":1024
  }'
# 預期看到 tool_calls 陣列包含 get_weather function
```

---

## 15. 部署 checklist（給其他學校複用）

部署前請逐項確認：

- [ ] 設備到齊：DGX × 2 + Jetson × 1 + 10GbE 交換器
- [ ] 每台設備設定固定 LAN IP
- [ ] SSH 互通（管理機可 SSH 到所有節點）
- [ ] DGX `nvidia-smi` 看到 GB10，Driver ≥ 580
- [ ] DGX 設定 ufw，**先 allow SSH 再 default deny**
- [ ] DGX 灌好 Python 3.12 + uv + vLLM nightly + flashinfer
- [ ] DGX 下載模型到 `~/models/Qwen3.6-35B-A3B-NVFP4`
- [ ] DGX 設定 `~/.qwen36_env`（兩台 API_KEY 一致）
- [ ] DGX 啟動 systemd 服務，`systemctl status` 顯示 active
- [ ] Jetson 安裝 nginx + 設定 LB
- [ ] 從管理機測試 `curl http://xxx.yyy.zzz.a:8080/v1/models` 成功
- [ ] 32 併發 benchmark 達到 aggregate ≥ 800 tok/s
- [ ] Tool call 測試成功（返回 tool_calls 陣列）
- [ ] **不要啟用 `--reasoning-parser`**，避免 499 錯誤
- [ ] 學生端設定：base URL 為 `http://xxx.yyy.zzz.a:8080/v1`

---

## 16. 參考資料

- vLLM Recipe：<https://recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B>
- Qwen3.6 NVFP4 on HF：<https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4>
- vLLM 官方文件：<https://docs.vllm.ai>
- vLLM Nightly Wheels：<https://wheels.vllm.ai/nightly>
- FlashInfer：<https://github.com/flashinfer-ai/flashinfer>
- nginx upstream 模組：<https://nginx.org/en/docs/http/ngx_http_upstream_module.html>
- NVIDIA Jetson Orin NX：<https://developer.nvidia.com/embedded/jetson-orin>
- NVIDIA DGX Spark：<https://www.nvidia.com/en-us/data-center/dgx-spark/>

---

## 17. 授權與聲明

本手冊以 **CC BY-SA 4.0** 授權釋出，歡迎其他學校複製、修改、轉發。

內含之硬體建議、API 金鑰、密碼範例僅供教學示範，實際部署時請：
- 改用 SSH key 認證
- API key 用 `openssl rand -hex 32` 自行產生
- 不要將本檔 commit 至公開版本控制
- DGX 不應有公網路由，防火牆須阻擋非 LAN 來源
