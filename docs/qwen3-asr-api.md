# Qwen3-ASR / OpenAI 相容語音轉錄接口

`llama-manager` 除了原有的本機 `whisper.cpp` CLI（GGML `.bin`）外，亦可在「語音轉錄」及工作台管線切換為 **Qwen3-ASR / OpenAI 相容 API**（呼叫 `POST /v1/audio/transcriptions`），且**不引入任何 CUDA、ROCm、PyTorch、vLLM 或 ONNX Runtime 客戶端相依**，可同樣運作於 **Intel iGPU（Vulkan）** 與 **AMD GPU（Vulkan）**（以及 CPU／macOS／Linux）。

---

## 1. 支援的後端型態

| 後端 | 時間軸支援 | 說明 |
| --- | --- | --- |
| **`llama-server`（Vulkan GGUF + `--mmproj`）** | 純文字（`json`） | `llama.cpp` 上游只接受 `response_format=json`；本程式在「自動偵測」或「FFmpeg 靜音切段」模式下，會先用 FFmpeg `silencedetect` 切出語音區間，逐段辨識並組成完整 SRT。 |
| **`qwen3-asr.cpp` HTTP server（含 ForcedAligner）** | 端點原生時間軸 | 若啟用對齊模型，可直接回傳 `verbose_json` 或 `srt`。 |
| **`qwen-asr-serve` / vLLM / ForcedAligner Wrapper** | 視是否掛載 `Qwen3-ForcedAligner-0.6B` | 有對齊器時直接輸出 `verbose_json`（`segments`／`words`）或 `srt`；裸跑僅回純文字時，本程式會自動切換為 FFmpeg 靜音切段。 |
| **標準 OpenAI Whisper API / `faster-whisper-server` / Groq** | 端點原生時間軸 | 支援 `verbose_json` 與 `srt` 分段合併。 |
| **inferzero `serverz`（Intel Level Zero）** | 段落級（無字級時間） | Qwen3-ASR 以每段最多 240 秒、切在停頓點的方式回傳 `segments`；`srt` 會在段內平均分配時間。**TXT 模式**不需要時間軸，適合用 inferzero；**SRT 模式**建議改用 whisper.cpp。 |

### 輸出格式路由（本程式）

| 輸出格式 | 引擎 | 行為 |
| --- | --- | --- |
| **SRT** | whisper.cpp | 強制使用 `whisper-cli`，取得準確時間軸 |
| **TXT** | Qwen3-ASR API（inferzero 或 llama.cpp） | 只請求 `response_format=json`，串接文字寫入 `.txt`；不產 SRT、不做靜音切段 |
| TXT，但 Qwen3-ASR 未設定 | whisper.cpp | 內部先產 SRT，再只輸出 `.txt` |

---

## 2. 在 Intel iGPU / AMD GPU 上啟動 Vulkan `llama-server`

先用 Vulkan build 的 `llama-server` 列出裝置索引（雙顯卡機器上，例如內顯 Intel UHD/Arc 與獨顯 AMD Radeon，各自會有對應的 `Vulkan0`、`Vulkan1`）：

```powershell
llama-server.exe --list-devices
```

若要同時用「工作台」的**本地 `llama-server`（預設 port `8080`）做字幕翻譯**，並用另一個 Vulkan `llama-server` 跑 **Qwen3-ASR（建議 port `8081`）**：

```powershell
# Intel iGPU（例如 Vulkan0）或 AMD GPU（例如 Vulkan0 / Vulkan1）
llama-server.exe ^
  -m C:\AI\models\asr\Qwen3-ASR-1.7B-Q8_0.gguf ^
  --mmproj C:\AI\models\asr\Qwen3-ASR-1.7B-mmproj.gguf ^
  --device Vulkan0 ^
  -ngl 99 ^
  -c 4096 ^
  --host 127.0.0.1 ^
  --port 8081
```

> 若只執行「語音轉錄」或工作台翻譯改選「遠端 API」，ASR 伺服器也可用 `8080`；但若翻譯同時選「模型伺服器（本地 llama-server）」且兩者指向同一本機連接埠，介面與管線會在啟動前主動攔截並提示改用不同連接埠（例如 `8081`）。

在 `llama-manager` → **語音轉錄** 中設定：
1. 轉錄引擎選 **Qwen3-ASR / OpenAI 相容 API**。
2. `Base URL` 填 `http://127.0.0.1:8081/v1`。
3. `模型名稱` 填 `qwen3-asr`（或實際載入的模型 ID），可按「測試連線」驗證 `/models` 或 `/health`。
4. 本機端點 `API Key 變數` 與 `Session Key` 皆可留空。

---

## 3. 時間軸模式與長音訊分段機制

Qwen3-ASR 本體（`0.6B`／`1.7B`）不直接在解碼器輸出時間戳，時間軸來源由 **時間軸模式** 控制：

1. **自動偵測（`auto`，預設）**
   - 先請求 `verbose_json`（失敗時退回 `srt`）。
   - 若端點回傳 `segments`、`words`／`timestamps` 或有效 SRT，直接以此產出時間軸；長檔則按「分段上限（預設 **240 秒**）」切塊轉錄並平移毫秒時間戳合併（避開 `Qwen3-ForcedAligner-0.6B` 約 300 秒／5 分鐘的單次上限與 HTTP 體積限制）。
   - 若端點拒絕非 `json` 格式（例如 `llama-server` 回報 `Only 'json' response_format is supported`）或只回傳純文字 `{"text": "..."}`，**不偽造假時間軸**，而是自動切換為 **FFmpeg `silencedetect` 靜音切段** 逐句送辨識再組成 SRT。
2. **僅使用端點時間軸（`server`）**
   - 嚴格要求伺服器回傳帶時間軸的 `verbose_json` 或 `srt`。若端點只回純文字，該檔明確失敗並提示原因。
3. **強制 FFmpeg 靜音切段（`silence`）**
   - 略過格式探測，直接以 `ffmpeg -af silencedetect` 切出有聲片段（預設門檻 `-35.0 dB`、最短靜音 `0.4 秒`、單句上限 `25.0 秒`），再逐段送 `response_format=json` 取得純文字並組成 SRT。此模式最適合直接對接 Vulkan `llama-server`。

---

## 4. 安全性與設計細節

- **API Key 不寫入 `config.json`**：只儲存環境變數名稱（`api_key_env`），或使用僅存在於記憶體的 Session API Key。
- **不送出 `prompt` 表單欄位**：避免 `llama.cpp` #33075 中 Qwen3-ASR 將 OpenAI `prompt` 當成音訊前文原樣回顯的問題。
- **自動清理 Qwen3-ASR 前綴標記**：若伺服器回傳未清除的 `language Japanese<asr_text>...` 標記，client 端會自動剝離。
- **Commit Gate 保護**：取消（Stop）會立即關閉進行中的 HTTP client 並清理暫存 WAV/FLAC 檔，絕不覆蓋既有完整 `.srt`。
