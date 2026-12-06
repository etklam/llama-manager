# llama.cpp Manager 使用手冊

本文件說明日常操作：如何啟動模型、轉錄影音、翻譯字幕、使用工作台管線，以及遇到問題時要看哪裡。

安裝 Python、編譯／取得 `llama-server`、`whisper-cli`、FFmpeg 與下載模型的完整步驟，請先看 [README.md](README.md)。本文件假設你已經完成安裝，或已取得可執行的工具與模型。

- 介面設計與色票：[DESIGN.md](DESIGN.md)
- 漫畫 OCR／翻譯（Beta）細節：[docs/manga-ocr-vulkan.md](docs/manga-ocr-vulkan.md)
- Qwen3-ASR / OpenAI 相容語音轉錄：[docs/qwen3-asr-api.md](docs/qwen3-asr-api.md)
- 產品定位與使用情境：[PRODUCT.md](PRODUCT.md)

---

## 目錄

1. [快速開始](#1-快速開始)
2. [介面總覽](#2-介面總覽)
3. [首次設定](#3-首次設定)
4. [工作流程](#4-工作流程)
   - [啟動本地 llama-server](#41-啟動本地-llama-server)
   - [只做語音轉錄](#42-只做語音轉錄)
   - [網址音訊 → 逐字稿](#43-網址音訊--逐字稿)
   - [只翻譯字幕或文字](#44-只翻譯字幕或文字)
   - [工作台：轉錄 → 翻譯](#45-工作台轉錄--翻譯)
   - [漫畫 OCR／翻譯（Beta）](#46-漫畫-ocr翻譯beta)
5. [翻譯後端](#5-翻譯後端)
6. [輸出與資料位置](#6-輸出與資料位置)
7. [設定檔](#7-設定檔)
8. [執行狀態、取消與資料保護](#8-執行狀態取消與資料保護)
9. [故障排除](#9-故障排除)
10. [開發與測試](#10-開發與測試)
11. [已知限制](#11-已知限制)

---

## 1. 快速開始

### Windows

在專案根目錄雙擊 `start.bat`，或執行：

```powershell
.\.venv\Scripts\python.exe llama_manager.py
```

`start.bat` 會優先使用專案內的 `.venv\Scripts\python.exe`；找不到時才使用 PATH 上的 `python`。缺少依賴時會嘗試用 `uv pip` 或 `pip` 安裝。

### macOS／Linux

```bash
python3 llama_manager.py
```

若使用虛擬環境，先啟用 `.venv`，或用 `.venv/bin/python llama_manager.py` 啟動。

### 最短成功路徑

只想先看到一次輸出，建議依序做：

1. 開啟程式，若出現「首次設定精靈」，先指定 `llama-server`、`whisper-cli`、FFmpeg、ffprobe、模型目錄。
2. 到「伺服器設定」選擇文字模型，按「啟動伺服器」，等日誌顯示模型載入完成。
3. 到「工作台」，把一個短 `.srt` 拖進待處理清單，目標語言選 `zh-tw - Traditional Chinese`，按「開始處理」。
4. 成功後在來源檔旁找到 `*_Traditional Chinese.srt`；管線成功的檔案會移到「已完成」。

只做轉錄不需要翻譯用的 llama-server（`whisper.cpp` 使用本機 CLI，`Qwen3-ASR API` 連向外部或獨立埠位的轉錄服務）；只做字幕翻譯需要 LLM 後端；工作台管線需要轉錄引擎與 LLM 兩者。

---

## 2. 介面總覽

左側導覽列分為三個群組、六個工作區：

| 畫面 | 用途 |
| --- | --- |
| 工作站主頁 (`Ctrl+1`) | 同時啟停／切換本地 LLM (`:8080`) 與本地 ASR (`:8081`) 伺服器、套用 preset、查看 RAM/CPU、拖放快速進入流程 |
| 管線（轉錄→翻譯）(`Ctrl+2`) | 一鍵執行「轉錄 → 翻譯」管線；支援多欄位狀態、失敗重試與開輸出資料夾 |
| 語音轉錄 (`Ctrl+3`) | 本機影音 → SRT；貼上影片網址 → 音訊、TXT 與 SRT |
| 字幕翻譯 (`Ctrl+4`) | 翻譯 `.srt`／`.txt`，支援標準翻譯／全文理解與進階參數折疊區 |
| 漫畫翻譯 Beta (`Ctrl+5`) | 圖片 → OCR → 可縮放預覽與人工校正 → 本地翻譯（模型與 Vulkan 設定可收合） |
| 引擎與設定 (`Ctrl+6`) | 外部工具檢查、LLM/DFlash/遠端 API 設定檔、ASR 引擎與靜音切段參數、介面縮放與通知 |

### 固定狀態列

視窗頂部**永遠顯示**：

- **雙模型狀態膠囊**：LLM（`:8080` 或遠端 API）與 ASR（`:8081`、外部 API 或 whisper CLI），點擊可直接跳回「工作站主頁」。
- 目前執行中的工作：檔名、進度、速率、ETA。
- 主題切換與日誌按鈕。

不論切到哪個畫面，都看得到同一份狀態。

### 執行日誌

底部「執行日誌」抽屜集中所有子系統的訊息（高度可拖曳調整）：

- 可依頻道篩選：應用、LLM伺服器、ASR伺服器、管線、轉錄、翻譯、漫畫。
- 支援「僅警告／錯誤」快速過濾與關鍵字即時搜尋。
- 支援一鍵「複製」、匯出 `.log` 檔案，或「另開視窗」放到第二螢幕。
- 折疊時若有新的 WARNING／ERROR，會在標題列顯示累計數量。

### 快捷鍵

| 快捷鍵 | 動作 |
| --- | --- |
| `Ctrl+1` … `Ctrl+6` | 切換六個工作區（macOS 自動對應 `Cmd`） |
| `Ctrl+L` | 展開／收起執行日誌 |
| `Ctrl+Shift+T` | 深色／淺色主題 |

主題、減少動態等偏好會寫入 `config.json` 的 `ui` 區段。

---

## 3. 首次設定

第一次啟動且沒有 `config.json` 時，程式會開啟「首次設定精靈」。日後可從「伺服器設定」右上角的「設定精靈」重新開啟。

精靈會收集：

- 用途：只做轉錄／本地字幕翻譯／遠端 API。
- 文字模型目錄（GGUF）。
- Whisper 模型目錄（GGML `.bin`）。
- `llama-server`、`whisper-cli`、`ffmpeg`、`ffprobe` 路徑。

設定精靈只負責既有工具的選擇與檢查，不會自動下載模型或工具。模型與執行檔仍需自行準備。

### 目錄建議

- 文字模型：`model_dir` 內的 `.gguf`；程式啟動與切換畫面時會掃描並加入清單。
- Whisper 模型：`whisper.model_dir` 內的 `.bin`；在「語音轉錄」按「重新掃描」。
- 工具：可以在 GUI 選完整路徑，也可以留空讓 FFmpeg／ffprobe 使用 PATH。`llama-server` 與 `whisper-cli` 若只填 bare command，會由 `Popen` 依 PATH 解析。

> 文字 GGUF 與 Whisper GGML `.bin` 是不同格式，不能互換。

---

## 4. 工作流程

### 4.1 啟動本地 llama-server

1. 到「伺服器設定」。
2. 在「模型」選擇 `.gguf`；模型目錄可即時切換並重新掃描。
3. 需要調整效能時，打開「效能參數」使用 preset：
   - **翻譯**：16K context、3 slots、512 batch。
   - **對話**：32K context、2 slots。
   - **128K 長上下文**：128K context、1 slot。
4. 按「啟動伺服器」。
5. 狀態列變為執行中後，到「字幕翻譯」或「工作台」開始工作。

preset 會同步「字幕翻譯」的 Workers 到相同 slot 數。實際 workers 仍會在每次翻譯前依 `/props` 回報的 slot 數再夾一次。

**DFlash** 是選用加速；需使用支援相關參數的 llama-server 與相容 draft 模型。不確定時保持關閉。

#### 模型切換

伺服器執行中再選另一個模型並按「切換模型」時，程式會先停止舊 process、等待結束，再啟動新模型。這一步會等待 OS 回收 process，可能暫停數秒。

#### 伺服器意外結束

若 llama-server 自行崩潰，資源監控會偵測到並重設狀態列與按鈕，並在日誌留下錯誤。按「停止」不會再假裝停止一個已不存在的 process。

---

### 4.1b 雙本機引擎：llama.cpp 與 inferzero

本程式同時支援兩種本機引擎，**每台機器在「主頁 → 本機 LLM」手動選一次**：

| 引擎 | 適用 | 設定 |
| --- | --- | --- |
| **llama.cpp（Vulkan）** | AMD／NVIDIA／Intel 都可；通用 GGUF | 設定 `llama-server` 路徑；支援 KV 快取、FlashAttention、DFlash |
| **inferzero（`serverz`）** | **僅 Intel GPU**（Level Zero）；模型限 Qwen3.5/3.6/3.8、Gemma 4、DeepSeek-V4.1 Flash 等 | 設定 `serverz.exe` 路徑；可調 `--gpus`、`--fit`、`--budget`、`--fast`、`--npu`、expert/prefix cache |

- 兩者使用相同連接埠設定（LLM `8080`、ASR `8081`）。
- inferzero 只接受自己的旗標；本程式不會把 `-ngl`、`--flash-attn`、KV 快取等 llama.cpp 參數送給它。
- inferzero 不支援的 GGUF 會明確失敗；此時把引擎切回 llama.cpp 即可。
- 切換引擎需要重新啟動 LLM 伺服器；主頁會顯示提示。
- ASR 引擎預設跟隨 LLM 引擎，也可在「主頁 → 本機 ASR」單獨覆寫。

---

### 4.2 只做語音轉錄

**先選輸出格式**（「轉錄選項 → 輸出格式」）：

| 輸出格式 | 使用的引擎 | 結果 |
| --- | --- | --- |
| **SRT（需時間軸）** | **whisper.cpp** | 精確字幕時間；不使用 Qwen3-ASR API |
| **TXT（逐字稿）** | Qwen3-ASR API（inferzero 或 llama.cpp） | 只輸出純文字 `.txt`；不產 SRT、不做靜音切段 |
| TXT 但 Qwen3-ASR 未設定 | whisper.cpp | 內部仍產生 SRT，只輸出 `.txt` |

1. 到「語音轉錄」。
2. 在「轉錄後端與設定」選擇 **轉錄引擎**，兩者共用下方的 **FFmpeg／ffprobe**（留空代表 PATH）與 **語言**（日文選 `ja - Japanese`；`auto` 交由模型自動偵測）：

#### 模式 A：whisper.cpp（本機 CLI，預設）

- 設定 `whisper-cli` 路徑。
- 設定 Whisper 模型目錄並按「重新掃描」，選擇轉錄模型（例如 `kotoba-whisper-v2.0`）。
- 調整執行緒數。
- 長音訊可勾選「Chunk long audio (30 min, anti-repeat)」。

#### 模式 B：Qwen3-ASR / OpenAI 相容 API

適合在 **Intel iGPU（Vulkan）** 或 **AMD GPU（Vulkan）** 上透過 `llama-server`（載入 `Qwen3-ASR-*-GGUF` + `--mmproj`）、`qwen3-asr.cpp`、`qwen-asr-serve` 或遠端 OpenAI `/v1/audio/transcriptions` 端點進行轉錄；不需設定 `whisper-cli` 或 `.bin` 模型，也不需安裝 PyTorch／CUDA。

- **Base URL**：預設 `http://127.0.0.1:8081/v1`（貼上 `/v1/audio/transcriptions` 或 `/audio/transcriptions` 會自動整理）。若工作台同時用本地 `8080` 的 `llama-server` 做翻譯，ASR 請改用不同連接埠（如 `8081`）。
- **模型名稱**：例如 `qwen3-asr` 或 `Qwen/Qwen3-ASR-1.7B`，按 **測試連線** 會非阻塞檢查 `/models`（404 時改查 `/health`）並填入偵測到的模型清單。
- **時間軸模式**：
  - `自動偵測（支援時取時間軸，否則靜音切段）`（預設）：優先向端點請求 `verbose_json` → `srt`；若端點僅支援純文字（例如 `llama-server` 回報 `Only 'json' response_format is supported` 或只回 `{"text": ...}`），不偽造假時間軸，自動切換為 **FFmpeg `silencedetect` 靜音切段** 逐段送辨識並組成 SRT。
  - `僅使用端點時間軸（需 ForcedAligner／SRT）`：嚴格要求端點回傳帶時間軸的 `verbose_json` 或 `srt`，否則失敗。
  - `強制 FFmpeg 靜音切段（適用 llama-server）`：跳過格式探測，直接用 FFmpeg 靜音切段搭配 `response_format=json` 產出 SRT。
- **回傳格式**：`自動（verbose_json → srt）`、`verbose_json`、`srt` 或 `json（純文字＋靜音切段）`。
- **API Key 變數**／**Session Key**：本機端點可皆留空。環境變數名稱會存入設定檔，實際金鑰可暫存於本次執行的 Session Key（不寫入 `config.json`）。
- **進階 API 與靜音切段設定**（折疊區塊）：
  - **分段上限（秒）**：預設 `240` 秒（4 分鐘，避開 `Qwen3-ForcedAligner` 300 秒上限及 HTTP 體積限制）。
  - **每請求逾時（秒）**：預設 `300`。
  - **靜音門檻（dB）**／**最短靜音（秒）**／**單句上限（秒）**：預設 `-35.0 dB`、`0.4s`、`25.0s`。
  - **上傳音訊格式**：`wav`（預設）或 `flac`（經 FFmpeg 壓縮減小網路上傳量）。
  - **Proxy（非本機）**：本機 loopback 位址（`127.0.0.1`、`localhost`、`::1`）會自動略過系統 Proxy。

Vulkan `llama-server`（Intel iGPU／AMD GPU）啟動範例（先以 `--list-devices` 確認 `Vulkan0`／`Vulkan1`）：

```powershell
llama-server.exe -m Qwen3-ASR-1.7B-Q8_0.gguf --mmproj Qwen3-ASR-1.7B-mmproj.gguf --device Vulkan0 -ngl 99 -c 4096 --host 127.0.0.1 --port 8081
```

更多細節與各類後端對照見 [docs/qwen3-asr-api.md](docs/qwen3-asr-api.md)。

3. 把音訊／影片拖進清單，或按「加入資料夾」遞迴加入子目錄。
4. 按「開始轉錄」。

支援的媒體副檔名：`.wav`、`.mp3`、`.flac`、`.ogg`、`.opus`、`.m4a`、`.aac`、`.wma`、`.mp4`、`.mkv`、`.avi`、`.mov`、`.wmv`、`.webm`、`.ts`。

#### 跳過已有 SRT

勾選「略過已有 SRT 的檔案」後：

- 加入資料夾時會先過濾。
- 開始轉錄前會再檢查一次，避免掃描後才出現的 SRT 被覆蓋。

#### 長音訊分段（whisper.cpp 模式）

勾選「Chunk long audio (30 min, anti-repeat)」後：

- 先用 ffprobe 探測時長。
- 30 分鐘以下維持單次轉錄。
- 超過 30 分鐘切成 30 分鐘 chunk，各自轉錄後合併時間軸。
- 尾端若只剩不到 5 秒，會併回前一段，避免 whisper 對極短音訊回報失敗。

（`Qwen3-ASR API` 模式改由「進階 API 與靜音切段設定」中的「分段上限（秒）」或靜音切段自動處理長音訊。）

轉錄成功才會原子提交同名 `.srt`；取消或失敗不會破壞既有字幕。

---

### 4.3 網址音訊 → 逐字稿

1. 到「語音轉錄」下方的「網址 → 逐字稿（yt-dlp）」。
2. 每行貼一個 http／https 影片網址。
3. 選擇輸出資料夾（預設在使用者資料目錄的 `downloads`）。
4. 按「下載音訊並轉錄」。

網址轉錄共用下方「轉錄後端與設定」所選的引擎（`whisper.cpp` CLI 或 `Qwen3-ASR / OpenAI 相容 API`）及「停止」按鈕；選用 API 模式時不需設定 `whisper-cli` 或 `.bin` 模型。

每個網址會產生：

- 原始音訊（例如 `.m4a`、`.webm`、`.opus`）。
- UTF-8 `.txt` 逐字稿。
- 有時間軸的 `.srt`。

檔名包含標題與來源 ID。下載固定使用 `bestaudio[vcodec=none]`，只抓純音訊串流；不支援播放清單、未結束直播，也不提供 cookies 匯入。YouTube 需要 Deno 或 Node.js；缺少時請先安裝並重新啟動程式。

「停止」會取消下載與轉錄。已下載的音訊與 `.part` 檔會保留，下次可續傳或重用。勾選「略過已有 SRT」時，重跑會重用既有音訊與字幕並重新產生 TXT。

---

### 4.4 只翻譯字幕或文字

1. 到「字幕翻譯」。
2. 按「選擇檔案」或拖入 `.srt`／`.txt`。
3. 選目標語言（預設 `zh-tw - Traditional Chinese`）。
4. 選擇「LLM 連線」：本地 llama-server 或遠端 API。
5. 不勾「覆寫原檔」時另存新檔；勾選時覆寫輸入檔。
6. 按「開始翻譯」。

#### 輸出命名

- 不覆寫：`原名_<Target Language>.srt`，例如 `movie_Traditional Chinese.srt`。
- 覆寫：直接取代原檔。
- `.txt` 走全文翻譯，一次 request；超過 context window 會明確失敗，不截斷。

#### 翻譯模式

- **標準翻譯**：批次翻譯，檔案內完全相同文字只翻一次再回填。
- **全文理解翻譯**：先按時間順序讀完整份 SRT，整理人物、術語、語氣與不確定點，再把背景與附近原文放進每批翻譯。只適用 SRT；TXT 會自動走標準全文路徑。

全文理解模式可能發出多個分析／合併 request；不是永遠只呼叫一次模型。分析失敗、取消或翻譯不完整時不會寫入輸出。

#### 進階生成設定

打開「進階生成設定」：

| 選項 | 預設 | 說明 |
| --- | --- | --- |
| 批次行數 | 15 | 每次 request 的 cue 數 |
| 溫度 | 0.2 | 生成隨機度 |
| 最大輸出 tokens | 16384 | 上限；實際會按批次大小縮小 |
| 並發數 | 3 | 本地模式會被 server slot 數限制 |
| 快速模式 | 開 | 只輸出 `translation`；關閉則要求 `step1` 直譯與 `step2` 意譯 |
| 翻譯模式 | 標準翻譯 | 標準或全文理解 |

另在「引擎與設定 → LLM 與遠端 API → 本機 LLM 伺服器」有 **「翻譯時停用 thinking（推理）」** 勾選。開啟後本機翻譯 request 會傳 `chat_template_kwargs.enable_thinking=false`，Qwen3.5／Gemma 4 等預設會先思考的模型可因此省下數百個 reasoning tokens；只影響本機翻譯請求，毋須重啟 LLM 伺服器（遠端 profile 不會送出此欄位）。

開始翻譯時，檔案清單、語言、覆寫選項、模型／端點與生成設定會凍結成該輪的 Run Snapshot。執行中改設定只影響下一輪。

#### 來源語言

「來源語言」選單目前只用於 Whisper 轉錄；字幕翻譯的 prompt 不把 Source 當成明確來源語言指令。模型主要依原文內容判斷。

---

### 4.5 工作台：轉錄 → 翻譯

「工作台」是一次處理多個媒體或字幕的地方。轉錄階段共用「語音轉錄」頁選定的轉錄引擎（`whisper.cpp` 或 `Qwen3-ASR API`），下方會顯示目前使用的轉錄後端與翻譯後端。

1. 把影音檔、`.srt` 或 `.txt` 拖進「待處理」。
2. 設定：
   - 轉錄模型（只有媒體檔且使用 `whisper.cpp` 時需要；切換為 `Qwen3-ASR API` 時此下拉選單會停用，也不檢查 `whisper-cli`）。
   - 來源語言（轉錄用）。
   - 目標語言。
   - 翻譯模式。
   - 是否「覆寫原檔」。
3. 按「開始處理」。

行為：

- 媒體檔：先依選定轉錄引擎（Whisper 或 Qwen3-ASR API）產生 SRT，再翻譯該 SRT。
- `.srt`／`.txt`：跳過轉錄，直接翻譯。
- 成功檔案移到「已完成」。
- 失敗檔案留在「待處理」，日誌保留原因。
- 「清空」同時清空待處理與已完成。

本地翻譯模式下，工作台會先確認翻譯用 `llama-server` 已啟動；遠端 API 模式不需要本地翻譯 server。若同時使用 **Qwen3-ASR API** 與 **本地翻譯 `llama-server`** 且佇列含影音檔，兩者不能指向同一個本機連接埠（例如不可同時連 `127.0.0.1:8080`），請將 ASR 端點開在獨立連接埠（例如 `8081`），否則啟動前會主動提示連接埠衝突。

管線開始前會做一次 preflight。本地 server 若仍在載入模型（503）或暫時連不上，會在大約 120 秒內顯示「Waiting for llama-server」並重試；準備好就自動繼續。

Stop 會取消目前轉錄（API 模式會立即關閉進行中的 HTTP client）；翻譯期間則會在目前的 HTTP request 返回後停止，不發布未完成輸出。

---

### 4.6 漫畫 OCR／翻譯（Beta）

> Beta：功能可能失敗或產生不準確內容，請人工核對輸出。沒有消字、嵌字、PDF／CBZ 或翻譯後圖片。

前置條件：

- 一個支援 Vulkan 的 llama-server 執行檔。
- OCR GGUF 與**同版本匹配**的 mmproj。
- 翻譯用文字 GGUF。
- 圖片：PNG／JPEG／WEBP，單檔 ≤ 64 MiB、≤ 24MP、任一邊 ≤ 16000px。

操作：

1. 到「漫畫 OCR／翻譯 Beta」。
2. 選 llama-server 執行檔，按「枚舉／診斷」選擇 Vulkan device。
3. 選 OCR 模型、對應 mmproj、翻譯模型。
4. 設定 OCR／翻譯的 context、tokens、temperature。
5. 加入圖片或資料夾，確認頁序與分組。
6. 選擇模式：
   - 只做 OCR。
   - OCR 後翻譯。
   - 重用 OCR 翻譯（校正後重新翻譯）。
7. 按「執行」。

#### 校對與續跑

- 點選頁面可預覽；預覽縮放不影響 OCR 輸入。
- 編輯器以空行分段；可剪貼調整段落。
- 「儲存校正」會保留 raw OCR，增加 revision，並使該文件譯文失效。
- 「無文字」需要人工確認。
- 每頁與每批翻譯都有 checkpoint；重新啟動後按「載入工作記錄」選 `manga-job.json`，再按「續跑／重試失敗」。
- 輸出目錄必須先設定；空白不會啟動，避免寫到目前工作目錄。
- 單張圖片遺失／無法讀取只會將該頁標為 failed，不會中止其他頁。
- 不完整文件只會發布帶缺漏標記的 `.partial` 譯文。

輸出結構與驗證細節見 [docs/manga-ocr-vulkan.md](docs/manga-ocr-vulkan.md)。

---

## 5. 翻譯後端

「字幕翻譯」的「LLM 連線」是全域翻譯後端選擇；工作台管線共用同一個選擇。

### 5.1 本地 llama-server

- 使用本程式啟動的 llama-server。
- 啟動前讀 `/props`：
  - 確認 server 可達。
  - 取得 slot 數，必要時把 Workers 夾到 slot 數。
  - 取得 per-request context，供全文分段使用。
- 本機 probe 與 HTTP client 使用 `trust_env=False`，避免系統 `HTTP_PROXY` 攔截 localhost。
- 若 `server.host` 設定為明確的 LAN 位址，client URL 會使用該位址；`0.0.0.0`／loopback 仍走 `localhost`。

### 5.2 遠端 OpenAI 相容 API

在「LLM 連線」選「遠端 API」，按「設定…」管理 profile：

- 名稱。
- Base URL；貼上 `/v1/chat/completions` 或 `/chat/completions` 會自動整理。
- 模型名稱。
- API Key 環境變數名稱。
- Proxy（可留空）。
- 並發數（1–16）。

憑證規則：

- `config.json` **不存金鑰**，只存環境變數名稱。
- 在 profile 對話框輸入的 Session API Key 只存在本次執行記憶體，優先於環境變數。
- 按「清除」可移除本次 Session key；單純編輯名稱或模型不會清掉金鑰。

遠端模式不做 llama-server `/props` probe，也不依 slot 夾 workers；啟動前只檢查 base URL、模型與金鑰是否齊全。

遠端 provider 不一定支援 llama.cpp 專屬的 `chat_template_kwargs` 或 strict JSON Schema。Story Context 分析會對遠端停用這些控制；若 provider 仍拒絕參數，會移除控制後重試一次。

---

## 6. 輸出與資料位置

### 使用者資料目錄

設定、模型清單與下載音訊預設放在：

| 平台 | 位置 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\llama-manager` |
| macOS | `~/Library/Application Support/llama-manager` |
| Linux | `$XDG_DATA_HOME/llama-manager`，未設定時 `~/.local/share/llama-manager` |

主要檔案：

```text
config.json                 # 使用者設定
models/llm/                 # 預設文字 GGUF 目錄
models/whisper/             # 預設 Whisper GGML 目錄
tools/llama/bin/            # 預設 llama-server 目錄
downloads/                  # 網址音訊與逐字稿預設輸出
```

### 字幕輸出

- 不覆寫：`<stem>_<Target Language><suffix>`。
- 覆寫：原檔路徑。
- 管線產生的 SRT 預設放在來源媒體旁。

所有正式輸出都使用「同目錄暫存檔 → flush / fsync → `os.replace`」。取消或失敗不會留下半份檔案，也不會覆蓋既有完整輸出。

### 漫畫輸出

```text
<output>/
  manga-job.json
  runtime-report.json
  <document-id>/
    manifest.json
    pages/<page-id>.json
    ocr.json
    source.txt
    checkpoint.<locale>.json
    translations.<locale>.json
    translated.<locale>.txt
    bilingual.<locale>.md
```

不完整／待確認的譯文使用 `.partial` 檔名並在內容標示缺漏。

---

## 7. 設定檔

`config.json` 一般由 GUI 維護。需要手動編輯時，請先關閉程式。

主要區段：

| 區段 | 內容 |
| --- | --- |
| `server` | port、host、GPU layers、context、batch、parallel、KV cache、FlashAttention、DFlash |
| `paths` | base/runtime/model 目錄、`llama-server`、FFmpeg、ffprobe |
| `whisper` | 轉錄引擎（`backend`: `whisper_cli`／`qwen3_asr_api`）、CLI、模型目錄、語言、threads、長音訊分段、略過既有 SRT、下載目錄，以及 `qwen3_asr` API 設定（含 `api_key_env`，絕不存明文金鑰） |
| `asr_server` | 本地 ASR `llama-server` 連接埠（預設 `8081`）、模型與 mmproj 路徑、Vulkan 裝置、模型別名與模式 |
| `ui` | 主題、字體縮放 (`font_scale`)、完成通知 (`notify_on_complete`)、reduce motion、最後模型／語言、context mode |
| `llm` | `local`／`remote`、active profile、profiles 設定 |
| `pipeline` | 管線語言、目標語言、覆寫選項 |
| `models` / `whisper_models` | registry 掃描結果 |

`config.json` 損壞時，程式會：

1. 把壞檔改名為 `config.json.broken-<timestamp>`。
2. 使用內建預設值啟動。
3. 寫回一份可用的新設定。
4. 在執行日誌顯示警告。

`config.default.json` 與 `models.default.json` 是空白預設模板，不是執行時設定。

---

## 8. 執行狀態、取消與資料保護

### Run Snapshot

轉錄與翻譯開始時會於 UI 執行緒凍結該輪設定（轉錄引擎、API 端點／模型／金鑰與分段參數、檔案清單、目標語言、覆寫選項、翻譯模型／端點、翻譯模式、要求 workers 與生成參數）。執行中切換分頁、修改 Tk 變數或重選 profile 只會影響下一輪。

### 取消

- 轉錄（`whisper.cpp`）：取消會終止目前外部 process，清理暫存 workspace。
- 轉錄（`Qwen3-ASR API`）：取消會立即關閉擁有的 HTTP client 中斷進行中的請求，並清理暫存 WAV／FLAC 分段檔。
- 翻譯：在 request 邊界停止；已送出的同步 HTTP 請求需等待返回或 timeout。
- 管線：轉錄與翻譯共用 Stop；翻譯期間在目前 request 返回後停止。
- 漫畫：停止派發新頁，等待在途 HTTP 返回，再還原原本的 server。

### 提交邊界

輸出與 checkpoint 經過 commit gate：

- 取消與寫入在同一把鎖下序列化。
- 取消贏得競爭時不發布檔案。
- 原子替換失敗時，原檔保持原狀。

### 關閉程式

關閉視窗時：

- 取消 Subtitle／Whisper／Pipeline 工作。
- 等一小段時間讓子程序清理。
- 停止本程式管理的 llama-server（即使 worker 仍持有 lease）。
- 漫畫若在執行，會先取消並等待它還原 server。

---

## 9. 故障排除

| 現象 | 先檢查 | 處理 |
| --- | --- | --- |
| 伺服器無法啟動 | `llama-server` 路徑、模型檔案、port 是否被占用 | 按「檢查」；看執行日誌；換 port |
| 模型載入中／503 | server 是否仍在載入 | 等日誌顯示完成；管線會自動等待約 120 秒 |
| 翻譯前說 server 未回應 | 本地 server 是否啟動、host／port | 啟動 server；確認 `server.host` 與實際綁定一致 |
| `workers 3 → server 只有 1 slot` | llama-server 的 `-np` | 依提示提高「並發槽」並重啟，或接受夾到 1 |
| 遠端 API 400／401 | Base URL、模型、API Key 環境變數或 Session key | 在 profile 對話框檢查；看日誌的 provider 錯誤 |
| 遠端 Story 模式失敗 | provider 是否支援 JSON schema／工具參數 | 程式會先移除 llama 專屬控制重試；仍失敗會 abort |
| 翻譯 context 超限 | context size、batch、Story 模式 | 提高 context、降低 batch；Story 會嘗試去 nearby／切半／壓縮背景 |
| 一個檔案失敗後整輪停止 | 是否為 FatalProviderError／ProviderUnavailable | 認證、模型不存在、重試耗盡會中止剩餘檔案，避免重複風暴 |
| 翻譯漏句／`retry failed` | 日誌中的 batch 與行號 | 該檔不寫出；修好 server 後重跑 |
| SRT 時間軸錯 | 原始檔毫秒位數、BOM、編碼 | 程式支援 1–3 位小數、BOM、UTF-8／GBK；必要時先轉檔 |
| 非空 SRT 沒有輸出 | 是否解析到任何 cue | 非空但 0 cue 會明確失敗，避免覆寫成空檔 |
| 中文／日文檔名亂碼 | 路徑編碼、字型 | 使用 UTF-8；Windows ANSI 不支援的 Whisper 路徑會走暫存目錄 |
| Whisper 重複同一句 | 長音訊、模型大小 | 勾長音訊分段；換較大模型；看 `--max-context` 等參數 |
| 長音訊尾段失敗 | 分段邊界 | 已會把 <5 秒尾段併回前段；仍失敗請看 chunk 日誌 |
| 網址下載失敗 | URL 是否單一影片、是否直播／播放清單 | 只支援單一影片；更新 `yt-dlp[default]` |
| YouTube 需要 JS runtime | Deno／Node 是否在 PATH | 安裝 Deno 或 Node 後重啟程式 |
| 漫畫無法開始 | output 目錄、device、mmproj、模型 | 補齊欄位；確定 mmproj 與 OCR 模型同版本 |
| 漫畫個別頁 failed | 圖片是否存在／過大 | 修復或移除該頁；其他頁會繼續 |
| 漫畫 checkpoint 損壞 | JSON checksum | 先備份再移除該 checkpoint，重新跑；程式不自行刪除 |
| 關閉程式後仍有程序 | 是否為舊版或外部啟動 | 本版會在關閉時停止 managed server；外部程序不受管理 |
| Qwen3-ASR 連接埠衝突 | 本地翻譯與 ASR API 共用同一個本機埠（如 `8080`） | 將 ASR 端點改用不同連接埠（如 `8081`），或改用遠端 API 翻譯 |
| 端點未回傳時間軸 | `llama-server` 僅支援 `json` 或伺服器未掛 ForcedAligner | 時間軸模式改用「自動偵測」或「強制 FFmpeg 靜音切段」產生 SRT |
| ASR API 401／找不到金鑰 | `API Key 變數` 名稱或環境變數值／`Session Key` | 本機端點請清空變數名稱；遠端端點請設定環境變數或輸入 Session Key |
| 靜音切段過碎或未切分 | 背景音量或長對話無明顯停頓 | 打開「進階 API 與靜音切段設定」微調靜音門檻（dB）、最短靜音與單句上限 |
| ASR API 連線失敗 | 端點位址、伺服器狀態或系統 Proxy | 按「測試連線」確認 `/models` 或 `/health`；本機 loopback 已自動略過系統 Proxy |

---

## 10. 開發與測試

```bash
python -m pytest
```

只跑核心測試、不計 coverage：

```bash
python -m pytest -q --no-cov
```

常用針對性測試：

```bash
python -m pytest tests/translation -q --no-cov
python -m pytest tests/test_asr_target.py tests/test_qwen3_asr_adapter.py tests/test_qwen3_asr_ui_and_pipeline.py -q --no-cov
python -m pytest tests/test_desktop_ui.py -q --no-cov
python -m pytest tests/utils/test_srt_parser.py -q --no-cov
```

打包 Windows／macOS／Linux onedir：

```bash
python packaging/build.py --zip
```

UI 元件畫廊與對比度檢查：

```bash
python tools/preview_ui.py
python tools/preview_ui.py --theme light
python tools/preview_ui.py --audit
```

---

## 11. 已知限制

- 主線以 Windows 10／11 為主要發布目標；macOS／Linux 以原始碼執行與實機驗收為主。
- 只做字幕翻譯需要 LLM 後端；本地模式需要 llama-server。
- TXT 是整份文件一次 request；超過 context window 會拒絕，不支援無上限長文件。
- 來源語言選單目前不作為字幕翻譯 prompt 的明確來源語言。
- 網址下載不支援播放清單、直播、cookies／登入。
- Whisper 本機模式只使用 whisper.cpp 的 GGML `.bin` 模型；Qwen3-ASR API 模式需連線至獨立啟動的 `/v1/audio/transcriptions` 伺服器（例如 Vulkan `llama-server` 載入 `Qwen3-ASR-GGUF` + `--mmproj`），若端點不提供時間軸則依賴 FFmpeg 靜音切段產生 SRT。Intel iGPU／AMD GPU Vulkan 的真實 Qwen3-ASR 辨識品質與效能仍需依各自實機驅動與模型實測。
- 漫畫 Beta 不支援 PDF／CBZ、氣泡偵測、消字、嵌字或輸出翻譯後圖片。
- 漫畫品質與 Vulkan backend 仍需真機與人工驗收；mock 測試不代表品質。
- 遠端 API 的參數支援度依 provider 而異；Story 模式會停用 llama 專屬控制並嘗試降級。
