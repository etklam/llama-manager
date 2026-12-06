# llama.cpp Manager

桌面控制台，把本機 AI 影音與字幕工作整合成單一視窗：**啟動 `llama-server` 或 inferzero `serverz`、語音轉錄（`whisper.cpp` 或 `Qwen3-ASR` / OpenAI 相容 API）、字幕／全文翻譯（本地或遠端 API），以及漫畫 OCR／翻譯（Beta）。**

> 日常操作步驟、進階設定與完整故障排除，請看 **[使用手冊（USAGE.md）](USAGE.md)**。

- **支援平台**：以 **Windows 10／11 64-bit** 為主線（支援 **Intel iGPU／AMD GPU Vulkan**、NVIDIA CUDA 與純 CPU）；**macOS Apple Silicon** 與 **Ubuntu 24.04** 支援原始碼執行。
- **快捷操作**：`Ctrl+1` … `Ctrl+6` 切換畫面、`Ctrl+L` 開關執行日誌抽屜、`Ctrl+Shift+T` 切換深色／淺色主題。頂部狀態列永遠顯示雙模型狀態膠囊（LLM / ASR）與全域任務進度。

---

## 功能總覽與支援後端

### 六個工作區（PySide6 Local AI 工作站）

| 畫面 | 快捷鍵 | 用途 |
| --- | --- | --- |
| **工作站主頁** | `Ctrl+1` | 同時啟停／切換 **本地 LLM（`:8080`）** 與 **本地 ASR（`:8081`）** 伺服器、套用 preset、查看 RAM/CPU 負載與拖放快速啟動 |
| **管線（轉錄→翻譯）** | `Ctrl+2` | 單一佇列處理本機影音／`.srt`／`.txt`，先轉錄再翻譯，支援單檔狀態追蹤與重試 |
| **語音轉錄** | `Ctrl+3` | 本機影音或影片網址（`yt-dlp`）→ `.srt` 與 `.txt` 逐字稿 |
| **字幕翻譯** | `Ctrl+4` | 批次翻譯 `.srt`／`.txt`（標準翻譯／全文理解翻譯） |
| **漫畫翻譯（Beta）** | `Ctrl+5` | 批量漫畫頁 → Vulkan OCR → 可縮放預覽與人工校正 → 本地翻譯 |
| **引擎與設定** | `Ctrl+6` | 外部工具檢查、LLM／DFlash／遠端 API 設定檔、ASR 與靜音切段參數、字體縮放／通知偏好與設定精靈 |

### 轉錄與翻譯後端對照

| 類別 | 可選後端 | 需要什麼 | 說明 |
| --- | --- | --- | --- |
| **語音轉錄** | **`whisper.cpp`（本機 CLI，預設）** | `whisper-cli` + GGML `.bin` + `ffmpeg` | 本機離線轉錄；支援 30 分鐘分段防重複 |
| **語音轉錄** | **`Qwen3-ASR / OpenAI 相容 API`** | 相容 `/v1/audio/transcriptions` 端點 + `ffmpeg` | 支援 Vulkan `llama-server`（GGUF+`--mmproj`）、`qwen3-asr.cpp`、`qwen-asr-serve`；無時間軸端點自動走 FFmpeg 靜音切段 |
| **字幕翻譯** | **本地 llama.cpp / inferzero** | `llama-server` 或 `serverz` + 文字 `.gguf` | 每台機器在「主頁 → 本機引擎」擇一；啟動前探測 `/props` 槽數並夾住並發數 |
| **字幕翻譯** | **遠端 OpenAI 相容 API** | Base URL + 模型 + 環境變數／Session Key | 無需啟動本地伺服器；API Key 絕不寫入設定檔 |

### 本機引擎與輸出格式路由

| 用途 | 引擎 | 說明 |
| --- | --- | --- |
| **SRT 字幕**（需要準確時間軸） | **whisper.cpp** | 影片轉錄一律用 `whisper-cli`，時間軸最準 |
| **TXT 逐字稿**（不需要時間軸） | **Qwen3-ASR API** | Intel 機可用 inferzero `serverz`；AMD 機用 llama.cpp Vulkan；只回文字、不產 SRT |
| **字幕翻譯** | **llama.cpp 或 inferzero** | 依機器手動選擇；inferzero 僅支援 Intel GPU 與特定模型家族 |

- inferzero 是 Intel Level Zero 引擎，**不支援 AMD／NVIDIA／macOS**；它對未知參數會直接退出，因此本程式只送它支援的旗標。
- 140T 這類 Intel 機器：LLM 翻譯用 inferzero；SRT 仍用 whisper.cpp；TXT 用 inferzero 的 Qwen3-ASR。
- 若 inferzero 不支援某個 GGUF，可切回 llama.cpp Vulkan，不需改架構。

---

## 快速安裝（3 步驟）

### 步驟 1：安裝 Python 與依賴

專案以 **Python 3.12 64-bit** 為基準。建議使用 `uv`（新機無須預先安裝 Python，內建 Tcl/Tk）：

```powershell
winget install --id astral-sh.uv -e       # 如尚未安裝 uv
uv python install 3.12
uv venv --python 3.12
uv pip install -r requirements.txt
```

驗證套件是否就緒：

```powershell
.\.venv\Scripts\python.exe -c "import PySide6, psutil, openai, httpx, yt_dlp, yt_dlp_ejs; print('deps OK')"
```

<details>
<summary>使用系統 Python 或 macOS／Linux 安裝方式</summary>

- **Windows 系統 Python**（安裝時請勾選 Tcl/Tk）：

  ```powershell
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```

- **macOS／Linux**：同樣可用 `uv` 流程透過 `PySide6-Essentials` 原生執行（Ubuntu 24.04 若缺少系統庫可安裝 `libegl1 libxkbcommon0 libxcb-cursor0 libfontconfig1`）。之後在「引擎與設定」填入 `llama-server`、`whisper-cli`、`ffmpeg` 與 `ffprobe` 路徑即可。

</details>

### 步驟 2：準備外部工具與模型

依你要使用的工作流程下載對應執行檔（不必一次裝齊全部）：

| 工具 | 建議取得來源 | Windows 版本建議與用途 |
| --- | --- | --- |
| **`llama-server`** | [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) | **Intel iGPU／AMD GPU** 選 `llama-b*-bin-win-vulkan-x64.zip`；NVIDIA 選 `cuda`；純 CPU 選 `cpu`（在 Releases 頁搜尋 `vulkan` 最快，解壓後保留全部 DLL） |
| **`inferzero`（`serverz`）** | [inferzero Releases](https://github.com/rizagp/inferzero/releases) | **Intel Core Ultra iGPU 專用**（Level Zero）；解壓後在「引擎與設定」選 `bin\serverz.exe`。僅 Windows 11 64-bit 與 Ubuntu 24.04+，不支援 AMD／NVIDIA／macOS；模型限 Qwen3.5/3.6/3.8、Gemma 4、DeepSeek-V4.1 Flash 等 |
| **`whisper-cli`** | [whisper.cpp Releases](https://github.com/ggml-org/whisper.cpp/releases) | 僅 `whisper.cpp` 轉錄需要。官方 Windows 發行版只有 CPU（`whisper-blas-bin-x64.zip`）與 CUDA；Intel／AMD GPU 如需加速可選用下方自行編譯或改用 Qwen3-ASR Vulkan |
| **`ffmpeg` / `ffprobe`** | [FFmpeg 下載頁](https://ffmpeg.org/download.html) / [BtbN builds](https://github.com/BtbN/FFmpeg-Builds/releases) | 所有語音轉錄、長音訊與靜音分段都需要；可加入 PATH 或於介面指定完整路徑 |

> **模型格式提醒**：文字／Qwen3-ASR 用的 `.gguf` 與 `whisper.cpp` 用的 GGML `.bin` **格式不同，不能互換**。查看本機可用 Vulkan 裝置可執行：`llama-server.exe --list-devices`。

<details>
<summary>下載推薦日文轉錄模型（kotoba-whisper-v2.0）</summary>

若使用 `whisper.cpp` 處理日文影音，推薦下載 [kotoba-whisper-v2.0-ggml](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-ggml)：

```powershell
New-Item -ItemType Directory -Force .\models\whisper
curl.exe -L --fail --output .\models\whisper\ggml-kotoba-whisper-v2.0.bin https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-ggml/resolve/main/ggml-kotoba-whisper-v2.0.bin
# 或較小體積的 q5_0 量化版（約 0.5 GB）：
# curl.exe -L --fail --output .\models\whisper\ggml-kotoba-whisper-v2.0-q5_0.bin https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-ggml/resolve/main/ggml-kotoba-whisper-v2.0-q5_0.bin
```

放入 Whisper 模型目錄後，在「語音轉錄」按「重新掃描」即可選用（清單會自動去掉 `ggml-` 與 `.bin`）。

</details>

<details>
<summary>選用：在 Windows 上自行編譯 Vulkan 版 whisper.cpp</summary>

需要 Visual Studio 2022 Build Tools（C++ workload）、CMake 與 Vulkan SDK：

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-package-agreements --accept-source-agreements --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install --id KhronosGroup.VulkanSDK -e
uv tool install cmake
```

編譯並確認輸出 `C:\AI\whisper.cpp\build\bin\Release\whisper-cli.exe`：

```powershell
git clone --depth 1 https://github.com/ggml-org/whisper.cpp C:\AI\whisper.cpp
$env:VULKAN_SDK = (Get-ChildItem C:\VulkanSDK -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
uvx cmake -S C:\AI\whisper.cpp -B C:\AI\whisper.cpp\build -G "Visual Studio 17 2022" -A x64 -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
uvx cmake --build C:\AI\whisper.cpp\build --config Release -j 16
```

</details>

### 步驟 3：啟動與首次設定

- **Windows**：雙擊 `start.bat`，或執行 `.\.venv\Scripts\python.exe llama_manager.py`
- **macOS／Linux**：執行 `python3 llama_manager.py`

首次啟動（尚無 `config.json` 時）會開啟 **首次設定精靈**，引導設定工作用途、模型目錄與工具路徑；日後隨時可從「伺服器設定」右上角重新開啟。

---

## 主要情境速覽

### 1. 影音 → 繁體中文字幕（工作台一鍵管線）

1. 在「語音轉錄」設定好轉錄引擎（`whisper.cpp` 或 `Qwen3-ASR API`）與語言（日文選 `ja`）。
2. 若使用本地翻譯，到「伺服器設定」挑選文字模型並啟動 `llama-server`；使用遠端 API 時則無需啟動。
3. 到 **工作台** 拖入影音檔（或既有的 `.srt`／`.txt`），選擇目標語言（預設 `zh-tw`）與翻譯模式，按「開始處理」。
4. 輸出預設產生在原檔旁（例如 `movie.srt` 與 `movie_Traditional Chinese.srt`），未勾「覆寫原檔」不會覆蓋原始字幕。

### 2. 使用 Qwen3-ASR / OpenAI 相容轉錄（Intel iGPU / AMD GPU Vulkan）

不需另外安裝 PyTorch 或 CUDA，兩台機器皆可直接以 Vulkan 版 `llama-server`（或其他 OpenAI `/v1/audio/transcriptions` 端點）提供語音轉錄：

```powershell
# 建議使用與本地翻譯（8080）不同的連接埠，例如 8081
llama-server.exe -m Qwen3-ASR-1.7B-Q8_0.gguf --mmproj Qwen3-ASR-1.7B-mmproj.gguf --device Vulkan0 -ngl 99 -c 4096 --host 127.0.0.1 --port 8081
```

在「語音轉錄」將轉錄引擎切換為 **Qwen3-ASR / OpenAI 相容 API**、填入 `http://127.0.0.1:8081/v1` 與模型名稱並按「測試連線」。當後端只回傳純文字（如 `llama-server`）時，**自動偵測**模式會自動以 FFmpeg `silencedetect` 切出語音片段再組成完整 SRT。詳細參數與後端對照見 [docs/qwen3-asr-api.md](docs/qwen3-asr-api.md)。

### 3. 網址音訊 → 逐字稿（yt-dlp）

在「語音轉錄」下方貼入單一影片網址（支援任何上面選定的轉錄引擎，只抓 `bestaudio[vcodec=none]` 純音訊流，完成後同時輸出音訊、UTF-8 `.txt` 與 `.srt`）。YouTube 需要系統 PATH 中有 Deno 或 Node.js；暫不支援播放清單或直播。

### 4. 字幕翻譯與後端選擇

- **標準翻譯**／**全文理解翻譯（Story Context）**：後者會先讀取整份 SRT 整理人名、術語與語氣，再套用到每批翻譯；`.txt` 則走單次全文翻譯。
- **連線模式**：於「工作台」或「字幕翻譯」切換 **本地 `llama-server`** 或 **遠端 OpenAI 相容 API**。
- **金鑰安全**：API Key 僅可透過環境變數名稱（`api_key_env`）或記憶體暫存的 Session API Key 提供，不會寫進硬碟設定檔。

### 5. 漫畫 OCR／翻譯（Beta）

> **實驗功能（Beta）**：品質與結果不保證準確，請人工核對；目前不提供消字、嵌字、PDF／CBZ 匯入或翻譯後圖片匯出。

支援指定 Vulkan 裝置、matching `mmproj` 檢查、逐頁／逐批 atomic checkpoint 與中斷續跑。詳細模型配對、驗證工具（`tools/verify_manga_vulkan.py`）與操作步驟見 [docs/manga-ocr-vulkan.md](docs/manga-ocr-vulkan.md)。

---

## 設定檔、資料保護與本機 API

### 使用者資料目錄

程式不會把執行狀態寫進安裝目錄；`config.json`、模型掃描快取與網址下載預設存於：

| 平台 | 預設路徑 |
| --- | --- |
| **Windows** | `%LOCALAPPDATA%\llama-manager` |
| **macOS** | `~/Library/Application Support/llama-manager` |
| **Linux** | `$XDG_DATA_HOME/llama-manager`（未設時為 `~/.local/share/llama-manager`） |

`config.json` 主要區段包含 `server`、`paths`、`whisper`（含 `backend` 與 `qwen3_asr` 設定）、`ui`、`llm`、`pipeline`、`models` 與 `whisper_models`。所有輸出與設定均經由 **原子寫入＋Commit Gate** 保護：取消或失敗不會留下半套檔案，也不會覆蓋既有完整字幕。

<details>
<summary>直接呼叫本地 llama-server 的 OpenAI 相容 API（Python / cURL）</summary>

在「伺服器設定」啟動 `llama-server` 後，預設可於 `http://127.0.0.1:8080/v1` 直接呼叫：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="no-key")
resp = client.chat.completions.create(
    model="your-model",
    messages=[{"role": "user", "content": "你好！"}],
)
print(resp.choices[0].message.content)
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"your-model","messages":[{"role":"user","content":"你好！"}]}'
```

</details>

---

## 常見問題速查

| 現象 | 常見原因與快速解法 |
| --- | --- |
| **Whisper 長音訊跑到一半整段重複** | 勾選「Chunk long audio (30 min, anti-repeat)」，或改用 `Qwen3-ASR API` 並設定 240 秒分段／靜音切段 |
| **工作台提示 Qwen3-ASR 連接埠衝突** | 本地翻譯與 ASR 不能同時佔用 `8080`；請將 ASR `llama-server` 改跑 `--port 8081` 或改用遠端 API 翻譯 |
| **Qwen3-ASR 端點未回傳時間軸** | `llama-server` 僅支援純文字 `json`；請將時間軸模式設為「自動偵測」或「強制 FFmpeg 靜音切段」 |
| **YouTube 下載失敗／缺少 JS runtime** | 安裝 Deno（`winget install --id DenoLand.Deno -e`）或 Node.js 後重啟本程式，並更新 `yt-dlp[default]` |
| **翻譯漏句或出現 `retry failed`** | 在執行日誌抽屜篩選「翻譯」頻道查看該批次錯誤；失敗檔案不會覆蓋原輸出，修正後可重跑 |

更多錯誤排查與參數細節請見 **[USAGE.md 第 9 節](USAGE.md#9-故障排除)**。

---

## 開發、測試與打包

安裝開發與測試依賴（`requirements-dev.txt`）：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --no-cov
```

常用針對性指令：

```bash
python -m pytest tests/test_asr_target.py tests/test_qwen3_asr_adapter.py tests/test_qwen3_asr_ui_and_pipeline.py -q --no-cov
python -m pytest tests/translation tests/test_desktop_ui.py -q --no-cov
python tools/preview_ui.py --audit     # UI 元件畫廊與 WCAG AA 對比度檢查
python packaging/build.py --zip        # 打包當前 OS 的 PyInstaller onedir ZIP
```

主要架構模組：

- `ui_qt/` / `ui_tokens.py` / `ui_helpers.py`：PySide6 六工作區框架、OKLCH 主題引擎、共用元件與統一 `log_bus` / `run_bus`
- `server_backend.py` / `server_service.py` / `server_controller.py`：本機引擎能力表（llama.cpp / inferzero）、雙模型伺服器（LLM + 本地 ASR）管理、用途 preset 與系統資源遙測
- `translation_runner.py` / `pipeline_runner.py` / `transcription_runner.py`：與 GUI 解耦的執行引擎與 `RunSnapshot` / `CommitGate`
- `whisper_transcription.py` / `whisper_policy.py`：轉錄生命週期、分段策略與 FFmpeg 整合
- `asr_target.py` / `qwen3_asr_adapter.py`：Qwen3-ASR / OpenAI 相容端點設定、探測與靜音分段整合
- `llm_target.py` / `translation/`：本地／遠端 API 後端解析、單一重試政策（`transport.py`）與 Story Context 翻譯
- `tool_manager.py`：外部工具路徑檢查與版本探測

---

## 文件總索引

| 文件 | 內容 |
| --- | --- |
| **[USAGE.md](USAGE.md)** | 完整日常使用手冊、各工作區教學、設定檔說明與完整故障排除表 |
| **[docs/qwen3-asr-api.md](docs/qwen3-asr-api.md)** | Qwen3-ASR / OpenAI 相容接口、Intel／AMD Vulkan 啟動範例與靜音切段機制 |
| **[docs/manga-ocr-vulkan.md](docs/manga-ocr-vulkan.md)** | 漫畫 OCR／翻譯（Beta）模型配對、checkpoint 與實機驗收步驟 |
| **[DESIGN.md](DESIGN.md)** | UI 設計系統、色票、字級與間距規範 |
| **[PRODUCT.md](PRODUCT.md)** | 產品定位、使用情境與設計原則 |

---

## 授權與銘謝

- **授權條款**：MIT License
- **銘謝**：[llama.cpp](https://github.com/ggml-org/llama.cpp)、[whisper.cpp](https://github.com/ggml-org/whisper.cpp)、[llama-swap](https://github.com/mostlygeek/llama-swap)
