# OpenCode CLI Session 整檔翻譯

每個 SRT／TXT 檔案會開一個獨立 OpenCode CLI session，完整來源經 stdin 一次送入初始 prompt，要求整份大 batch 一次翻譯並寫出候選檔。App 驗證成功後才保存正式譯檔。

App 不直接調用 OpenCode HTTP API，也不使用原有 LLMClient 分批請求。CLI 自己的內部 server 屬於 OpenCode 的執行機制。

## 設定

1. 安裝 OpenCode CLI，先在 OpenCode 完成模型登入／連接。
2. 在「工作台」的三個並列翻譯後端中選擇 **使用 OpenCode 翻譯**，再按同一卡片的 **OpenCode 設定…**。亦可使用「字幕翻譯」右上角的快捷入口。
3. 填寫 CLI 執行檔（`opencode` 或完整路徑）、模型（`provider/model`，可加 `#variant`）及每檔案逾時秒數（預設 1800）。Windows pnpm wrapper 會解析為真正 `.exe`，執行時不經 shell。
4. 可按「更新模型清單」及「檢查 CLI」，再儲存並開始翻譯。這些檢查不進行翻譯推理。

不需要手動啟動 `opencode serve`，亦無需填寫 Server URL、server 密碼或模型 API key。Pipeline 共用此選擇；影片完成 Whisper 後，會將 SRT 交給 CLI session。

已核對本機 **OpenCode v2.0.32**，需要支援 `run --standalone --session --format json` 及 stdin 輸入 及 `session export --standalone --sanitize`。

## 執行流程

1. App 建立獨立臨時目錄，複製原檔為 `source.srt`／`source.txt`。
2. 建立 `task.txt`，列出目標語言、全文翻譯要求、輸出檔名及完成條件。
3. 建立專用 `translate-file` agent，只允許寫入譯檔及完成 manifest。完整來源已經在初始 prompt，不開放額外讀檔、搜尋或 shell 工具。
4. 啟動一次真實 CLI session：

   ```text
   opencode run --standalone --session ses_<id> --model <provider/model> --agent translate-file --format json < task.txt
   ```

5. 初始 stdin prompt 含完整來源文字，OpenCode 一次生成整份譯文並用檔案工具寫出 `translated.srt`／`translated.txt`。明確禁止逐句、細 batch、規劃、讀檔、模型檢查或補譯回合；manifest 盡量在同一 assistant 回應內寫出。
6. 全部完成後，session 寫出 `completion.json`，包含指定 session ID、來源 SHA-256 及 `complete: true`。
7. App 使用 `opencode session export --standalone --sanitize <id>` 檢查 session 真正成功及最後 assistant 正常停止，再驗證候選檔。
8. 驗證通過且未被取消，才由 App 使用原有原子寫入及 commit gate 保存正式結果。「取代原檔」同樣受保護。

Session ID 會記錄於日誌，session 保留在 OpenCode 方便查看。臨時來源副本及候選檔會清理；OpenCode session 本身可能保留讀寫內容，資料保留由 OpenCode 管理。

## 保護與限制

- SRT 嚴格檢查區塊、段數、ID、順序、時間戳行及非空譯文。少段、多段、錯序、改時間軸或壞格式均不發布。
- 來源副本或原始檔案在執行中被改動，不發布結果。
- TXT 必須有非空候選檔、正確 manifest 及正常 session 完成狀態。這不能自動證明語義完全忠實或沒有漏譯，仍需人工抽查。
- 缺少檔案、manifest 不符、異常停止、截斷或 session 失敗，不發布。
- Stop／逾時終止本次 CLI 及子程序；使用 `--standalone` 避免依賴其他 session 的背景服務。
- 不自動重送整檔任務；provider 拒絕時停止餘下檔案。
- 模型 context 及生成參數由 OpenCode 管理。App 的分批、溫度、token、worker 控制不適用；逐檔執行。快速模式關閉時，亦只要求在同一次生成內處理忠實度及自然措辭，不另外開審校回合。
- 支援 UTF-8／UTF-8 BOM 的 SRT／TXT。壞 SRT 直接報錯，不會略過壞段。
- 長檔是否能完成取決於模型及 OpenCode 的 context／讀寫策略，不保證任意長度。
- 漫畫 OCR／翻譯維持原有路徑。

## 驗證紀錄

Windows 已核對 CLI help、指定 session ID、JSON error event、session export、模型清單及 pnpm wrapper。無效模型實測只建立一個 session，正確回報 provider 錯誤，原檔未變；測試 session 已清理。

自動測試使用真正的 subprocess 執行可讀寫檔案的測試 CLI，驗證整檔任務、獨立 session、export、SRT／TXT、錯誤／截斷、取消／逾時及正式輸出保護。

真實品質、速度及用量尚待有效 provider。先前公開模型試譯收到 `provider.auth / HTTP 403`，不視為成功翻譯或品質 benchmark。實作計劃見 `docs/opencode-translation-plan.md`。

最終相關回歸：469 通過、2 個 Tk 顯示相關測試跳過；Windows 原生 CLI／介面測試：19 通過、1 個 TkDnD 測試跳過。真實 CLI 使用公開免費模型的整檔試譯仍回報 provider.auth，原檔未改，測試 session 已清理。

工作台的「模型伺服器」、「OpenCode CLI」、「遠端 API」是同級翻譯後端。選 OpenCode 後，本地伺服器啟動控制停用；在下方加入影音、選 Whisper 模型及目標語言，按「開始處理」即可完成轉錄→CLI 整檔翻譯，不需啟動或載入任何 llama-server 模型。已執行中的 llama-server 不會因切換後端被自動停止。

## 請求次數

成份檔案係一個大 batch，App 每檔案只啟動一次翻譯 run；不逐句補譯、不自動拆成小 batch、不重送失敗任務。超出容量時報錯，不靜默增加請求。

專用 agent 的正常工作步數設為 3，避免長時間循環。這不是 provider 帳戶的硬性計費／請求次數保證：OpenCode 的工具後續回合、強制結束處理或 provider 內部重試仍可能消耗額度。一個 session 不等於只扣一次 quota。完成後日誌會顯示 export 中的 assistant 模型回合數，未包含 provider 內部重試。

已用實機 CLI（無效模型，不發出有效推理）確認 3000 行輸入完整進入單一 user prompt；亦有測試確認 1000 段字幕完整由 stdin 一次送入，只有一個翻譯 run。App 的 session export 及 SRT 檢查均在本地進行，不額外叫模型驗證。
