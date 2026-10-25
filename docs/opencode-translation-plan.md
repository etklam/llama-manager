# OpenCode CLI 整檔翻譯實作計劃

日期：2026-10-21

使用者已確認：**每個檔案開一個 CLI session，由 OpenCode 讀原檔、翻譯並寫出結果**。此決策取代先前 HTTP adapter 計劃；本地及遠端 API 翻譯保持原有流程。

## CLI 與檔案流程

- [x] 核對本機 v2.0.32 run／session／models 命令。
- [x] 每檔案啟動一次 `run --standalone --session <id>`。
- [x] 讀取 JSON 活動／錯誤事件；使用 CLI export 驗證完成狀態。
- [x] Windows pnpm wrapper 解析成執行檔，使用 shell=False。
- [x] 獨立工作目錄、原檔副本、整檔 task、專用 file agent。
- [x] 完整來源經 stdin 一次交入初始 prompt，整檔為一個大 batch，禁止逐句／小批次翻譯。
- [x] OpenCode 寫出候選檔及 manifest；App 本地驗證，不另開模型讀檔或審校回合。
- [x] Agent 正常工作步數設為 3，日誌顯示 assistant 回合數；明示不等於 provider 只扣一次 quota。
- [x] 保留 session ID，結束後清理臨時檔案。

## 驗證及發布

- [x] SRT 段數、ID、順序、時間戳及非空文字檢查。
- [x] TXT 非空結果、manifest、session 狀態及截斷檢查。
- [x] 來源指紋及副本不變檢查。
- [x] 沿用原子寫入及取消 commit gate，包括取代原檔。
- [x] Stop／逾時終止程序樹；不重送整檔任務。
- [x] provider 拒絕時停止剩餘檔案。

## App 整合

- [x] CLI 路徑、模型、每檔案逾時及 target snapshot。
- [x] Translator factory 分開 API translator／CLI file translator。
- [x] 字幕分頁及 Pipeline 共用整檔流程。
- [x] 工作台並列模型伺服器、OpenCode CLI、遠端 API，直接選擇翻譯後端。
- [x] 影音轉錄→CLI 翻譯整合測試，確認不讀本地模型／port、不探測或取得 llama-server lease。
- [x] CLI 檢查、模型清單、活動狀態及 session ID 日誌。
- [x] 介面明示整檔 session，停用不適用的本地參數。

## 驗證

- [x] 真正的測試子程序讀寫 SRT／TXT、獨立 session 及 export。
- [x] 截斷、少段、改時間戳、manifest 不符、取消及逾時測試。
- [x] 正式輸出成功／失敗／取消邊界測試。
- [x] Windows 實機 session 建立、錯誤分類、export 及清理。
- [ ] 使用有效 provider 完成代表性 SRT、TXT 及長片試譯。
- [ ] 人工抽查品質，記錄耗時及模型用量。

公開模型曾回報 HTTP 403，尚未取得有效譯文，不能宣稱品質評測完成。使用方式見 `docs/opencode-translation.md`。漫畫路徑及任意長度文件保證不在本次範圍。
