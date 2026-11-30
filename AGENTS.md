# Event Support Agent — 開發規範

本檔供維護者與 AI coding agent 使用。

- 本專案以 `agent.answer` 的 Single Agent 為開發主線。固定業務和公告可在同一回合交付，簡單業務維持一次模型選擇即可完成。
- 優先驗收正確性、帳號界線及多輪對話。
- 維持既有 Python / Streamlit / LangGraph / LangChain 及本地工具架構，除非有實測證據與獨立設計決策。
- 先定位根因、閱讀目前實作及成熟產品官方文件。重大設計變更在 README 說明依據及取捨。
- 禁止針對單一提問、測試商品、固定回答寫特殊路由或硬編碼。示範業務資料與公告條件應來自資料設定。
- LLM 理解語意；Python 控制工具、權限、參數、證據、停止及業務不變量。不得新增模型呼叫或放寬權限只為改善文案。
- 每次變更維持模組邊界；呈現、檢索、模型介接、業務與流程問題分開修正。
- 工具及引用必須使用本輪可核對資料；不將歷史回答當成新事實。保護原始公告、品名、代碼及私人資料。
- 不刪測試以取得綠燈，不把離線 fixture 成功當成實機準確率。新增跨案例測試並執行完整回歸。
- 先準備獨立測試 PostgreSQL 並執行 python player_progress.py 初始化，再執行 python -m unittest discover -s tests -t . -v、python -m pip check、python -m evaluations.eval_rag；涉及模型或 hybrid 時另做實機驗收，無法執行則明示。
- 同步更新 README、QUICKSTART、TROUBLESHOOTING 與開發規範的相關內容；指令須符合實際模組路徑和環境變數。
- 註解以繁體中文說明重要設計原因、信任邊界及取捨，不逐行翻譯。程式、Prompt、測試及文件應一致。
- 保留既有測試基準及可重現評測；勿在專案檔案中保存 API key 或私人紀錄。
- 模型只產生短來源 ID，主機回填真實原文；不得將引用存在性當成語意證明。真實模型結構驗收與人工語意驗收皆須記錄；無實機環境時不可宣稱完成。

測試步驟見 [docs/QUICKSTART.md](docs/QUICKSTART.md#8-測試)。

評測契約維護見 [docs/EVALUATION.md](docs/EVALUATION.md)。離線 RAG 指定段落不等於實機必要證據；所有題目應有明確的 live acceptance，不以舊意圖分類、固定工具路由或來源別名硬編碼 Agent。變更評測契約時保留原始報告並記錄版本；相同資料、問題及模型設定才適合比較。
