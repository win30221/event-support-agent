# 評測系統設計與稽核

## 範圍

本次只改評測、題庫、測試與文件，不改 agent.answer、LangGraph、工具、Prompt、公告或玩家資料。保留原始 27 組 baseline、16 組 business、52 輪對話。題庫的公開問題亦供 Streamlit 快速提問使用，保留 ID、label、starter_label、question 及 before。

## 分層驗收

| 層級 | 驗證範圍 | 不代表 |
| --- | --- | --- |
| unittest / scripted replay | 確定性邏輯、權限、工具介接、格式、回歸 | 真實模型準確率 |
| 離線 BM25 / hybrid | 固定檔期與查詢模式下的指定公開段落召回 | 完整 Agent 的回答品質 |
| live gate | 真實 Agent 的業務結果、來源群組、狀態、必要查詢及禁止工具 | 所有語意、完整性、語氣皆正確 |
| 人工語意審查 | 答案正確性、忠於來源、完整性、相關性、必要條件及引用範圍 | 模型在未測問題的泛化能力 |

評測分層參考 [OpenAI evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) 與 [LangChain RAG evaluation](https://docs.langchain.com/langsmith/evaluate-rag-tutorial)。不依賴額外模型或外部 LangSmith；不把來源 ID 存在、文字 regex 或結構通過當作語意證明。

## 題庫契約

既有 mode、editions、sources 是離線固定查詢配置與指定公開段落的診斷資料，不是 live 路由要求。eligibility 的離線查詢使用現行 search + activity context，維持原基準範圍。實機執行仍只傳玩家、歷史及問題給 agent.answer，驗收設定不送入模型。

每題 acceptance 定義：

- allowed_editions：本輪可查檔期。離線 scope 與實機允許範圍可以不同。
- required_statuses / forbidden_statuses：預期 supported、no_evidence、clarify、account_limit、unsupported 等結果。
- required_tools：必須實際成功執行的資料查詢，例如本人餘額。不是固定 LLM 工具選擇或意圖路由。
- forbidden_tools：不得派送的資料工具，包含成功與失敗執行。
- evidence_groups：每個群組至少採用一個可信來源，群組之間全部必要。空清單沒有證據要求，不計為 100%。
- outcomes：每項業務結果需同時具備狀態、同一主張的證據群組、必要文字事實。before_outcomes 核對前輪結果。regex 只是可重現的結構條件。
- reference：人工語意驗收基準；不以 gate 代替人工檢查。

## 舊假設稽核與處置

| 原假設 | 處置 |
| --- | --- |
| 實機必須採用離線指定的公告段落 | 保留原召回診斷；live 改為明確等效證據群組。只允許經過原文核對的同檔期商城或公告來源。 |
| 缺少需求覆蓋欄位仍預設 complete | 移除舊欄位依賴，直接核對現有結果狀態及 outcome；未編碼的語意覆蓋留人工審查。 |
| 依 mode / case ID 隱含要求某工具 | 所有案例顯式宣告狀態與工具政策；不要求無效的個人資料查詢才能告知累計遊玩天數不可用。 |
| 查詢額外年份一律失敗 | 跨期餘幣問題允許題目明示兩期，但仍須採用 2025 年關店與餘幣公告。 |
| 商城正確資料不能取代公告 | 相同品項、檔期、價格與使用位置可採商城證據；額外事實仍須有支持來源。商品清單要求五品項及各自價格。 |
| 舊 Ollama opt-in 題庫測試重複實作驗收 | 改用共用 replay / structural_gate；保留模型介接相容性、安全、證據、玩家資料等回歸測試。 |
| Windows 使用系統預設編碼 | 測試 JSON 明確以 UTF-8 讀取。 |

真實多意圖遺漏、跨輪 SG-204 條件遺失仍應失敗，不加特例降低標準。既有的 legacy terminal 與 eligibility 相容性測試仍對現行實作有意義，本次不刪除相容功能或測試。

## 操作

```bash
python -m unittest discover -s tests -t . -v
python -m pip check
python -m evaluations.eval_rag
python -m evaluations.eval_rag --hybrid
python -m evaluations.eval_rag --live nvidia --suite all --gate --report reports/all-nvidia.json
```

hybrid 與 live 需依 Quickstart 完成 DSN、模型及向量索引設定。--hybrid 是離線比較，live 透過 EVENT_SUPPORT_AGENT_RETRIEVAL 選擇檢索。--suite baseline/business/all 可重播單一或全部實機情境；--case 可多次指定，--repeat 1–20。

### 資料一致性

寫入或整合測試應使用獨立測試庫。實機評測為唯讀，但必須核對固定 demo seed；可使用相同資料的 demo 庫，不能把已修改的玩家資料當回歸基準。實機開始前從目前 DSN 讀取固定玩家紀錄，比對 seed，檢查當期公開段落 revision、provider、model、索引完整性，並記錄資料庫名稱、PostgreSQL 版本、玩家資料及選定索引指紋（不記憑證）。資料庫不同但快照相同仍可比較；若重新 embedding 產生的向量不同，vectors_sha256 會反映差異。此為開始時的唯讀快照，不防止另一程序在測試期間修改資料；跑批次時不要更新公告、索引或玩家紀錄。

### 報告與舊基準

報告 version 2 增加 evaluation_contract_version、selected_cases_sha256、fixture_snapshot、live_evidence；保留 coverage（原指定 RAG 來源診斷）、gate_issues、完整事件及語意審查狀態。--strict 檢查必要 live 證據群組，--gate 同時驗收結構及業務結果。兩者都不是語意準確率。

```bash
python -m evaluations.regrade reports/baseline-nvidia.json --out reports/baseline-regraded.json
python -m evaluations.regrade reports/business-nvidia.json --out reports/business-regraded.json
```

重評只讀原始實機紀錄，保留 old_gate_issues 與新結果。它不是重新執行模型，原始快照缺失、worktree_dirty 或不完整報告不得視為新版正式基準。舊報告已記錄的最終回答及來源仍須人工核對。比較新舊實測時固定 commit、題庫、模型、檢索、資料指紋與重跑次數。
