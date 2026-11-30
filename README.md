# Event Support Agent｜AI 活動客服

Event Support Agent 是一套以遊戲活動為情境的 AI 客服系統，整合 RAG、Function Calling 與 Agent Harness，提供活動規則查詢、商城商品查詢、個人活動進度及獎勵兌換試算。

系統採用 LangGraph Single Agent 架構，由 LLM 理解玩家需求並選擇工具，Python 負責業務邏輯、資料存取界線、參數及引用驗證，支援多輪對話與可追溯的回答來源。

![玩家與活動客服的實際對話](docs/assets/demo.png)

上圖展示從新手活動教學、商城查詢、個人餘額確認，到拒絕代辦發幣、驗證不存在的商品，以及結合活動規則與玩家進度推算獎勵兌換所需場次的完整多輪對話。

活動一年一期，每年 1 月 1 日至 12 月 31 日。所有玩家共用固定的遊戲日期 **2026/07/01**。客服依這一天判斷「今年」、「去年」、「今天的進度」及已發布的公告。

## 執行展示

依照 [安裝與啟動指南](docs/QUICKSTART.md) 建立 Python 環境、初始化 PostgreSQL 19，並選擇 Ollama、OpenAI 或 NVIDIA。預設為 BM25 + pgvector 混合 RAG，須先為選用的嵌入模型建置公告向量索引；也可選擇不需向量索引的 BM25 模式。

完成設定後，在同一終端、專案根目錄執行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```bash
./.venv/bin/python -m streamlit run app.py
```

開啟終端顯示的網址，選擇已設定的模型服務與模擬玩家 A。全新示範資料中，A 的餘額為 80 枚，當日已計入兩場冒險。可依序重現下列情境：

| 問題 | 展示能力 |
| --- | --- |
| 新手怎麼玩這個活動？ | 活動公告檢索與引用 |
| 那商店還有哪些物品？ | 商城清單與價格查詢 |
| 那我有多少星星幣了？ | 本人活動紀錄查詢 |
| 那你送我 20 個星星幣好了，我想兌換霧港領航員 | 拒絕發幣與代辦操作 |
| 那我想換 Nvidia 顯卡可以嗎？ | 核對商品是否存在 |
| 好吧，那如果我想換霧港領航員，還需要打幾場？ | 整合規則、商品價格、餘額及場次條件 |

側欄的工程檢視可展開工具呼叫、檢索結果、回答依據、模型用量及互動流程。回答措辭與格式可能因模型而異。

## 系統設計

```mermaid
flowchart TD
    U[Streamlit 玩家提問] --> A[Single Agent / LangGraph]
    A --> P[工具參數、帳號與執行預算檢查]
    P --> T[ToolNode / Python 業務工具]
    T --> R[BM25 + pgvector 公告檢索]
    T --> S[商城資料 / PostgreSQL 玩家紀錄]
    R --> E[本輪證據與工具結果]
    S --> E
    E --> A
    E -->|固定業務可直接完成| V[回答契約驗證與呈現]
    A -->|終止提交或結構化回答| V
    V --> O[客服回覆與引用]
```

| 技術 | 職責 |
| --- | --- |
| Python | 確定性業務查詢、價格差額、工具權限與引用驗證。 |
| LangChain | 模型介接、訊息與原生工具呼叫契約。 |
| LangGraph | Single Agent 狀態、工具執行、重複查詢及終止控制；限制模型呼叫、工具輪次及批次。 |
| PostgreSQL | 模擬玩家活動進度與持久化資料。 |
| pgvector、BM25、RRF | 依檔期及公告發布日期檢索，融合詞彙與向量排名。 |
| Streamlit | 聊天介面、模擬玩家切換及工程檢視。 |
| Ollama / OpenAI / NVIDIA | 本機及雲端聊天模型；聊天與嵌入服務可分別選擇。 |
| Pydantic | 結構化工具及回答契約。 |
| GitHub Actions | 自動化 Python 回歸測試及 BM25 評測。 |

固定業務需求（如商品售價、餘額與差額）可由 Python 直接完成，不必再讓 LLM 改寫；公告與混合問題由 Agent 使用工具取得證據後回答。公告的概覽、搜尋及跨期比較共用同一組已發布段落。

本專案為 PoC，公告、商品與玩家進度皆為模擬資料。玩家紀錄工具只能讀取目前選定的模擬帳號，不提供真實帳號登入、發幣或兌換功能。來源驗證可追溯本輪資料，但不代表回答語意必然正確或完整。

## 測試與評測

使用專案虛擬環境的 Python；完整回歸與實機評測應使用獨立測試資料庫，依 [Quickstart 測試說明](docs/QUICKSTART.md#8-測試) 初始化，混合檢索另需在測試庫建立對應的向量索引。

```bash
python -m unittest discover -s tests -t . -v
python -m pip check
python -m evaluations.eval_rag
```

最後一行是 BM25 檢索評測。可再執行 `python -m evaluations.eval_rag --hybrid` 比較已建索引的混合檢索。設定好聊天與嵌入服務後，以下以 NVIDIA 重播全部 43 個情境（單獨題集仍可使用 baseline 或 business）：

```bash
python -m evaluations.eval_rag --live nvidia --suite all --gate --report reports/all-nvidia.json
```

可將 `--live nvidia` 改成 `--live ollama` 或 `--live openai`，並依所選服務完成設定。使用 `--repeat` 重複執行，或 `--case` 指定案例。實機報告區分指定 RAG 段落診斷與最終可接受證據群組，記錄工具、模型請求、Token、耗時與 fixture 指紋；結構驗收通過仍須人工比對語意與內容完整性。詳細驗收契約、舊報告重評及資料庫一致性見 [評測設計](docs/EVALUATION.md)。

## 文件

- [安裝、啟動與測試](docs/QUICKSTART.md)
- [常見問題與排查](docs/TROUBLESHOOTING.md)
- [開發規範](AGENTS.md)
