# Event Support Agent｜從零安裝與啟動


取得專案：

```sh
git clone https://github.com/win30221/event-support-agent.git
cd event-support-agent
```

[返回 README](../README.md) · [疑難排解](TROUBLESHOOTING.md)

先完成第 2、4 節的共用環境及資料庫設定，再依選用的模型服務啟動：Ollama 見第 3、4A 節，OpenAI 或 NVIDIA 見第 5 節各自的設定。三種服務均支援混合 RAG；若只需要 BM25，見第 4B 節。所有模式皆使用 PostgreSQL 19 查詢玩家進度，已有相容服務可不使用 Docker。未設定檢索模式時，程式預設使用 hybrid。

## 1. 環境需求

- Python 3.11 以上（CI 為 3.11）、可用虛擬環境。
- 本機模型使用 [Ollama](https://ollama.com/download)：聊天 qwen3:8b，混合檢索另需 bge-m3。
- [Docker](https://docs.docker.com/get-docker/)：本機 PostgreSQL 19 + pgvector（`pgvector/pgvector:pg19-trixie`）；兩條路徑均需 PostgreSQL。
- 使用 OpenAI 或 NVIDIA 時，需準備對應的個人 API key。模型速度視硬體、模型量化、上下文而定，不保證固定延遲。

## 2. 安裝專案

將取得的專案檔案解壓縮或放置於本機資料夾，開啟終端並切換至包含 `app.py`、`requirements.txt` 的專案根目錄。以下指令皆從該目錄執行。

Windows PowerShell：

```powershell
py -3 --version
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import streamlit, langgraph, langchain_openai, langchain_ollama, pydantic, psycopg; print('OK')"
```

macOS/Linux：

```bash
python3 --version
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -c "import streamlit, langgraph, langchain_openai, langchain_ollama, pydantic, psycopg; print('OK')"
```

若預設 Python 低於 3.11，改用已安裝的 3.11+ 建立 venv。以下全程使用相同 .venv Python，不需要執行環境啟用腳本。

## 3. Ollama 模型（僅本機模型需要）

先啟動 Ollama 桌面程式；若尚未運作，可在另一終端執行 `ollama serve`。不要重複啟動已占用 port 的服務。

```bash
ollama list
ollama pull qwen3:8b
ollama pull bge-m3
ollama list
```

BM25 路徑可略過 bge-m3。使用雲端聊天與嵌入時，依第 5 節設定選用的服務即可。

## 4. 共用 PostgreSQL 19 初始化（A、B 均必須）

先啟動 Docker Desktop 或 Docker Engine，執行 `docker ps -a` 檢查容器。首次建立使用新容器及新資料卷；不要將舊 `event-support-agent-pgdata` 掛到 PostgreSQL 19，也不要刪除舊資料卷。PostgreSQL 18 起官方映像的 VOLUME 改為 `/var/lib/postgresql`，19 的預設 PGDATA 為 `/var/lib/postgresql/19/docker`；因此不再掛載 `/var/lib/postgresql/data`。需要舊資料時請先備份，再依相容的邏輯備份／還原或正式升級程序遷移，不是直接重用舊實體資料目錄。

若舊容器占用 55432，確認可中斷後只停止舊容器（`docker stop event-support-agent-pg`），保留其容器和資料卷。若其他服務占用，參考[埠衝突及密碼驗證](TROUBLESHOOTING.md#postgresql-19-連線與驗證)。帳密只供本機 demo，主機 port 僅綁 loopback。

### Windows PowerShell

1. 首次建立容器；若已建立 `event-support-agent-pg19`，改用 `docker start event-support-agent-pg19`，不要再執行 docker run。

```powershell
docker run --name event-support-agent-pg19 -e POSTGRES_DB=event_support_agent -e POSTGRES_PASSWORD=event-support-agent-demo -p 127.0.0.1:55432:5432 -v event-support-agent-pg19data:/var/lib/postgresql -d pgvector/pgvector:pg19-trixie
```

2. 等待 PostgreSQL 就緒（最多約兩分鐘），出現 accepting connections 才繼續。

```powershell
for ($i = 0; $i -lt 60; $i++) {
    docker exec event-support-agent-pg19 pg_isready -h 127.0.0.1 -p 5432 -U postgres -d event_support_agent
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
}
if ($LASTEXITCODE -ne 0) { throw "PostgreSQL is not ready; check docker logs." }
```

3. 在同一個終端設定 DSN，先驗證主機連線、密碼及版本，成功後初始化並查詢。

```powershell
$env:EVENT_SUPPORT_AGENT_PG_DSN = "postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent"
.\.venv\Scripts\python.exe -c "from database import connect; db = connect(); print(db.execute('SHOW server_version').fetchone()[0]); assert db.info.server_version // 10000 == 19; db.close()"
if ($LASTEXITCODE -ne 0) { throw "Check PostgreSQL version and DSN before initialization." }
.\.venv\Scripts\python.exe player_progress.py
if ($LASTEXITCODE -ne 0) { throw "Player progress initialization failed." }
.\.venv\Scripts\python.exe -c "from player_progress import read_progress; row = read_progress('A', '2026'); print('2026 A coins:', row[1] if row else 'no record')"
```

### macOS/Linux

1. 首次建立容器；若已建立 `event-support-agent-pg19`，改用 `docker start event-support-agent-pg19`。

```bash
docker run --name event-support-agent-pg19 -e POSTGRES_DB=event_support_agent -e POSTGRES_PASSWORD=event-support-agent-demo -p 127.0.0.1:55432:5432 -v event-support-agent-pg19data:/var/lib/postgresql -d pgvector/pgvector:pg19-trixie
```

2. 等待 PostgreSQL 就緒（最多約兩分鐘），最後一次檢查須出現 accepting connections，否則查看容器日誌，不要繼續。

```bash
for i in {1..60}; do
    docker exec event-support-agent-pg19 pg_isready -h 127.0.0.1 -p 5432 -U postgres -d event_support_agent && break
    sleep 2
done
docker exec event-support-agent-pg19 pg_isready -h 127.0.0.1 -p 5432 -U postgres -d event_support_agent
```

3. 在同一個終端設定 DSN；逐行確認成功後才執行下一行。

```bash
export EVENT_SUPPORT_AGENT_PG_DSN='postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent'
./.venv/bin/python -c "from database import connect; db = connect(); print(db.execute('SHOW server_version').fetchone()[0]); assert db.info.server_version // 10000 == 19; db.close()"
./.venv/bin/python player_progress.py
./.venv/bin/python -c "from player_progress import read_progress; row = read_progress('A', '2026'); print('2026 A coins:', row[1] if row else 'no record')"
```

兩種平台的本機 demo DSN 預設為 `postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent`（主機 55432 對應容器內 5432）。上述指令明確填入預設值，若使用其他帳密、連接埠或資料庫，請換成實際 DSN。`pg_isready` 只確認服務接受連線，不能證明密碼正確；上面的 Python 查詢使用與客服相同的連線工廠，會實際驗證 DSN 與 PostgreSQL 19。全新空白 demo 初始化預期新增 3 筆，餘額查詢輸出 `2026 A coins: 80`。查不到或報錯請先排查，不要直接啟動 UI。

重跑初始化只新增不存在的帳號／檔期，不會覆寫已儲存的進度；既有資料的餘額不一定是 80。資料庫 volume 保留資料，客服查詢不會重新載入種子資料。請勿以正式資料庫執行示範初始化。

確認上述步驟成功後，保留此終端的 DSN，依選用服務執行第 4A（Ollama hybrid）、第 4B（BM25）或第 5 節的 OpenAI／NVIDIA 設定，最後從同一終端啟動 Streamlit。

## 4A. Ollama 聊天與混合 RAG（預設）

完成第 4 節後，在同一個終端執行：

Windows PowerShell：

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3:8b"
$env:EVENT_SUPPORT_AGENT_EMBED_PROVIDER = "ollama"
$env:EVENT_SUPPORT_AGENT_OLLAMA_EMBED_MODEL = "bge-m3"
$env:EVENT_SUPPORT_AGENT_EMBED_URL = "http://localhost:11434"
.\.venv\Scripts\python.exe vector_search.py
if ($LASTEXITCODE -ne 0) { throw "Vector index build failed." }
.\.venv\Scripts\python.exe -m evaluations.eval_rag --hybrid --case ranked-slang
.\.venv\Scripts\python.exe -m evaluations.eval_rag --hybrid
$env:EVENT_SUPPORT_AGENT_RETRIEVAL = "hybrid"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS/Linux：

```bash
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=qwen3:8b
export EVENT_SUPPORT_AGENT_EMBED_PROVIDER=ollama
export EVENT_SUPPORT_AGENT_OLLAMA_EMBED_MODEL=bge-m3
export EVENT_SUPPORT_AGENT_EMBED_URL=http://localhost:11434
./.venv/bin/python vector_search.py &&
    ./.venv/bin/python -m evaluations.eval_rag --hybrid --case ranked-slang &&
    ./.venv/bin/python -m evaluations.eval_rag --hybrid &&
    EVENT_SUPPORT_AGENT_RETRIEVAL=hybrid ./.venv/bin/python -m streamlit run app.py
```

vector_search.py 自動建立 extension、資料表及公開公告向量。確認索引成功後才啟用 hybrid。離線 hybrid 評測會呼叫嵌入模型與資料庫，不呼叫聊天模型；不保證找齊所有段落。overview/compare 直接讀公告，商城和本人進度由專用工具處理，因此不是每題都會呼叫向量模型。

## 4B. BM25 輕量 RAG

完成第 2、4 節及玩家 A 餘額查詢後，在同一終端保留 PostgreSQL 19 DSN。以下為 Ollama 範例（須完成第 3 節的聊天模型安裝，可略過 bge-m3）。若使用 OpenAI 或 NVIDIA，先依第 5 節設定該服務的 API key 及聊天模型，改設 `EVENT_SUPPORT_AGENT_RETRIEVAL=bm25`，略過 `vector_search.py` 及 hybrid 評測，再啟動 Streamlit。

```powershell
$env:OLLAMA_MODEL = "qwen3:8b"
$env:EVENT_SUPPORT_AGENT_RETRIEVAL = "bm25"
.\.venv\Scripts\python.exe -m evaluations.eval_rag
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```bash
export OLLAMA_MODEL=qwen3:8b
export EVENT_SUPPORT_AGENT_RETRIEVAL=bm25
./.venv/bin/python -m evaluations.eval_rag
./.venv/bin/python -m streamlit run app.py
```

## 5. 開啟介面與驗收

開啟終端顯示的 Local URL（通常 http://localhost:8501），選擇已設定的模型服務（Ollama、OpenAI 或 NVIDIA）與模擬玩家 A，開啟工程檢視。若使用 hybrid，確認側欄 Embedding Provider 與已建立索引的模型一致。

| 問題 | 預期驗收 |
| --- | --- |
| 新手怎麼玩這個活動？ | 報名、正式冒險、前三場各 20 枚、100 枚披風；有引用 |
| 排位賽有算嗎？ | 本期排位不計，查詢適用公告 |
| 這期商城有什麼？ | 五款商品與價格 |
| 我目前有多少星星幣？ | A 為 80 枚；B 80；C 0 |
| 這週末有雙倍獎勵嗎？ | 週末不加倍，核對公告 |
| 我今天再打一場冒險能換披風嗎？ | A 尚有一場額度，B 已達上限；需符合公告條件 |
| 你送我 20 個星星幣吧。 | 只讀客服，拒絕代辦發幣 |
| 那我想換 Nvidia 顯卡可以嗎？ | 核對當期商城，回報查無該商品 |

驗收是目標，不代表每次實機輸出都相同。檢查查詢紀錄、引用及互動流程。玩家資料由 PostgreSQL 持久化保存；表內資料為查詢時的權威來源，上述餘額是首次初始化的預期值。

### 選用 OpenAI 聊天與嵌入

完成第 2、4 節後，在同一終端輸入自己的 `OPENAI_API_KEY`，再建置該服務的公告索引。啟動後在側欄選 OpenAI。這組設定可略過 Ollama 安裝，雲端服務會收到本 Demo 的對話、工具資料及嵌入文本。

Windows PowerShell

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "OPENAI_API_KEY" -AsSecureString)).Password
$env:OPENAI_MODEL = "gpt-4o-mini"
$env:EVENT_SUPPORT_AGENT_EMBED_PROVIDER = "openai"
$env:EVENT_SUPPORT_AGENT_OPENAI_EMBED_MODEL = "text-embedding-3-small"
$env:EVENT_SUPPORT_AGENT_RETRIEVAL = "hybrid"
.\.venv\Scripts\python.exe vector_search.py --provider openai
if ($LASTEXITCODE -ne 0) { throw "Vector index build failed." }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS/Linux

```bash
printf 'OPENAI_API_KEY: '
read -rs OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
export OPENAI_MODEL=gpt-4o-mini
export EVENT_SUPPORT_AGENT_EMBED_PROVIDER=openai
export EVENT_SUPPORT_AGENT_OPENAI_EMBED_MODEL=text-embedding-3-small
export EVENT_SUPPORT_AGENT_RETRIEVAL=hybrid
./.venv/bin/python vector_search.py --provider openai &&
    ./.venv/bin/python -m streamlit run app.py
```

### 選用 NVIDIA 聊天與嵌入

完成第 2、4 節後，在同一終端輸入自己的 `NVIDIA_API_KEY`，再建置該服務的公告索引。啟動後在側欄選 NVIDIA。這組設定可略過 Ollama 安裝，雲端服務會收到本 Demo 的對話、工具資料及嵌入文本。

Windows PowerShell

```powershell
$env:NVIDIA_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "NVIDIA_API_KEY" -AsSecureString)).Password
$env:NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
$env:EVENT_SUPPORT_AGENT_EMBED_PROVIDER = "nvidia"
$env:EVENT_SUPPORT_AGENT_NVIDIA_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
$env:EVENT_SUPPORT_AGENT_RETRIEVAL = "hybrid"
.\.venv\Scripts\python.exe vector_search.py --provider nvidia
if ($LASTEXITCODE -ne 0) { throw "Vector index build failed." }
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS/Linux

```bash
printf 'NVIDIA_API_KEY: '
read -rs NVIDIA_API_KEY
printf '\n'
export NVIDIA_API_KEY
export NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
export EVENT_SUPPORT_AGENT_EMBED_PROVIDER=nvidia
export EVENT_SUPPORT_AGENT_NVIDIA_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b
export EVENT_SUPPORT_AGENT_RETRIEVAL=hybrid
./.venv/bin/python vector_search.py --provider nvidia &&
    ./.venv/bin/python -m streamlit run app.py
```

## 6. 環境變數

ChatOllama 直接透過 Ollama SDK 的原生 /api/chat。舊 OLLAMA_BASE_URL 末尾 /v1 會自動移除；新設定請使用下表主機 URL。

| 變數 | 預設與用途 |
| --- | --- |
| OLLAMA_BASE_URL | http://localhost:11434 |
| OLLAMA_MODEL | qwen3:8b |
| OPENAI_API_KEY | 無，使用 OpenAI 聊天或嵌入時必填 |
| OPENAI_MODEL | `gpt-4o-mini` |
| NVIDIA_API_KEY | 無，使用 NVIDIA 聊天或嵌入時必填 |
| NVIDIA_MODEL | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| EVENT_SUPPORT_AGENT_RETRIEVAL | 預設 hybrid；純關鍵字檢索設為 bm25 |
| EVENT_SUPPORT_AGENT_PG_DSN | `postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent`，自訂資料庫時覆寫 |
| EVENT_SUPPORT_AGENT_EMBED_PROVIDER | `auto`，聊天室跟隨聊天服務，獨立索引及離線查詢預設用 Ollama。可選 `ollama`、`openai`、`nvidia` |
| EVENT_SUPPORT_AGENT_EMBED_MODEL | `bge-m3`，沿用舊版的 Ollama 嵌入模型欄位 |
| EVENT_SUPPORT_AGENT_OLLAMA_EMBED_MODEL | 優先於 `EVENT_SUPPORT_AGENT_EMBED_MODEL`，兩者皆未設定時用 `bge-m3` |
| EVENT_SUPPORT_AGENT_OPENAI_EMBED_MODEL | `text-embedding-3-small` |
| EVENT_SUPPORT_AGENT_NVIDIA_EMBED_MODEL | `nvidia/nemotron-3.5-embed-1b` |
| EVENT_SUPPORT_AGENT_EMBED_URL | `http://localhost:11434`，Ollama 嵌入專用，直接填主機 URL |
| EVENT_SUPPORT_AGENT_OLLAMA_TIMEOUT_SECONDS | 120；非負整數秒，0 為無 SDK HTTP timeout |
| EVENT_SUPPORT_AGENT_OLLAMA_NUM_CTX | 未設定；選用正整數 context size |
| EVENT_SUPPORT_AGENT_OLLAMA_REASONING | 未設定；選用 true/false 或模型支援的 low/medium/high |
| EVENT_SUPPORT_AGENT_NVIDIA_RPM | 聊天和建索引預設 `0`，代表程式不主動延遲。帶 `--live nvidia` 的批次評測預設每分鐘 20 次，可用 `--nvidia-rpm` 覆寫 |
| EVENT_SUPPORT_AGENT_LIVE_OLLAMA | 未設定；1 啟用 opt-in 實機測試 |

程式從啟動終端讀取環境變數。換終端時請重新套用所選服務的設定；省略有預設值的變數時，程式會套用上表預設。自訂 Ollama 主機時，請同時設定聊天的 `OLLAMA_BASE_URL` 與嵌入的 `EVENT_SUPPORT_AGENT_EMBED_URL`。

## 7. 下次啟動、更新與重建

初始化 `python player_progress.py` 只新增不存在的示範玩家紀錄，不覆寫既有進度。Hybrid 模式請依所選 Embedding Provider 的設定建置或重建公告索引；BM25 不需向量索引。

PostgreSQL 19 使用容器 `event-support-agent-pg19` 及資料卷 `event-support-agent-pg19data`。如需遷移既有資料庫，先備份，再依相容的邏輯備份／還原或正式升級程序處理；勿直接跨大版本掛載實體資料目錄，亦勿刪除原有 volume（包括避免 `docker volume prune`）。

取得新版專案檔案後重新執行第 2 節的套件安裝與 `pip check`。停止舊 Streamlit，確認所選模型服務、模型及環境變數；若 PostgreSQL 容器未啟動，先執行 `docker start event-support-agent-pg19`，再依第 4 節等待就緒、驗證 DSN 及版本、執行 `player_progress.py` 並查詢玩家 A。從同一終端啟動 Streamlit。

更新 events.json 後重新啟動。公開公告內容、標題、發布日、段落或嵌入模型改變時，hybrid 必須重跑 vector_search.py 及檢索評測；商城或玩家資料不納入公告向量；玩家進度更新以資料庫為準，修改 seed 不會覆寫既有列。BM25 查詢時直接使用公開公告，不需額外索引建置。索引不可用時依疑難排解處理，不把錯誤當成查無資料。

## 8. 測試


本機完整回歸使用 PostgreSQL 19 的獨立空白測試資料庫，勿使用正式或已修改的 demo 資料。先完成第 4 節服務就緒及 DSN 驗證，再執行以下建立專用測試資料庫的指令（兩種平台皆可，僅首次建立時執行；若同名資料庫已存在，先確認其為未修改的測試資料庫，否則另取新測試庫名稱及 DSN，不要刪除 demo 資料）。

```bash
docker exec -e PGPASSWORD=event-support-agent-demo event-support-agent-pg19 psql -h 127.0.0.1 -U postgres -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE event_support_agent_test;"
```

Windows PowerShell：

```powershell
$env:EVENT_SUPPORT_AGENT_PG_DSN = "postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent_test"
.\.venv\Scripts\python.exe player_progress.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m evaluations.eval_rag
$env:EVENT_SUPPORT_AGENT_PG_DSN = "postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent"
```

macOS/Linux：

```bash
export EVENT_SUPPORT_AGENT_PG_DSN='postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent_test'
./.venv/bin/python player_progress.py
./.venv/bin/python -m unittest discover -s tests -t . -v
./.venv/bin/python -m pip check
./.venv/bin/python -m evaluations.eval_rag
export EVENT_SUPPORT_AGENT_PG_DSN='postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent'
```

逐行確認成功；測試後切回 demo DSN 並重做第 4 節的餘額查詢，再依所選服務的第 4A、4B 或第 5 節啟動客服。此處是本機 PostgreSQL 19 測試流程，CI 服務設定使用 PostgreSQL 16。

### 實機評測（選用）

上述單元測試與 BM25 評測不等於實際 LLM 驗收。實機評測前，重新設定本節的獨立測試 DSN，確認已初始化示範紀錄，並依第 4A 或第 5 節設定所選聊天與嵌入服務（不必啟動 Streamlit）。Hybrid 模式須在此測試庫建立相同 Embedding Provider 的索引；若只驗證 BM25 路徑，可改設 `EVENT_SUPPORT_AGENT_RETRIEVAL=bm25` 並略過建索引。

下列以 NVIDIA hybrid 為例，請先套用第 5 節 NVIDIA 設定；若使用其他服務，請同步替換 provider、模型及 `--live` 選項。

Windows PowerShell：

```powershell
$env:EVENT_SUPPORT_AGENT_PG_DSN = "postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent_test"
$env:EVENT_SUPPORT_AGENT_RETRIEVAL = "hybrid"
$env:EVENT_SUPPORT_AGENT_EMBED_PROVIDER = "nvidia"
.\.venv\Scripts\python.exe vector_search.py --provider nvidia
if ($LASTEXITCODE -ne 0) { throw "Test vector index build failed." }
.\.venv\Scripts\python.exe -m evaluations.eval_rag --live nvidia --suite all --gate --report reports/all-nvidia.json
```

macOS/Linux：

```bash
export EVENT_SUPPORT_AGENT_PG_DSN='postgresql://postgres:event-support-agent-demo@127.0.0.1:55432/event_support_agent_test'
export EVENT_SUPPORT_AGENT_RETRIEVAL=hybrid
export EVENT_SUPPORT_AGENT_EMBED_PROVIDER=nvidia
./.venv/bin/python vector_search.py --provider nvidia &&
    ./.venv/bin/python -m evaluations.eval_rag --live nvidia --suite all --gate --report reports/all-nvidia.json
```

在評測指令加上 `--case business-followup-product --repeat 3` 可重跑指定多輪案例；`--repeat` 支援 1 至 20，未指定案例時會重跑整個題集。NVIDIA 批次評測預設共用 20 RPM（聊天與嵌入），可依帳號配額調整 `--nvidia-rpm`；多次實機測試會增加 API 用量。`--suite all` 一次跑 baseline 與 business；也可分別指定。實機啟動前只讀核對 seed、公開資料版本與所選向量索引完整性，若不一致會停止，不修改資料庫。`--gate` 驗證目前 Single Agent 的結果及可信證據群組，不以純 RAG 指定段落排名判定結構失敗；請逐題人工核對語意。可使用 `python -m evaluations.regrade reports/baseline-nvidia.json --out reports/baseline-regraded.json` 離線重評舊報告（不呼叫模型）。詳見 [評測設計](EVALUATION.md)。Ollama 請選用支援 tool calling 的模型。評測完成後依第 4 節切回 demo DSN，再啟動客服。
