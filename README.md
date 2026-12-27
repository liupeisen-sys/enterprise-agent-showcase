# Data Desk · 企业数据知识 Agent

面向电信数据分析的可演示项目：按权限检索表结构、指标口径和 JOIN 指南，知识问答可选用 LLM 合成带引用的摘要。口径有歧义时追问，缺证据或不具权限时停止，只有受审模板能产出待人工复核的 PostgreSQL SQL 草稿。应用没有业务库执行接口。

[2 分钟脱敏演示（历史版本）](docs/enterprise-agent-demo.mp4) · [工程手册](docs/handbook.md) · [工程手册 PDF](docs/enterprise-agent-handbook.pdf) · [数据卡](data/DATA_CARD.md) · [PostgreSQL 逐题报告](reports/github-actions-verified/postgres-ablation.json)

下方实测来自 GitHub Actions 的 72 条部署回归，覆盖 PostgreSQL/pgvector 检索、LangGraph 流程、HTTP 接口、Redis 回读与 SQLGlot 静态审计。仓库和演示仅使用合成语料：7 张虚构表、30 条知识文档，不含原始工作簿、SQL 手册、企业表名、记录、旧索引或日志。

## 1. 先跑起来：Windows / macOS / Linux

推荐 Docker Desktop 或 Docker Engine（Linux containers，Docker Compose v2）。解压后进入包含 `compose.yaml` 的目录。PowerShell：

```powershell
cd enterprise-agent-v3
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
```

macOS/Linux 用 `cp .env.example .env` 和 `curl -fsS http://localhost:8000/health`。首次拉取镜像与安装依赖需要网络。等待一次性 `seed` 服务退出 0；服务只绑定本地回环地址，PostgreSQL 和 Redis 不映射宿主机端口。

1. 打开 [本地任务工作台](http://localhost:8000/)，可直接试知识问答。试“多表 JOIN”时，先在令牌框手动填入本地配置的 analyst 令牌，再点“运行 Agent”。
2. 试“歧义口径”和“权限拒答”。[OpenAPI 页面](http://localhost:8000/docs) 可查看调用参数。
3. 健康响应中的 `backend=postgresql-pgvector`、`state=redis`、`runtime=langgraph` 才表示跑在目标栈。评测卡优先展示仓库归档的 PostgreSQL 报告；若回退到内存报告会明确标注。无论展示哪个报告，都不是当前请求的实时延迟。
4. 用后附部署验收命令验证 **真实存储、Redis TTL、LangGraph、SQL AST**。如启动失败，先看 `docker compose ps -a` 与 `docker compose logs --tail 100 postgres seed api`。结束执行 `docker compose down`，不删除数据卷。

`/v1/agent` 只接收问题和检索模式。合成 demo 的本地 analyst/viewer 令牌由 `.env.example` 提供，浏览器不会预填或自动发送令牌。无令牌时仅是 viewer，且不会调用模型。不要将演示配置用于公网。

### 可选：开启 OpenAI 知识问答

默认关闭，无需 API Key。只用随仓库提供的合成语料与示例问题测试；开启后，收到有效 demo Bearer 令牌的知识问答可能把问题和最多 4 段授权摘录发送到 OpenAI。不要输入真实客户信息、内部资料或凭据；演示开关不等同于数据脱敏或生产合规。调用使用 [Responses API 的严格 JSON Schema](https://developers.openai.com/api/docs/guides/structured-outputs)，并设 `store=false`；这不是供应商零保留承诺。

**Docker Compose：** 在本机的 `.env`（不要提交）设置下列选项，再执行 `docker compose up --build -d`：

```dotenv
KB_LOCAL_DEMO=1
KB_LLM_PROVIDER=openai
KB_LLM_ALLOW_OUTBOUND=1
KB_LLM_MODEL=gpt-4.1-mini
OPENAI_API_KEY=<在本机填写>
```

**不装 Docker：** [下文的 Python 参考模式](#不用-docker-的本地参考模式)也能接入同一模型。在启动进程的终端把上述配置设为环境变量（PowerShell 使用 `$env:变量名 = "..."`），另外设置 `KB_DEMO_VIEWER_TOKEN`；Python 不会自动载入 `.env`。在工作台手动填入 viewer 令牌并问「demo_invoice 的 billing_month 字段是什么格式？」。请勿把 OpenAI Key 填进网页；网页接受的是项目自己的 demo 令牌。

看到响应 `usage.generation_backend=openai_responses` 且 `citations` 非空，才表示使用了模型摘要。程序校验引用 ID 和原文引句，不能证明生成答案的每个判断都正确。超时、模型拒绝、证据不足或格式不合规时回退到原文检索结果，`usage.llm_status` 说明原因。模型尝试后的输入/输出 Token 用供应商回报值；未收到用量或实际费用未知时以 `null` 表示，不能记成 $0。服务启动和健康探测不会调用模型；已启用但注册配置无效会在启动时报错。

### 不用 Docker 的本地参考模式

需要 Python 3.12。该模式不使用 SQLite、PostgreSQL 或 Redis。不安装 LangGraph/SQLGlot 也可验收同一图的节点和策略；SQL 预览会注明 `template_only`。PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.3.5 fastapi==0.141.1 uvicorn==0.38.0 httpx==0.28.1
$env:PYTHONPATH = "src"
$env:KB_LOCAL_DEMO = "1"
$env:KB_GRAPH_RUNTIME = "local"
$env:KB_DEMO_ANALYST_TOKEN = "local-analyst-demo-only"
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn enterprise_kb.api:app --host 127.0.0.1 --port 8000
```

macOS/Linux 把 Python 路径改成 `.venv/bin/python` 并用 `export` 设置环境变量。旧环境如配置了 `KB_DATABASE_URL` 或 `KB_REDIS_URL`，本地参考运行前取消这两个变量。部署环境中可用 `python -m pip install -e ".[dev]"` 安装完整固定的直接依赖。

## 2. 系统边界与源码

```mermaid
flowchart TD
    A["请求 / 服务端身份"] --> B["授权和口径判断"]
    B -->|拒绝或澄清| G["返回状态与轨迹"]
    B -->|允许| C["按租户与角色召回"]
    C --> D["证据检查"]
    D -->|首轮缺表| C
    D -->|证据充分：知识问答| E["原文摘录或可选 LLM 摘要"]
    D -->|证据充分：SQL| F["模板草稿与静态校验"]
    D -->|证据不足| G
    E --> G
    F --> G
    G --> H["Redis 900 秒运行摘要"]
```

- `store.py`：PostgreSQL 倒排表与符号表，pgvector 精确余弦，16 维文档 LSA 分量后补零至 `vector(32)`；只从语料拟合，不使用评测问题或标签。RRF 以三路排名融合（固定 `c=20`）；应用层 ACL 过滤在各路评分之前。读连接池与入库角色分开，检索多路和装配共享只读快照。
- `graph.py` / `policy.py`：真实 LangGraph StateGraph 及显式本地参考执行器，同一组普通函数、条件边和 12 步预算。SQL 缺表最多补搜一次；没有通用执行工具。部署态 SQLGlot 审计仅处理已登记的静态模板。批准标记是供人审阅，不是已实现审批系统。
- `api.py`：FastAPI、服务端令牌映射；Redis 仅存状态、模式、节点、时延（TTL 900 秒），不存问题、答案、SQL 或授权决策。应用不是生产级 IAM/RLS；没有持久会话、并行 Agent 或在线 A/B 流量数据。
- `llm.py`：仅在已授权的 demo 知识问答中尝试一次模型调用。模型不参与身份判断、检索策略或 SQL 分支，没有数据库工具。默认保留抽取式答案。非 SQL 问答的证据判断较轻，72 条题不是开放域或生产安全验证。

## 3. GitHub Actions 完整栈实测

<!-- live-evidence:start -->

报告采集时间：**2026-12-25 20:29 PST**（12 月 26 日 04:29 UTC）。PostgreSQL **17.10**、pgvector **0.8.2**、Redis 服务端 **7.4.12**、LangGraph **1.0.10**、SQLGlot **30.18.0**。题集与语料指纹、逐题分数和计时汇总已复核。

| 检索模式 | Recall@5 | NDCG@5 | MRR@5 | MAP@5 | 全证据@5 | P50 / P95 ms | 平均上下文单位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.752 | 0.774 | 0.902 | 0.624 | 0.419 | 4.886 / 6.607 | 488.9 |
| 符号 | 0.427 | 0.426 | 0.523 | 0.377 | 0.226 | 0.817 / 1.287 | 199.7 |
| LSA 向量 | 0.772 | 0.809 | 0.919 | 0.675 | 0.452 | 26.760 / 30.980 | 482.6 |
| 混合 RRF | 0.803 | 0.857 | 0.981 | 0.723 | 0.516 | 31.332 / 37.097 | 484.0 |

- **2,016 次 PostgreSQL 检索**：72 题 × 4 组 × 7 轮；K=5。62 题有排序标注。RRF 相对同后端 BM25 的 Recall@5 增加 **5.1 个百分点**；18 条多表题上增加 **9.2 个百分点**（62.5% → 71.7%）。RRF 在这份小语料上质量最好，但检索延迟也最高。
- **72/72 直接 LangGraph 用例通过、72/72 HTTP 用例通过、72/72 Redis 摘要回读一致**。结果分布为回答 24、SQL 草稿 18、需澄清 10、拒绝 10、无证据 10。18 份 SQL 草稿均经 SQLGlot PostgreSQL 方言审计，仍需人工复核、始终未执行。
- **288/288 组 PostgreSQL Top-5 文档及其顺序与内存基线一致**。这是当前题集的迁移一致性，不是 PostgreSQL 提升相关性的证据。
- 检索耗时包括数据库查询与文档装配，不包含 HTTP 或 Redis。72 次 `/v1/agent` 请求另测得 P50/P95 **35.909 / 49.934 ms**，不含随后独立发出的 Redis 摘要回读请求。上下文按 Unicode 词法单位计，不是供应商 Token。
- 与 2026-12-23 的同口径运行相比，逐题状态和排序结果一致，本次延迟较高。两次运行不足以确定持续回归或其原因，时延也不代表生产 SLA。

<!-- live-evidence:end -->

原始产物：[四组逐题消融](reports/github-actions-verified/postgres-ablation.json) · [HTTP / Redis / SQLGlot 验收](reports/github-actions-verified/deployment-evidence.json) · [数据库版本、权限与 TTL 检查](reports/github-actions-verified/storage-smoke.json)。这是合成回归集，不代表独立盲测、业务 SQL 执行正确性或生产安全验收。

### 本地内存基线（历史对照）

总计 **72 题、2,016 次检索**（四通道 × 七轮，预热后打乱顺序）。24 目录/口径、18 多表、10 歧义、10 越权、10 无证据。前 62 题有分级相关文档，计算下表排名指标；全部 72 题用于时间/上下文统计和单独的流程状态回归。K=5，逐题报告包含候选 ID、相关性指标和重复时延。

| 模式 | Recall@5 | NDCG@5 | MRR@5 | MAP@5 | P50 / P95 ms | 平均上下文单位 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.752 | 0.774 | 0.902 | 0.624 | 0.136 / 1.887 | 488.9 |
| 符号 | 0.427 | 0.426 | 0.523 | 0.377 | 0.029 / 0.090 | 199.7 |
| LSA 向量 | 0.772 | 0.809 | 0.919 | 0.675 | 0.265 / 5.185 | 482.6 |
| 混合 RRF | 0.803 | 0.857 | 0.981 | 0.723 | 0.412 / 4.899 | 484.0 |

这是 **MemoryStore + CPU 的本地检索用时**，不是网络/E2E、pgvector 线上性能、并发吞吐或 SLA。上下文使用实际序列化文本的 Unicode 词法计数，不是供应商 Token。

RRF 的 Recall@5 高于 BM25 约 5.1 个百分点，但全体有标注题的“全部相关证据都进入前五”仅 51.6%，不能用 MRR 代替多证据完整性。与语料同项目编写的 72 条题是回归集、不是独立盲测；本地状态 72/72 不代表 SQL 实际执行正确或公开发布后的准确率。

### 复现与部署验收

```bash
# 已按上文激活环境或显式设置 PYTHONPATH=src；不配置外部数据库
python benchmark.py --policy --runtime local --repeats 7 --output reports/ablation-local-rerun.json

# 默认容器为真实存储与 LangGraph 模式
docker compose exec -T api python -m enterprise_kb.storage_smoke
docker compose exec -T api python benchmark.py --policy --require-postgres --repeats 7 --output /tmp/postgres-ablation.json
docker compose cp api:/tmp/postgres-ablation.json ./reports/postgres-ablation.json
```

旧内存报告和演示录像仍作为本地参考；GitHub Actions 的完整部署结果见上节，两个环境的延迟不可直接用来估计迁移造成的性能损益。

### Windows：一次收集三份证据

1. 打开 Docker Desktop，确认可运行 Linux 容器。在包含 `compose.yaml` 的目录执行 `docker version` 与 `docker compose version`；第一条应显示 Server。Docker 未启动或 WSL 有问题时见 [官方安装文档](https://docs.docker.com/desktop/setup/install/windows-install/)。
2. 如果没有 `.env`，执行 `Copy-Item .env.example .env`。只使用打包的合成目录；脚本不适用于生产数据库。
3. 在 PowerShell 执行 `powershell -NoProfile -File .\tools\run-live.ps1`。若组织策略不允许执行本地脚本，保留策略，改为使用下方手工命令。脚本不会覆盖已存在的 `reports/live-evidence`。
4. 完成后上传 `reports/live-evidence` 下三份 JSON：`storage-smoke.json`、`deployment-evidence.json`、`postgres-ablation.json`。如果失败，发已生成的报告以及第一个失败步骤的错误；不要发 `.env`、凭据或无关日志。脚本默认使用单独的 Compose 项目 `enterprise-agent-v3-verify`；确认取到证据后，执行 `docker compose -p enterprise-agent-v3-verify down` 停止它并保留数据卷。若此前已有应用占用 8000，先停止旧项目或把 `.env` 的 `KB_PORT` 改为未占用的端口。

可手工逐条执行，适合定位故障：

```powershell
$env:COMPOSE_PROJECT_NAME = "enterprise-agent-v3-verify"
docker compose up --build -d
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
New-Item -ItemType Directory -Path reports/live-evidence
docker compose exec -T api sh -c 'python -m enterprise_kb.storage_smoke > /tmp/storage-smoke.json'
docker compose cp api:/tmp/storage-smoke.json ./reports/live-evidence/storage-smoke.json
docker compose exec -T api python tools/deployment_check.py --output /tmp/deployment-evidence.json
docker compose cp api:/tmp/deployment-evidence.json ./reports/live-evidence/deployment-evidence.json
docker compose exec -T api python benchmark.py --policy --require-postgres --repeats 7 --output /tmp/postgres-ablation.json
docker compose cp api:/tmp/postgres-ablation.json ./reports/live-evidence/postgres-ablation.json
```

等待 `seed` 退出 0 且 `/health` 返回 `postgresql-pgvector / redis / langgraph` 再继续。SQLite、本地内存模式或 HTTP 健康单项通过均不能作为完整验收。

### GitHub Actions：不在 Windows 安装 Docker

将本项目目录作为私有仓库根目录提交到默认分支，包括隐藏的 `.github/workflows/storage-ci.yml`（不要提交 `.env`）。推送通常会自动运行；也可在 **Actions → Real storage and agent smoke → Run workflow** 手动运行默认分支。[手动运行工作流](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)

打开该次运行页面，在 **Artifacts** 下载 `postgres-live-evidence`。如启动后首次探测连接被重置，确认工作流的 `/health` 调用含 `--retry-all-errors`；如果始终失败，查看第一个红色步骤和 `api` 的启动日志。[下载工作流产物](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)

72 条部署回归无需配置 API Key，手动运行时保留默认选项即可。Actions runner 是临时的，不提供常驻网页。

### 有证据后更新 README 和 PDF

`python tools/verify_evidence.py reports/live-evidence` 会拒绝错误后端、题集不匹配、不完整的七轮与未通过的用例。验收脚本会分别跑四通道检索、72 个直接图用例，以及 72 个 HTTP 用例与 Redis 读回。直接检索的计时不包含 HTTP 或 Redis；HTTP 用例时间随逐题报告单列。

如果你要自行生成候选文档，用 Python 安装 `reportlab`，再执行：

```powershell
python -m pip install reportlab
python tools/publish_evidence.py reports/live-evidence outputs/verified
```

生成的 README/PDF 另存，保留内存基线。归档 JSON 不会被脚本覆盖；如果采用新一轮结果，需将与表格对应的三份 JSON 一起更新，再核对实际日志。

## 4. 发布与归档

将解压后的这个目录作为新仓库根目录。先查看文件列表，公开提交前不要加入 `.env`、企业源数据或生产报告；可先建立私有仓库，推送后在 Actions 页查看验收与报告产物。此包不包含远程仓库目标或账号操作。

建好你有权限的空仓库后，在解压目录运行：

```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Release enterprise data agent v3"
git remote add origin <YOUR_REPOSITORY_URL>
git push -u origin main
```

如果 GitHub 页面不内联播放仓库内的 MP4，可以点 README 的链接下载，或把同一个 MP4 作为 GitHub Release 附件。报告的本地实测值与将来的 Actions 产物使用不同文件名；不要把本地表覆盖成远程结果的证明。

对外分享只归档已审查的提交：`git archive --format=zip --prefix=enterprise-agent-v3/ -o ../enterprise-agent-v3.zip HEAD`。这样不会把 `.git/`、未跟踪的 `.env` 或本地缓存带入压缩包；若误把敏感文件提交进历史，归档前仍要核对跟踪文件。

参考：[LangGraph 条件边](https://docs.langchain.com/oss/python/langgraph/use-graph-api)、[pgvector](https://github.com/pgvector/pgvector)、[Redis SET 与 TTL](https://redis.io/docs/latest/commands/set/)。
