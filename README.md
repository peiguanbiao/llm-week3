# llm-week3 — RAG 数据管道：DOCX → embedding → pgvector top-k

第 3 周学习项目：把一份公开的财政部技术标准 DOCX 解析成可检索片段，使用本地 Jina 中文 embedding 生成向量，存进 Docker 里的 PostgreSQL + pgvector，并返回 top-k 片段和来源。

**本周只做 RAG 的检索数据管道，还没有调用大模型生成回答。** 回答生成、引用与评测在第 4 周继续。

## 数据流

```text
公开 DOCX
  → python-docx 按正文顺序读取段落/表格，跟踪 H1～H4 标题路径
  → 表格每行转成「列名：值」文本，合并分组行作为 group
  → 5766 条 records（段落 1205 条 + 表格行 4561 条）
  → build_chunks.py：贪心合并到 ≤800 token，并让相邻块共享尾部记录
  → 364 个 chunk（566～800 token，全部相邻块有重叠）
  → Jina 中文 embedding：364 × 768 float32
  → PostgreSQL表 chunks.embedding vector(768)
  → 用户问题 → 768 维查询向量 → pgvector 余弦距离 top-k
  → 返回片段 + 标题路径来源
```

## 实际结果

- 原始文档：`预算管理一体化系统技术标准V2.0（20240809版-带修订说明）\3.下册.docx`
- 原始结构：1330 个段落、307 张表
- 提取：5766 条 records（段落正文 1205、表格数据行 4561）
- 切块：364 个 chunk，token 数最小 **566**、中位数 **772**、最大 **800**
- 364/364 个 chunk 在 500～800 范围内；363/363 对相邻块共享至少一条 record
- 向量：`chunk_vectors.npy`，shape **(364, 768)**，float32
- 入库：Docker 容器 `pgvector-week3` 的 `chunks` 表 364 行，`vector_dims(embedding)=768`
- `chunks.json`（约 1.0MB）和 `chunk_vectors.npy`（约 1.1MB）保留在仓库，方便直接检索；重新生成需要原始 DOCX 和模型缓存

问「数据库表要素是什么？」（内存、嵌入式 pgserver、Docker pgvector 三套实现结果一致）：

```text
1. score=0.7509 | chunk-0001
   sources: 数据技术标准 > 数据库表要素 / ... > 公共信息要素
2. score=0.5555 | chunk-0005
3. score=0.5539 | chunk-0201
```

问「预算单位零余额账户是什么？」时，top-1 是“乡镇零余额账户”（score 0.6455），但源文档里 **没有** “预算单位零余额账户”这个词。检索返回的是语义近邻，不等于正确答案；生成时要有依据、无依据时拒答。

## 文件说明

| 文件 | 作用 |
|---|---|
| `embed_demo.py` | BGE-small-zh 的三句余弦相似度小实验 |
| `semantic_search_demo.py` | 用 5 条小资料在内存里做语义 top-k 检索 |
| `inspect_docx.py` | 查看 DOCX 的段落、非空段落、表格数量及表头 |
| `inspect_blocks.py` | 按正文顺序遍历 Paragraph/Table，并记录标题路径 |
| `table_text_demo.py` | 把表格行按表头转换成带列名的文本 |
| `build_chunks.py` | **主流程 1**：公共文档 → records → `data/chunks.json` |
| `build_index.py` | **主流程 2**：364 个 chunk → Jina 向量 → `data/chunk_vectors.npy` |
| `search_chunks.py` | 内存 numpy 版 top-k 检索（不依赖数据库） |
| `pg_setup.py` | 用 pip 的嵌入式 pgserver-extend 建表并写入 364 行 |
| `search_chunks_pg.py` | pgserver-extend 的 SQL top-k 检索 |
| `pg_setup_docker.py` | 连接 Docker 中的 PostgreSQL，建表并写入 364 行 |
| `search_chunks_docker.py` | **主流程 3**：Docker pgvector 的 SQL top-k 检索 |
| `data/chunks.json` | 364 个 chunk 的文本、来源、token 数等 |
| `data/chunk_vectors.npy` | 364×768 向量矩阵 |
| `notes/week3.md` | 第 3 周学习复盘与踩坑记录 |

## 环境安装

测试环境：Python 3.14，Windows 11，Docker Desktop 4.103.0 / Engine 29.10.2，容器镜像 `pgvector/pgvector:pg17`，pgvector 1.0.0。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 是当时 D 盘环境里的直接依赖版本（fastembed、tiktoken、python-docx、numpy、psycopg[binary]、pgserver-extend）。

模型缓存默认在 `D:\life\models\fastembed_cache`，可用 `FASTEMBED_CACHE_DIR` 改。首次运行 `build_index.py` 需要下载约 0.64GB 的 Jina 模型；`search_chunks*.py` 会加载同样的缓存。

## 运行

### 1. 解析与切块

```powershell
$env:SOURCE_DOCX = "D:\path\to\3.下册.docx"   # 不设置则使用脚本里的默认 D 盘路径
.\.venv\Scripts\python.exe build_chunks.py
```

预期最后输出：

```text
records: 5766
chunks: 364
token min / median / max: 566 772.0 800
chunks in 500~800: 364
adjacent chunks with overlap: 363 / 363
```

### 2. 生成向量与内存检索

```powershell
.\.venv\Scripts\python.exe build_index.py
.\.venv\Scripts\python.exe search_chunks.py "数据库表要素是什么？"
```

`build_index.py` 第一次要加载 0.64GB Jina 模型，CPU 上实测约 2～3 分钟；`search_chunks.py` 会打印每个 top-k 的 score、id、来源路径和正文开头。

### 3. Docker pgvector（推荐）

先启动 Docker Desktop（左下角 `Engine running`）。如果镜像拉不下来，可换成内网 Registry 或可达的镜像站；本机实际使用的是 `docker.1panel.live/pgvector/pgvector:pg17`：

```powershell
docker run -d --name pgvector-week3 `
  -e POSTGRES_PASSWORD=postgres `
  -p 5432:5432 `
  -v pgvector-week3-data:/var/lib/postgresql/data `
  docker.1panel.live/pgvector/pgvector:pg17
```

等 2 秒后建表并写入 364 行：

```powershell
.\.venv\Scripts\python.exe pg_setup_docker.py
.\.venv\Scripts\python.exe search_chunks_docker.py "数据库表要素是什么？"
```

- `pg_setup_docker.py` 默认连接 `postgresql://postgres:postgres@127.0.0.1:5432/postgres`
- 可用 `DATABASE_URL` 环境变量改成其他 PostgreSQL 地址（生产环境不要把口令写在代码里）
- `search_chunks_docker.py` 的 SQL：

  ```sql
  SELECT id, token_count, sources, text,
         1 - (embedding <=> %s::vector) AS score
  FROM chunks
  ORDER BY embedding <=> %s::vector
  LIMIT 3;
  ```

  `<=>` 是 pgvector 的余弦**距离**，越小越相似；`1 - 距离` 才是相似度。

### 4. 嵌入式 pgserver-extend（无 Docker 的备用路径）

这是本机在安装 Docker 前用来先跑通 SQL 的方案，数据目录在 `D:\life\data\llm-week3-pgdata`：

```powershell
.\.venv\Scripts\python.exe pg_setup.py
.\.venv\Scripts\python.exe search_chunks_pg.py "数据库表要素是什么？"
```

它和 Docker 版都写入同一个 `chunks` 表结构、查询结果一致。Windows 上曾遇到 pgserver-extend 的 `postgres.exe` 缺少 `libwinpthread-1.dll`，本机从 Git 的 MinGW 目录复制后启动成功；换机器时优先用 Docker 路径。

## 关键设计

1. **不能只读 `doc.paragraphs`**：表格文字约 15.8 万字，段落文字约 3.15 万字，绝大部分内容在 307 张表里。按 body 原始顺序遍历并按 H1～H4 记录标题路径，来源才可靠。
2. **表格行变成可读文本**：用第一行列名和当前行值拼成 `列名：值`；`len(set(row))==1` 的合并行是分组标题，例如“一、单位信息要素”。丢弃这些行会丢失分组语义。
3. **短记录再合并成 chunk**：先拆成 5766 条 records，再贪心合并到 ≤800 token；从上一块尾部取 ≤100 token 的记录作为下一块开头。当前文档单条最大 454 token，所以重叠是「整条记录的近似重叠」，不是硬切到精确 100 token。
4. **同一模型**：查询和文档都用同一个 `jinaai/jina-embeddings-v2-base-zh`。BGE-small-zh 只支持 512 input tokens，会截断我们 566～800 的块，所以不能拿它建正式索引。
5. **token 数是近似值**：chunk 大小用 `tiktoken` 的 `cl100k_base` 估算，不是 DeepSeek 的 tokenizer，也不等于 Jina 的 tokenizer；用于工程切分估算即可。
6. **检索是召回，不是回答**：top-k 只给候选片段；是否需要、引用哪一段、证据不足时怎么说“不确定”，要在生成和评测阶段解决。

## 已知限制

- 只有 1 篇公开标准文档，364 个 chunk，不是完整财务制度库。
- 表格 chunk 包含多行记录，一个块可能有很多不相关字段，会影响精确性。
- 没有做关键词混合检索、rerank、评测集、引用生成或拒答；这些是第 4 周内容。
- 没有放大语言模型 API Key、`.env` 或内网资料；使用的是公开财政部资料。
