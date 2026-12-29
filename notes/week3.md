# 第 3 周学习复盘

> 时间：2026-12-29  
> 主题：RAG 数据管道 — embedding、文档切块、pgvector top-k  
> 仓库：https://github.com/peiguanbiao/llm-week3

## 一、本周交付

- `embed_demo.py`：用 BGE-small-zh 把三句话变成 512 维向量，算余弦相似度。
- `semantic_search_demo.py`：5 条小资料上用 query 向量做 top-k 语义检索。
- `inspect_docx.py`、`inspect_blocks.py`、`table_text_demo.py`：观察 DOCX 的段落/表格结构、按正文顺序记录标题路径、把表格行转成带列名的文本。
- `build_chunks.py`：解析公开的财政部技术标准下册；提取 5766 条 records，生成 364 个 566～800 token 的 chunk。
- `build_index.py`：用 Jina 中文 embedding 把 364 个 chunk 变成 364×768 向量。
- `search_chunks.py`：不依赖数据库的 numpy 余弦 top-k 检索。
- `pg_setup.py`、`search_chunks_pg.py`：pip 安装的嵌入式 PostgreSQL + pgvector 方案。
- `pg_setup_docker.py`、`search_chunks_docker.py`：Docker 里的 pgvector 方案；建 `chunks` 表、写入 364 行、用 SQL 做 top-k。
- `requirements.txt`、`.gitignore`、`README.md`、本文件。
- Docker 学习：安装了 WSL2 与 Docker Desktop；理解 WSL2、Docker Engine、镜像、容器、卷和端口映射的关系。

## 二、现在能讲清楚的核心

### 1. embedding 与余弦相似度

- embedding 把文本映射成固定维度的数字向量；BGE-small-zh 是 512 维，Jina 中文是 768 维。
- 单个数字没有直观意义；看方向和相近程度。
- 余弦相似度：

  ```text
  cosine(a, b) = dot(a, b) / (|a| * |b|)
  ```

- 实测：
  - “财政支付...” vs “国库集中支付...”：0.6732
  - 同一句 vs “杭州今天天气”：0.2351
  - 把第三句改成财政相关后：0.6667 / 0.7371
- 余弦相似度用于**相对排序**；没有“超过 0.8 才算相关”的统一阈值。
- 查询向量和文档向量必须由同一个模型生成，否则不在同一个向量空间。

### 2. DOCX → records

- `doc.paragraphs` 和 `doc.tables` 是两个独立列表；按顺序遍历 `document.element.body.iterchildren()` 才能保留正文顺序。
- 用 `p.style.name` 的 `Heading 1/2/3/4` 维护当前标题路径，例如：

  ```text
  数据技术标准 > 数据库表要素 > 公共信息要素
  ```

- 文档有 1330 个段落、307 张表。只读段落只能拿到约 3.15 万字；表格约 15.8 万字，**大部分内容在表里**。
- 表格第一行是表头；每行转成 `序号：1；库表要素编号：BE00001；名称：主键；...`。空值不输出。
- 如果一行所有单元格文本相同，那是合并单元格形成的分组标题（如“一、单位信息要素”），要保存为 `group`，把 `分组：一、单位信息要素；` 加到后续行，而不是当普通数据行嵌入。
- 共得到 5766 条 records（段落正文 1205 + 表格数据行 4561）。

### 3. chunk 与 overlap

- 直接把 572 行的整张表当一个块太大，所以先把表格拆成行级 records，再合并。
- `build_chunks.py` 用贪心：从 start 开始往后加，一旦加入下一条后 token >800 就结束当前块。
- 下一块的起点从前一块 tail 回退：找末尾合计 ≤100 token 的 records；若单条就超过 100，也至少带最后一条，保证相邻块有重叠。
- 最终 364 个 chunk：min 566 / median 772 / max 800 token；364/364 在 500～800；363/363 对相邻块有重叠。
- token 数用 `tiktoken` 的 `cl100k_base` 估算，不是 DeepSeek 的 tokenizer。
- 每个 chunk 保存 `text`、`sources`、`record_ids`、`token_count`、`source_file`；`text` 里在章节切换时插入 `【来源：…】`，方便后面生成引用。

### 4. 索引与检索

- 起初用 BGE-small-zh 做相似度演示，但它最大只能输入 **512 token**，会截断我们的 566～800 token chunk。正式索引用 `jinaai/jina-embeddings-v2-base-zh`（8192 token、768 维、约 0.64GB）。
- `build_index.py`：364 个 chunk → `list(model.embed(...))` → `np.array` 形状 `(364,768)` → `chunk_vectors.npy`。
- 余弦 top-k：

  ```python
  chunk_norms = np.linalg.norm(vectors, axis=1)
  query_norm = np.linalg.norm(query_vector)
  scores = (vectors @ query_vector) / (chunk_norms * query_norm)
  ```

- pgvector SQL：

  ```sql
  SELECT id, token_count, sources, text,
         1 - (embedding <=> %s::vector) AS score
  FROM chunks
  ORDER BY embedding <=> %s::vector
  LIMIT 3;
  ```

  `<=>` 是余弦**距离**，越小越近；`1 - 距离` 是相似度。

- 问“数据库表要素是什么？”top1 = `chunk-0001`，score 0.7509，正文就是定义。三套实现（内存 / pgserver / Docker）top3 完全一致：0.7509 / 0.5555 / 0.5539。
- 问“预算单位零余额账户是什么？”top1 是“乡镇零余额账户”。我检查了 364 个 chunk：“预算单位零余额账户”出现 **0 次**，只有“乡镇零余额账户”等。
  - 这说明向量检索返回 **最相似的 top-k，不保证是正确答案**。
  - 下一步生成回答必须有依据和来源；资料不足要允许说“不确定/资料中没有”，不能直接把近邻当答案。

### 5. Docker 和 WSL2

- WSL = Windows Subsystem for Linux；WSL2 是轻量 Linux 虚拟机，有真实 Linux 内核。`wsl --install --no-distribution` 只装平台和内核，没有装 Ubuntu。
- Docker Desktop 使用 WSL2 的 `docker-desktop` 发行版。`wsl -l -v` 只看到 `docker-desktop`，看不到 pgvector 容器，因为**容器不是 WSL 发行版**，而是 Docker Engine 管理的隔离进程。
- Docker Engine 是后台服务端（`docker version` 的 Server）；`docker` 命令是客户端，经由 named pipe 连接 Engine。
- 镜像 Image = 包含程序、JRE/运行库、启动命令的只读模板；容器 Container = 从镜像启动的实例；Volume = 持久化数据；端口映射 `5432:5432`。
- Docker 与 Java 部署的类比：原来要在 Linux 上装 JDK、上传 jar、写启动脚本；现在把 JRE + jar + ENTRYPOINT 打进镜像，服务器只需 Docker Engine，`docker pull` + `docker run`。JAR 还在，只是在镜像里。每台机器的环境配置和数据库密码要通过环境变量/配置文件传入，数据库数据要 volume。
- 部署传输两种方式：Registry `docker push` / `docker pull`；离线 `docker save` → scp → `docker load` → `docker run`。不要把 `/var/lib/docker` 直接拷贝当部署。
- Linux 服务器不需要 Docker Desktop/WSL；Linux 内核本来就在。Windows 本机才需要 WSL2 来给 Docker 提供 Linux 内核。

## 三、实际踩的坑

1. **BGE-small 的 512 token 截断**：一开始用 BGE 做演示，但到 500～800 chunk 时不能直接建索引，查了 `TextEmbedding.list_supported_models()` 的描述后换成 Jina（8192 tokens）。
2. **VS Code 的 Unicode 警告**：打开 `chunks.json` 时提示“不明确的 Unicode 字符”，是 VS Code 对中文标点/全角符号的混淆提示，不影响 JSON 或模型。
3. **Docker Hub 拉取超时**：本机网络直连 `registry-1.docker.io` 失败；改用可访问的 `docker.1panel.live` 镜像拉取 `hello-world` 和 `pgvector/pgvector:pg17`。
4. **Docker Desktop on Windows 的 WSL2 / 管理员权限**：WSL 安装需管理员终端；Docker Desktop 命令行安装参数：

   ```text
   --installation-dir=D:\Docker\Docker
   --wsl-default-data-root=D:\Docker\wsl-data
   ```

   都在 D 盘。
5. **pgserver-extend 启动失败**：`postgres.exe` 以 `0xC0000135` 退出；用 pefile 检查 imports 发现缺 `libwinpthread-1.dll`，从本机 Git 的 MinGW 目录复制到它的 `pginstall\bin` 后正常。换机器时优先用 Docker。
6. **docker CLI 的 PATH**：新安装后旧终端可能找不到 `docker` 或 `docker-credential-desktop`；新开终端后正常。
7. **闭合 psql 的方式**：在 `postgres=#` 用 `\q` 退出，不要误停容器；容器详情页的 Logs 中“database system is shut down / server stopped”是 initdb 阶段正常现象，后面“database system is ready to accept connections”才是最终启动完成。

## 四、局限与下周

本周只做到检索。仍未解决：

- 只有一篇公开标准（364 chunk），不代表真实多文档知识库；
- 纯向量检索可能返回语义近邻而非精确答案；
- chunks 可能混合多个表格字段；没有混合检索/关键词/rerank；
- 没有用 LLM 生成带引用的答案，也没有评测集。

第 4 周目标：

- 用 top-k 片段构造提示词，回答时带 `[来源: …]` 引用；资料不足要明确说无法回答；
- 混合检索（向量 + 关键词）、rerank；
- 建 50 条 QA 评测集，计算命中率、准确率、拒答率，并比较改动前后。
