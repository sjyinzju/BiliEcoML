# BiliEcoML

《经济学中的机器学习》课程个人作业，研究 B 站网络文化潮流与短期经济需求的关系。研究期为 2020-01-01 至 2026-08-31，实证单位为经济对象－日期，关注直接需求、关联消费、跨产业溢出、传播时滞和异质性。研究设计见 [AGENTS.md](AGENTS.md)。

| 目录 | 用途 |
| --- | --- |
| configs/ | 字段规范、采集和研究配置 |
| scripts/ | 数据采集及通用工具 |
| processing/ | 数据清洗、语义增强和潮流分析 |
| analysis/ | 经济实证、模型和可视化 |
| reports/ | 数据质量、实验结果和研究报告 |
| BilibiliData/ | X，B 站原始数据、热梗语义和潮流传播特征 |
| EconomicData/ | Y，商品、游戏、电影、旅游、赛事活动和服务消费 |
| TrendData/ | 公共热梗和潮流库，关联 B 站内容及经济对象 |

## 经济需求和公共潮流库

EconomicData 按类别、来源、实际统计频率和统计期起始年月组织，路径为 `EconomicData/{category}/{source}/{frequency}/{year}/{year_month}.parquet`。周、月、季度和年度指标保留原统计频率。同一经济对象跨来源复用 `category:object_key`。

经济需求发生地限定为中国大陆。字段和来源口径见 [configs/economic_schema.yaml](configs/economic_schema.yaml)，历史覆盖、质量检查和可用的实证样本见 [经济需求采集报告](reports/economic_collection.md)。价格作为控制变量。Steam 全球在线人数和按简体中文筛选的评价量保存在原 Parquet 分区，可通过 DuckDB 的 `games_auxiliary` 查询。

在项目根目录按类别采集。支持重复指定 `--source`、`--year` 或 `--object`。指定对象时使用完整的 `entity_id`。采集进度保存在本地，更新后可以继续执行同一命令。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -m scripts.collect_economic products
& $py -X utf8 -B -m scripts.collect_economic games
& $py -X utf8 -B -m scripts.collect_economic movies --source endata_cn_monthly
& $py -X utf8 -B -m scripts.collect_economic tourism --source hainan_tourism_monthly --year 2024
& $py -X utf8 -B -m scripts.collect_economic events --source cfl_fbref_attendance
& $py -X utf8 -B -m scripts.collect_economic services --source mot_province_urban
& $py -X utf8 -B -m scripts.collect_economic audit
& $py -X utf8 -B -m scripts.collect_economic query "SELECT source, frequency, count(*) FROM services GROUP BY ALL"
~~~

中超历史归档读取使用 Rscript。海南统计月报和心动财报的文本提取使用 `pdftotext`。同一来源和频率以对象 ID 和统计期起日为键去重。跨来源观测保留出处，实证时按定义挑选序列。六张 DuckDB 表附带来源和频率。数据与续采断点保存在本地。

TrendData 使用两张 ZSTD 压缩的 Parquet 表。`trends` 定义潮流及起止日期，`trend_links` 用 `trend_id` 与 `entity_type`、`entity_id` 关联 B 站视频和经济对象，支持多对多关系。视频使用 BVID，经济对象使用统一 ID。字段和存储规则见 [configs/research.yaml](configs/research.yaml)。

初始化命令创建缺少的目录和空表，可重复运行。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.init_research_data
~~~

## B 站热梗与潮流发现

[运行配置](TrendData/trend_discovery.yaml)定义研究区间、纳入标准和观测口径。主流程按月处理原始分区，从词法候选和独立语义抽样提名。Codex 阅读候选原文及宿主语境，标注可区分的用法。逻辑回归回查评论、弹幕和视频里的主动采用。传播统计按分区和渠道校正可观测 BV 及互动深度，并使用同源作品组复现传播窗口。

先安装仓库依赖和 `processing/requirements-trends.txt`，再从项目根目录执行。代表月份试跑时，给语料、提名、回查和传播命令都加上 `--preset pilot`，使用运行目录下的 `pilot`。正式发布使用 `full`。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'BilibiliData/.state/trend_discovery/full'
& $py -X utf8 -B -m processing.trend_corpus
& $py -X utf8 -B -m processing.trend_lexical
& $py -X utf8 -B -m processing.trend_semantic cluster
& $py -X utf8 -B -m processing.trend_evidence retrieve
& $py -X utf8 -B -m processing.trend_evidence review-inputs
~~~

根据 `$run/review_inputs.json` 的候选索引、`$run/retrieval` 的原文和 `$run/context_use` 的月度分类结果，整理当轮 `$run/context_decisions.json`。文件为 JSON 数组。每项用 `candidate_keys` 引用当轮候选键，用 `status` 记录判断。确认有共同玩法的记录用 `adoption`，提供 `name`、`category`、具体的 `definition`、`branches` 和 `witnesses`。出处查不到时将 `origin` 写为 `unknown`。每个匹配分支是一组需要共同出现的词，备选分支分别列出。至少引用两个不同来源组的发现侧作品，格式为 `{"bvid": "作品 BV", "quote": "可逐字回查的原文"}`。排除的候选附上 `reason`。

~~~powershell
& $py -X utf8 -B -m processing.trend_evidence validate
& $py -X utf8 -B -m processing.trend_propagation build
~~~

交叉阅读 `$run/propagation.json` 的复现窗口和 `$run/matched/*.json` 的留出语境，同一作品组的机械传播和围观只计关注。把有充分证据的结论写入 `$run/release_witnesses.json`，文件以冻结规则的 `key` 为键。每项含 `validated` 和 `witnesses`。引用格式沿用上一步，至少覆盖复现窗口内两个独立的留出采用组，并简述共同用法。材料不足的候选留待复查。

~~~powershell
& $py -X utf8 -B -m processing.trend_propagation adjudicate
& $py -X utf8 -B -m processing.trend_audit --before-publication
& $py -X utf8 -B -m processing.trend_propagation publish
& $py -X utf8 -B -m processing.trend_audit
~~~

发布前的独立验收使用保留的热搜和榜外材料。发布后读回 `TrendData/trends.parquet`，逐条核对六个正式字段和原文证据。代表 BV、条件关键词、同源判断、独立采用、各轮窗口及候选去向保存在运行配置指定的 `evidence.json` 和 `propagation.parquet`。

## 本地查询

环境使用 Python 3.11 及以上。首次配置时创建本地虚拟环境，再用 `python -m pip install -r requirements.txt` 安装依赖。在项目根目录查询。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts\database.py "SHOW TABLES"
~~~

数据库按月存储 ZSTD 压缩的 Parquet，DuckDB 可查询现有分区和空表。语义表沿用关联视频的发布日期分区。写入可用 [ParquetStore](scripts/database.py)，从 schema 构造 Polars 批次，读取游标后用 Checkpoint 随批次提交下一游标。运行状态保存在本地 `.state/`。

采集配置见 [configs/config.yaml](configs/config.yaml)。Hugging Face 读取使用本机 `hf auth login` 登录态或 `HF_TOKEN`。B 站登录态使用 `BILIBILI_COOKIE`。来源、续采命令和覆盖见[原始数据冻结报告](reports/raw_freeze_2026-12-06.md)及[补采前报告](reports/collection_2026-12-05.md)。
