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

经济需求字段、来源和缺失值规则见 [configs/economic_schema.yaml](configs/economic_schema.yaml)。本轮采集游戏、旅游、活动和服务。CnOpenData 来源关闭。各来源口径、字段完整率和历史覆盖见[经济需求采集报告](reports/economic_collection_2026-12-06.md)。

在项目根目录执行采集、续采和查询。每次指定一个类别，可用一个或多个 `--source` 选择来源。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic games
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic tourism
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic events
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic services
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic audit
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic query "SELECT source, frequency, count(*) FROM services GROUP BY ALL"
~~~

采集按来源和实际统计频率更新分区。同一分区以 entity_id 和 date 去重，成功写入后记录断点。DuckDB 查询在六张经济数据表中附带来源和频率列。发行、赛程和活动票价等资料保留其原始口径，经济需求字段有值时才纳入相应指标。数据与续采状态保存在本地。

TrendData 使用两张 ZSTD 压缩的 Parquet 表。`trends` 定义潮流及起止日期，`trend_links` 用 `trend_id` 与 `entity_type`、`entity_id` 关联 B 站视频和经济对象，支持多对多关系。视频使用 BVID，经济对象使用统一 ID。字段和存储规则见 [configs/research.yaml](configs/research.yaml)。

初始化命令创建缺少的目录和空表，可重复运行。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.init_research_data
~~~

## B 站热梗与潮流发现

[运行配置](TrendData/trend_discovery.yaml)引用 [研究字段规范](configs/research.yaml)。正式交付写入 `TrendData/trends.parquet`。各月语料、候选回查和规则验证都有断点。工作目录由配置指定，内部保留冻结规则、代表原文、反例、关系证据、分区传播窗口及规则可用日期。

本地沿用项目环境，安装 `processing/requirements-trends.txt`。预计算向量直接传给 BERTopic 0.17.4，安装该包时使用 `--no-deps`。GPU 环境使用已有 CUDA PyTorch、Transformers、Polars 和项目运行依赖，只传分层样本文本。运行命令在项目根目录执行。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m processing.trend_corpus --preset pilot
& $py -m processing.trend_semantic embed --preset pilot
& $py -m processing.trend_semantic cluster --preset pilot
& $py -m processing.trend_corpus
& $py -m processing.trend_lexical clauses
& $py -m processing.trend_lexical learn
& $py -m processing.trend_semantic embed
& $py -m processing.trend_semantic cluster
& $py -m processing.trend_graph
& $py -m processing.trend_evidence retrieve
& $py -m processing.trend_evidence validate
& $py -m processing.trend_association
& $py -m processing.trend_propagation build
& $py -m processing.trend_audit
& $py -m processing.trend_propagation publish
~~~

GB10 可在只有语义样本的目录中运行 `processing.trend_semantic embed --backend cuda --samples-only`。全期聚类读取试算选出的聚类粒度。复跑试算规则时，词法、图、回查、验证和时序命令同样接受 `--preset pilot`。

在 `validate` 前，根据发现集原文将拟匹配的现象及语境写入对应工作目录的 `rules.json`。验证读取冻结规则。逻辑回归读取以真实 BV 为依据的 `weak_train.json` 和 `weak_validation.json`。确认、待定及关联裁决写入 `decisions.json`，随后可估计传播周期并开展独立热搜核查。验收结果见[潮流库验收报告](reports/trend_discovery_2026-12-06.md)。


## 本地查询

环境使用 Python 3.11 及以上。首次配置时创建本地虚拟环境，再用 `python -m pip install -r requirements.txt` 安装依赖。在项目根目录查询。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts\database.py "SHOW TABLES"
~~~

数据库按月存储 ZSTD 压缩的 Parquet，DuckDB 可查询现有分区和空表。语义表沿用关联视频的发布日期分区。写入可用 [ParquetStore](scripts/database.py)，从 schema 构造 Polars 批次，读取游标后用 Checkpoint 随批次提交下一游标。运行状态保存在本地 `.state/`。

采集配置见 [configs/config.yaml](configs/config.yaml)。Hugging Face 读取使用本机 `hf auth login` 登录态或 `HF_TOKEN`。B 站登录态使用 `BILIBILI_COOKIE`。来源、续采命令和覆盖见[原始数据冻结报告](reports/raw_freeze_2026-12-06.md)及[补采前报告](reports/collection_2026-12-05.md)。
