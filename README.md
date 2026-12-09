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

KlearData 历史采集通过显式来源启用。采集器读取现有环境变量 ASKLEAR_API_KEY 或 KLEARDATA_CODEX_MCP_TOKEN。按平台和统计月保留监测销量、销售额与加权均价。DuckDB 的 products_kleardata_metadata 通过 source、frequency、entity_id 和 date 与 products 关联，提供层级、原始标识、版本及采集依据。

~~~powershell
& $py -X utf8 -B -m scripts.collect_economic products --source kleardata_jd --source kleardata_tmall --source kleardata_douyin --source kleardata_pdd
& $py -X utf8 -B -m scripts.collect_economic audit-kleardata
~~~

TrendData 使用两张 ZSTD 压缩的 Parquet 表。`trends` 定义潮流及起止日期，`trend_links` 用 `trend_id` 与 `entity_type`、`entity_id` 关联 B 站视频和经济对象，支持多对多关系。视频使用 BVID，经济对象使用统一 ID。字段和存储规则见 [configs/research.yaml](configs/research.yaml)。

初始化命令创建缺少的目录和空表，可重复运行。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.init_research_data
~~~

## B 站热梗与潮流发现

[运行配置](TrendData/trend_discovery.yaml)规定研究区间、纳入标准和观测口径。流水线按月读取原始数据。重复短句、N-gram、语义群原文和反复共现的局部组合均可提名。组合按背景共现和独立作品筛选，其组成词可直接作为匹配条件。Word2Vec Skip-gram 学习站内关联，BGE-M3 和 HDBSCAN 提供语义群原文与群间关联。通过实际用法关联的变体、衍生分支共用同一潮流 ID。评论和弹幕保留发生日期和宿主语境。

逻辑回归使用已核实原文和有来源依据的弱标签区分主动采用与关注。普通长尾规则逐项分类，高频规则按预估匹配量确定每个载体的固定作品抽样概率。全期原文命中的关注量精确汇总，采用量记录实际核验的样本作品组。流水线按分区、渠道、互动深度和采集时期校正暴露量，按同源作品组计算首次采用与日度活跃。自动确认需要发现组和留出组的独立采用原文，以及校正后的传播窗口。遇到仍有歧义的用法，可以用运行目录已有的 `context_decisions.json` 或 `release_witnesses.json` 补充原文裁决。`release_witnesses.json` 的 `replay_signature` 须对应本轮全期回查，裁决按候选键放在 `decisions` 下。用 `exclude` 记录排除原因和原文，用 `narrow_to` 指定发现原文中反复出现的完整表达，后者沿用原抽样框重算传播窗口。

安装仓库依赖和 `processing/requirements-trends.txt` 后，在项目根目录顺序执行。代表月份试跑时为准备、学习、回查和验证命令加 `--preset pilot`。正式发布命令使用完整研究期。在 GB10 编码时，先用 `processing.trend_semantic sample --backend cuda` 生成语境样本。将样本中的 `context_text` 列和配置传给 GPU，运行 `processing.trend_semantic embed --samples-dir semantic_samples --model-dir model --config trend_discovery.yaml`。按月份把向量放回 `full/embeddings`，再运行聚类。下方命令使用本地 ONNX 编码。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -m processing.trend_corpus
& $py -X utf8 -B -m processing.trend_lexical
& $py -X utf8 -B -m processing.trend_semantic word2vec
& $py -X utf8 -B -m processing.trend_semantic embed --backend onnx
& $py -X utf8 -B -m processing.trend_semantic cluster
& $py -X utf8 -B -m processing.trend_evidence retrieve
& $py -X utf8 -B -m processing.trend_evidence draft
& $py -X utf8 -B -m processing.trend_evidence triage
& $py -X utf8 -B -m processing.trend_evidence validate
& $py -X utf8 -B -m processing.trend_propagation build
& $py -X utf8 -B -m processing.trend_propagation adjudicate
~~~

正式发布以候选工作簿中的「你的判断」和「并入候选编号」为准。合并条目按稿件日和独立来源去重，保留已发布条目的稳定 ID。补充候选的采用判定仍在进行时，传播表的采用量留空。六字段目录保存在 `TrendData/trends.parquet`，原文证据及日度传播记录写入配置指定的 `evidence.json` 和 `propagation.parquet`。

~~~powershell
& $py -X utf8 -B -m processing.trend_propagation publish --review-workbook $workbook
~~~

### 共同用法模型与传播回查

`processing.trend_motif` 对各来源的原文判定共同用法和直接衍生关系。发现结果经 `discovered_motif`、`motif_families` 和 `motif_replay_rule` 形成资料目录中的 `manifest.json`。清单的 `families` 和 `rules` 可以是内联列表，也可以是本目录下的 JSONL 文件。检索分支根据原文中的实际词形编译，归并以模型核对的共同用法为准。

复放按月保存精确关注量、来源家族和待判原文。用 `motif_replay_packets` 导出带发现组例证的待判原文，把输入交给 `processing.trend_motif`。推理支持 JSONL 和压缩的 JSONL 输入，`--server` 与 `--weights` 配合启动本地 llama.cpp，省略两项时复用本机已启动的模型进程。集群可用 `--shard` 分配互不重叠的输入。回收结果后，`--id-map` 将随机编号对齐本地来源。每个候选的回执齐备后即可拟合其完整观察期。

~~~powershell
& $py -X utf8 -B -m processing.trend_evidence validate --motif-input $bundle
& $py -X utf8 -B -m processing.trend_evidence validate --motif-input $bundle --verdicts $verdicts --id-map $idMap
& $py -X utf8 -B -m processing.trend_propagation build --motif-input $bundle
& $py -X utf8 -B -m processing.trend_propagation adjudicate --motif-input $bundle
~~~

## 全期视频清理

在项目根目录依次运行下列命令。第一步清理 2020-01 至 2026-08 的视频文本和重复广告，可加 `--preview YYYY-MM` 验证单月。第二步删除指定分区及已确认历史标签下的视频，并按 BV 同步清理各月的关联数据。第三步刷新机器学习语料和已确认潮流的传播统计。 [文本清理规则](configs/video_quality.yaml) · [分区清理范围](processing/video_partition_cleanup.py)

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m processing.video_quality
.\.venv\Scripts\python.exe -X utf8 -B -m processing.video_partition_cleanup
.\.venv\Scripts\python.exe -X utf8 -B -m processing.trend_propagation refresh-observation
```

视频和关联表沿用原有月分区与字段。恢复记录、广告代表 BV、同源映射及逐月执行汇总保存在 `BilibiliData/processed/video_quality`。词项和语义提名复用同一周、分区和载体中完全一致的语境，传播统计按有效 BV 汇总。 [全期验收报告](reports/video_cleanup_2026-12-08.md)

## 本地查询

环境使用 Python 3.11 及以上。首次配置时创建本地虚拟环境，再用 `python -m pip install -r requirements.txt` 安装依赖。在项目根目录查询。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts\database.py "SHOW TABLES"
~~~

数据库按月存储 ZSTD 压缩的 Parquet，DuckDB 可查询现有分区和空表。语义表沿用关联视频的发布日期分区。写入可用 [ParquetStore](scripts/database.py)，从 schema 构造 Polars 批次，读取游标后用 Checkpoint 随批次提交下一游标。运行状态保存在本地 `.state/`。

采集配置见 [configs/config.yaml](configs/config.yaml)。Hugging Face 读取使用本机 `hf auth login` 登录态或 `HF_TOKEN`。B 站登录态使用 `BILIBILI_COOKIE`。来源、续采命令和覆盖见[原始数据冻结报告](reports/raw_freeze_2026-12-06.md)及[补采前报告](reports/collection_2026-12-05.md)。
