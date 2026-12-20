# BiliEcoML

《经济学中的机器学习》课程个人作业。研究题目为《从网络注意力到经济需求：网络文化现象和短期经济现象变动关联网络的机器学习实证研究》。区间为 2020-01-01 至 2026-08-31，经济实证单位为经济对象－日期。[研究约定](AGENTS.md)

## 研究成果与复现

从[六问结论与论文图表](reports/study/07_synthesis.md)或[数据、图表和复现索引](reports/study/00_index.md)进入。调整传播规模和时长后，潮流更容易连接经济终点。六领域 31,862 个对象期的[共同检验](reports/study/03_response/F03_03.pdf)显示，注意力增加时，相关对象的增速排名平均高 0.46 个百分点，前后段方向变化。[量价和消费链](reports/study/03_response/T03_14.csv)区分单品、同类对照、实际游客与住宿收入。[留领域模型](reports/study/05_heterogeneity/F05_04.pdf)检验传播条件，未来预测单独冻结历史表达图。

已有前序结果时，追加 `5 7` 重算共同回归、异质性和最终核验。商品研究复用本地 `.state/economic/` 的商业主题与单品匹配文件，详见索引。

在有本地研究数据的项目根目录执行 `.\.venv\Scripts\python.exe -X utf8 -B -m analysis.study`。追加阶段号可单独重算，`--resume 3` 从经济实证续至最终复核，`--rebuild` 从视频和互动重建本地稀疏断点。

| 目录 | 用途 |
| --- | --- |
| configs/ | 字段规范、采集和研究配置 |
| scripts/ | 数据采集及通用工具 |
| processing/ | 视频数据清洗、现象发现、经济对象与需求网络学习 |
| analysis/ | 经济实证、模型和可视化 |
| reports/ | 数据质量、实验结果和研究报告 |
| BilibiliData/ | B 站原始库、清洗成果、监督样本和现象传播数据 |
| EconomicData/ | Y，商品、游戏、电影、旅游、赛事活动和服务消费 |
| TrendData/ | 文化经济关联网络、中文查阅表 |

## 经济需求数据

EconomicData 按类别、来源、实际统计频率和统计期起始年月组织，路径为 `EconomicData/{category}/{source}/{frequency}/{year}/{year_month}.parquet`。周、月、季度和年度指标保留原统计频率。同一经济对象跨来源复用 `category:object_key`。

从项目根目录查询 `economic_demand`，可按 `entity_id`、领域、具体类别、统计期、频率、指标和来源筛选。视图直接读取现有 Parquet。完整字段、回连方式和全量结果见 [经济需求观测表验收](reports/economic_demand.md)，原始统计口径及来源见 [经济数据结构](configs/economic_schema.yaml) 和 [采集报告](reports/economic_collection.md)。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -m scripts.collect_economic query "SELECT domain, frequency, data_kind, count(*) FROM economic_demand GROUP BY ALL ORDER BY ALL"
& $py -X utf8 -B -m scripts.collect_economic audit-demand
~~~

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

中超历史归档读取使用 Rscript。海南统计月报和心动财报的文本提取使用 `pdftotext`。六张原始 DuckDB 视图附带来源和频率，同一来源和频率以对象 ID 和统计期起日为键去重。数据与续采断点保存在本地。

KlearData 历史采集通过显式来源启用。采集器读取现有环境变量 ASKLEAR_API_KEY 或 KLEARDATA_CODEX_MCP_TOKEN。按平台和统计月保留监测销量、销售额与加权均价。DuckDB 的 products_kleardata_metadata 通过 source、frequency、entity_id 和 date 与 products 关联，提供层级、原始标识、版本及采集依据。

~~~powershell
& $py -X utf8 -B -m scripts.collect_economic products --kleardata-plan
& $py -X utf8 -B -m scripts.collect_economic products --source kleardata_jd --source kleardata_tmall --source kleardata_douyin --kleardata-budget 26946
& $py -X utf8 -B -m scripts.collect_economic audit-kleardata
~~~

离线面板复用本地商品月和已结算回执。加 `--kleardata-rebuild-candidates` 可从原文重新计算事件月。定向采购先找已有关联商品，再按历史月检索，按同商品、类目和缺口合批。研究关系保存在 `.state/economic/kleardata_culture_cohorts.parquet`，以 `entity_id` 连接 `products`，用 `observed_months` 选取已观测月份。原文和 BV 号见同目录的 `kleardata_culture_candidates.json`。

初始化命令创建缺少的经济数据目录，可重复运行。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.init_research_data
~~~

## 经济对象发现 Q2.1

`economic_catalog` 统一组织六类具体对象和 由 Leiden 关系图、共同用途和来源分类发现的广义集合。具体对象通过 `source_entity_ids` 回查原始记录，通过 `parent_ids` 查询一个或多个广义集合。研究需求使用 `economic_catalog_demand` 的 `economic_id`。该视图沿用 `economic_demand` 的统计期与原始定位，并按原报地区名称修正旅行社记录的对象回连。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -m processing.economic_catalog --export "EconomicData/outputs/经济对象主表.csv"
& $py -X utf8 -B -m scripts.collect_economic query "SELECT domain, level, count(*) FROM economic_catalog GROUP BY ALL ORDER BY ALL"
& $py -X utf8 -B -m processing.economic_catalog --audit
~~~

正式表保存于 `EconomicData/processed/economic_catalog/economic_catalog.parquet`。方法、字段、评估与典型案例见 [Q2.1 实验报告](reports/economic_catalog.md)，样本见 [监督标注](analysis/economic_catalog_supervision.json)。

## 文化经济关联网络 Q2.2

在文化现象与经济对象目录建好后运行。正式表 `TrendData/processed/culture_economic_links/links.parquet` 每行记录同一现象下的一条有向边。按名称查阅用 `culture_economic_network`，按 ID 分析用 `culture_economic_links`。中文查阅表可筛选「高置信路径」和「需求满足」，核对同源可达来源数。游戏图案取材单列。完整网络供探索，回顾性分析优先筛高置信路径。详见[训练与留出评价](reports/culture_links.md)和[经济实证有效样本审计](reports/culture_links_audit.md)。全期建网结果含事后信息，预测须按截点重建。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -m processing.culture_links --export "TrendData/outputs/文化经济关联网络.csv"
& $py -X utf8 -B -m analysis.culture_links_audit
& $py -X utf8 -B -m scripts.collect_economic query "SELECT origin,destination,dependence,strength FROM culture_economic_network WHERE phenomenon='苏超城市对阵' ORDER BY relation,strength DESC"
~~~

去除语境监督的对照可单独运行 `& $py -X utf8 -B -m processing.culture_links --without-context`，只评价，不写正式表。

## 热梗与潮流自主发现

逐月读取原始稿件和互动，联合学习 N-gram、TF-IDF、Word2Vec、跨作品共用和传播时间。Leiden 归并现象和变体，随机森林在现象级统一判定。提名前的词条提供历史用量，监督工作簿只在候选生成后用于关联学习、分类训练和评价。关联训练按现象家族划分。全期分类用原表和已复核的候选共同训练，工作点使用真实候选的分层随机抽查校准，未见现象另作独立评价。

在项目根目录运行，`$labels` 指向已确认的监督标注工作簿。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$labels = (Get-ChildItem BilibiliData/outputs -Recurse -Filter '热梗与潮流监督标注样本.xlsx' -File | Select-Object -First 1).FullName
& $py -X utf8 -B -m processing.culture_pipeline $labels --preset pilot
& $py -X utf8 -B -m processing.culture_pipeline $labels --preset full --hard-cases 'BilibiliData/outputs/热梗与潮流训练补充.json' --calibration analysis/culture_calibration.json
~~~

命令中的补充文件含前期复核的 97 组候选。程序自动读取 [实际候选标注](analysis/culture_cases.jsonl) 和 [关联样本](analysis/culture_relations.jsonl)。监督样本仅用于学习和评价。

全期预测和 `release_sample.json` 写入 `BilibiliData/.state/culture-run/full`。分类开发评价按现象家族留出，同时排除与开发样本共群、共用别名或代表视频的训练项。每次重训或重新归并后，校准和抽查需要与当次结果对应。

- **研究工作簿** 以 2,660 群为底表，按表达、视频、时间和关联模型归并，并从其他三版的已知入选记录补入 867 个现象。最终 2,999 行，含 2,258 个热梗和 741 个潮流。跨版整理使用了历史抽查，原抽查指标仅适用于各自模型。
- **当前开发结果** 含 1,834 条候选标注、1,342 条关系。[536 群校准](analysis/culture_calibration.json)按各分数段的实际群数加权，分界为 0.65。[冻结抽查](analysis/culture_audit.json)中 `sample` 为全体抽查，`unseen_sample` 为新增群抽查，`mismatches` 为原表错配。3,937 群版全体随机抽查判对 51/60。

在全期预测完成后，用 `--preset full --independent <独立测试文件> --audit analysis/culture_audit.json` 复算冻结评价。加上 `--experiment BilibiliData/outputs/<结果目录>` 可在该目录的 `传播数据` 下复算三张表，并核对两组正例的传播记录。完整表达可以跨视频标题、评论和弹幕核对，同一原正例至多记一次。工作簿中的名称、共同用法和主要表达经评分后整理。三个发布指标达到要求后，改用 `--publish` 计算并更新正式传播库。

[研究工作簿](BilibiliData/outputs/01a2686a-e001-76f1-98f8-ec6fedd48117/热梗与潮流自主发现结果.xlsx)只含一张现象表。配套的本地研究数据在 `BilibiliData/processed/` 下，以现象编号连接 `culture_catalog`、`culture_daily` 和 `culture_occurrences`。本次一次性跨版归并和各年覆盖见[研究报告](reports/culture_discovery_2026-12-12.md)。

## 全期视频清理

在项目根目录依次运行下列命令。第一步清理 2020-01 至 2026-08 的视频文本和重复广告，可加 `--preview YYYY-MM` 验证单月。第二步删除指定分区及历史标签下的视频，并按 BV 同步清理各月的关联数据。 [文本清理规则](configs/video_quality.yaml) · [分区清理范围](processing/video_partition_cleanup.py)

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m processing.video_quality
.\.venv\Scripts\python.exe -X utf8 -B -m processing.video_partition_cleanup
```

视频和关联表沿用原有月分区与字段。恢复记录、广告代表 BV、同源映射及逐月执行汇总保存在 `BilibiliData/processed/video_quality`。[全期验收报告](reports/video_cleanup_2026-12-08.md)

## 本地查询

环境使用 Python 3.11 及以上。首次配置时创建本地虚拟环境，再用 `python -m pip install -r requirements.txt` 安装依赖。在项目根目录查询。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B .\scripts\database.py "SHOW TABLES"
~~~

数据库按月存储 ZSTD 压缩的 Parquet，DuckDB 可查询原始表和已登记的派生表。写入可用 [ParquetStore](scripts/database.py)，从 schema 构造 Polars 批次，读取游标后用 Checkpoint 随批次提交下一游标。运行状态保存在本地 `.state/`。

采集配置见 [configs/config.yaml](configs/config.yaml)。Hugging Face 读取使用本机 `hf auth login` 登录态或 `HF_TOKEN`。B 站登录态使用 `BILIBILI_COOKIE`。来源、续采命令和覆盖见[原始数据冻结报告](reports/raw_freeze_2026-12-06.md)及[补采前报告](reports/collection_2026-12-05.md)。
