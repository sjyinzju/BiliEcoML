# BiliEcoML 经济需求数据采集

统计日期为 2026-12-06，研究期为 2020-01-01 至 2026-08-31。数据保存在项目根目录的 `EconomicData/`，按类别、来源、实际统计频率和统计期起始年月存为 ZSTD 压缩的 Parquet。配置沿用[经济需求数据 schema](../configs/economic_schema.yaml)。

本轮入库 **1,012,478 条记录**，覆盖 **113,875 个对象**。其中 909,907 条有需求指标或需求代理，涉及 12,821 个对象。2,150 个 Parquet 文件合计 **23,267,861 B（22.19 MiB）**。

## 类别统计

| 类别 | 记录 | 对象 | 有需求指标或代理的记录 | 有需求指标或代理的对象 | 全部记录起止 | 需求记录起止 | 分区文件 | 文件大小 |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 游戏 | 404,849 | 99,412 | 306,489 | 2,567 | 2020-01-01 至 2026-08-31 | 2020-01-01 至 2026-08-31 | 561 | 9,656,803 B |
| 旅游 | 572,514 | 993 | 572,514 | 993 | 2020-01-01 至 2026-08-31 | 2020-01-01 至 2026-08-31 | 580 | 8,535,425 B |
| 活动 | 12,960 | 12,958 | 8,749 | 8,749 | 2020-02-08 至 2026-08-30 | 2020-02-08 至 2026-08-30 | 177 | 1,018,460 B |
| 服务 | 22,155 | 512 | 22,155 | 512 | 2020-01-01 至 2026-08-31 | 2020-01-01 至 2026-08-31 | 832 | 4,057,173 B |
| 商品 | 0 | 0 | 0 | 0 | — | — | 0 | 0 B |
| 电影 | 0 | 0 | 0 | 0 | — | — | 0 | 0 B |

记录按存储的来源与频率计数。对象按各类别的统一 `entity_id` 去重。起止对应最早及最晚的统计期起始日。发行目录、赛程和仅有挂牌票价的活动资料计入总记录，需求记录按需求字段有值统计。商品和电影的配置来源为本轮停用的 CnOpenData。

## 字段完整率

完整率分母为该类别全部记录，分子为相应字段的非空记录。括号中给出非空条数。

| 类别 | 字段完整率 |
| --- | --- |
| 游戏 | `entity_id` 100.000%（404,849）、`name` 99.806%（404,064）、`category` 57.724%（233,694）、`release_date` 97.370%（394,202）、`date` 100.000%（404,849）、`sales_volume` 0.000%（0）、`revenue` 0.000%（0）、`active_players` 62.908%（254,684）、`new_reviews` 9.755%（39,492）、`downloads` 0.000%（0）、`price` 3.041%（12,313） |
| 旅游 | `entity_id` 100.000%（572,514）、`name` 100.000%（572,514）、`category` 100.000%（572,514）、`city` 93.477%（535,167）、`date` 100.000%（572,514）、`visitor_count` 4.371%（25,026）、`migration_in` 87.844%（502,921）、`travel_activity` 7.777%（44,526）、`revenue` 0.020%（113） |
| 活动 | `entity_id` 100.000%（12,960）、`name` 100.000%（12,960）、`category` 99.398%（12,882）、`city` 1.883%（244）、`date` 100.000%（12,960）、`start_date` 100.000%（12,960）、`end_date` 100.000%（12,960）、`tickets_sold` 0.008%（1）、`attendance` 67.500%（8,748）、`revenue` 0.015%（2）、`price` 1.744%（226） |
| 服务 | `entity_id` 100.000%（22,155）、`name` 100.000%（22,155）、`category` 100.000%（22,155）、`city` 84.279%（18,672）、`date` 100.000%（22,155）、`order_count` 0.000%（0）、`revenue` 73.017%（16,177）、`visitor_count` 85.687%（18,984）、`price` 71.659%（15,876）、`occupancy_rate` 72.656%（16,097）、`review_count` 0.000%（0） |
| 商品 | — |
| 电影 | — |

## 游戏来源

| 来源 | 原统计频率 | 记录 | 对象 | 统计期起止 | 统计期数 | 非空需求记录 | 字节 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `gamalytic_catalog` | irregular | 98,360 | 98,360 | 2020-01-01 至 2026-08-31 | 2,435 | 0 | 2,288,094 |
| `game_census_peak` | daily | 46,325 | 1,854 | 2026-08-06 至 2026-08-31 | 26 | 46,325 | 399,078 |
| `open_steamdb_itad_cn_cny` | irregular | 6,169 | 126 | 2020-01-03 至 2026-08-31 | 1,208 | 6,169 | 428,176 |
| `open_steamdb_itad_us_usd` | irregular | 6,144 | 124 | 2020-01-03 至 2026-08-31 | 1,192 | 6,144 | 425,916 |
| `ragequit_valve_peak` | monthly | 11,041 | 897 | 2020-01-01 至 2026-08-01 | 80 | 11,041 | 589,602 |
| `steam_schinese_buyers` | daily | 39,492 | 175 | 2020-01-01 至 2026-08-31 | 2,435 | 39,492 | 578,793 |
| `steamcharts_avg` | monthly | 98,659 | 1,507 | 2020-01-01 至 2026-08-01 | 80 | 98,659 | 2,542,658 |
| `steamcharts_peak` | monthly | 98,659 | 1,507 | 2020-01-01 至 2026-08-01 | 80 | 98,659 | 2,404,486 |

- `gamalytic_catalog` 记录免费目录中的游戏名称、类别和发行日。目录时间取游戏真实发行日。Gamalytic 匿名历史详情返回 HTTP 403，销量和收入估计及该来源的历史价格仍为空。 [Gamalytic 免费接口](https://api.gamalytic.com/reference/)
- `steam_schinese_buyers` 按上海时间的发表日统计 Steam 内购买标识对应的简体中文评价，翻页去重后保存计数。评价语种只用于划分评价口径。 `steamcharts_avg` 与 `steamcharts_peak` 分别给出 Steam 全球同时在线的自然月均值与峰值。 [Steam 评价接口](https://partner.steamgames.com/doc/store/getreviews) · [SteamCharts](https://steamcharts.com/)
- `game_census_peak` 保留 The Game Census 提供的 UTC 日度同时在线峰值，采用 CC BY 4.0 数据并署名 The Game Census。 `ragequit_valve_peak` 汇总 RageQuit.gg 保存的 Valve 可见日榜 Top 100，在各月取已有日榜观测的最高值。各月覆盖由档案留存日期决定。 [The Game Census](https://thegamecensus.com/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [RageQuit.gg](https://ragequit.gg/steam-charts/)
- Open-SteamDB 源按档案中的 Steam 商店价变动时间取上海日期，当日多个变价保留末次值。人民币、美元标价分源保存，频率为不规则。在线量、评价量和历史标价可单独查询。实际销量、销售收入、下载量和全目录长周期的逐游戏在线与评价仍有缺口。 [Open-SteamDB 固定档案版本](https://github.com/LOVAHE/Open-SteamDB/tree/1ee14621abc0b9f54ada6db952fc98f1567a98c7)
- SteamCharts 完成三批 2,100 次请求，1,585 个 App 完成检查。前两批优先补查公开榜单和目录发现的 App，通用目录批次与 Steam 评价采用发行年份轮转和组内 AppID 顺序。部分 SteamCharts 页返回 HTTP 500。Steam 评价的 39,492 条日度记录合计 174,267 条评价，175 款中有 7 款采用已完成的部分窗口。Open-SteamDB 固定版本的 21,180 个人民币与美元价格文件已读完。含指标的 App 中，共核对 2,589 个 AppID 的 Steam 类型，清除 22 个确认的非游戏应用。

## 旅游来源

| 来源 | 原统计频率 | 记录 | 对象 | 统计期起止 | 统计期数 | 非空需求记录 | 字节 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `baiduqianxi` | daily | 454,685 | 394 | 2020-09-22 至 2026-08-31 | 1,168 | 454,685 | 5,367,832 |
| `baiduqianxi_harvard` | daily | 48,236 | 389 | 2020-01-01 至 2020-05-03 | 124 | 48,236 | 474,763 |
| `baiduqianxi_harvard_intra` | daily | 44,526 | 362 | 2020-01-01 至 2020-05-02 | 123 | 44,526 | 298,835 |
| `hk_censtatd` | monthly | 80 | 1 | 2020-01-01 至 2026-08-01 | 80 | 80 | 269,520 |
| `hk_censtatd` | yearly | 6 | 1 | 2020-01-01 至 2025-01-01 | 6 | 6 | 20,475 |
| `hk_immd` | daily | 2,069 | 1 | 2021-01-01 至 2026-08-31 | 2,069 | 2,069 | 244,511 |
| `hunan_city_domestic` | yearly | 22 | 8 | 2020-01-01 至 2024-01-01 | 5 | 22 | 17,307 |
| `hunan_city_total` | yearly | 33 | 12 | 2020-01-01 至 2024-01-01 | 5 | 33 | 17,104 |
| `local_tourism_official` | yearly | 10 | 2 | 2020-01-01 至 2025-01-01 | 6 | 10 | 19,877 |
| `macao_tourism` | monthly | 80 | 1 | 2020-01-01 至 2026-08-01 | 80 | 80 | 269,520 |
| `macao_tourism` | quarterly | 26 | 1 | 2020-01-01 至 2026-04-01 | 26 | 26 | 87,594 |
| `macao_tourism` | yearly | 6 | 1 | 2020-01-01 至 2025-01-01 | 6 | 6 | 20,214 |
| `mct_a_scenic` | yearly | 1 | 1 | 2024-01-01 | 1 | 1 | 3,372 |
| `mct_agency_organized` | quarterly | 498 | 33 | 2020-01-01 至 2024-07-01 | 17 | 498 | 63,133 |
| `mct_agency_organized` | yearly | 122 | 33 | 2020-01-01 至 2023-01-01 | 4 | 122 | 15,068 |
| `mct_agency_received` | quarterly | 498 | 33 | 2020-01-01 至 2024-07-01 | 17 | 498 | 63,070 |
| `mct_agency_received` | yearly | 122 | 33 | 2020-01-01 至 2023-01-01 | 4 | 122 | 15,041 |
| `mct_domestic_h1` | irregular | 6 | 1 | 2021-01-01 至 2026-01-01 | 6 | 6 | 18,330 |
| `mct_domestic_q1_q3` | irregular | 5 | 1 | 2021-01-01 至 2025-01-01 | 5 | 5 | 15,275 |
| `mct_domestic_survey` | quarterly | 22 | 1 | 2020-01-01 至 2026-04-01 | 22 | 22 | 65,731 |
| `mct_domestic_survey` | yearly | 6 | 1 | 2020-01-01 至 2025-01-01 | 6 | 6 | 18,330 |
| `mct_holidays` | irregular | 26 | 1 | 2020-04-04 至 2026-06-19 | 26 | 26 | 73,364 |
| `taiwan_east_coast` | monthly | 1,040 | 14 | 2020-01-01 至 2026-08-01 | 80 | 1,040 | 323,155 |
| `taiwan_tourism_scenic` | monthly | 20,389 | 575 | 2020-01-01 至 2024-12-01 | 60 | 20,389 | 754,004 |

- 百度线上的日迁入规模指数覆盖 2020-09-22 至 2021-01-18、2023-01-04 至 02-18、2023-03-17 至 05-06、2024-01-23 至 2026-08-31。Harvard Dataverse 的 CC0 档案补 2020 年初的迁入规模指数及独立城内出行强度，分别到 05-03 和 05-02。数值按来源指数保存。 [百度迁徙](https://qianxi.baidu.com/) · [Harvard Dataverse](https://doi.org/10.7910/DVN/FAEZIO)
- 香港入境处统计各口岸访客抵港过关人次。香港政府统计处另发布月度、年度访客人次和年度在港消费，消费以港元记录。澳门旅游局发布统计暨普查局的月、季、年度入境访客人次。 [香港入境处](https://data.gov.hk/en-data/dataset/hk-immd-set5-statistics-daily-passenger-traffic) · [香港访客人数](https://www.censtatd.gov.hk/en/web_table.html?id=650-80001) · [香港消费金额](https://www.censtatd.gov.hk/en/web_table.html?id=650-80003) · [澳门旅游局](https://dataplus.macaotourism.gov.mo/Indicator/VisitorsSummary/SummaryBar?periodtype=M&lang=T)
- 文旅部国内居民出游是抽样估计，逐季、逐年和累计上半年、前三季度均沿用各自统计期。假期出游保留完整假期。旅行社统计按组织、接待分别保存，基于受调查旅行社。全国 A 级景区发布数据按年度保存。相关花费和收入均为人民币元。 [文旅部统计信息](https://zwgk.mct.gov.cn/zfxxgkml/447/465/index_3081.html) · [旅行社调查口径](https://zwgk.mct.gov.cn/zfxxgkml/tjxx/202412/t20241224_957299.html)
- 龙岩和湖南年报保留原发布口径，湖南国内和国内外游客分别保存，旅游收入以人民币元记录。龙岩 2021 年起采用新统计口径。 [龙岩年鉴](https://lytjj.longyan.gov.cn/tjnj/2025/cn/html/1203.htm?type=html) · [湖南省统计公报](https://tjj.hunan.gov.cn/hntj/tpxw/202603/t20260325_33940711.html) · [湖南市州公报](https://tjj.hunan.gov.cn/tjfx/tjgb/szgb/index_4.html)
- 台湾主要游憩据点月表覆盖 2020–2024 年。东部海岸管理处月表分点与地区合计延续至 2026-08，已确认的同景点复用 ID。台湾全景点 2025–2026 月表接口拒绝请求，内地单景区连续客流和旅游支出仍有缺口。 [主要游憩据点数据](https://data.gov.tw/dataset/8116) · [政府资料开放授权](https://data.gov.tw/license) · [东部海岸管理处月表](https://admin.taiwan.net.tw/fapi/AttFile?type=AttFile&id=37569)

## 活动来源

| 来源 | 原统计频率 | 记录 | 对象 | 统计期起止 | 统计期数 | 非空需求记录 | 字节 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `bilibili_show` | irregular | 226 | 226 | 2020-02-15 至 2026-08-29 | 139 | 0 | 160,494 |
| `cfl_schedule` | irregular | 3,981 | 3,981 | 2020-07-25 至 2026-08-30 | 725 | 0 | 347,952 |
| `damai` | irregular | 4 | 4 | 2025-03-29 至 2026-04-18 | 4 | 0 | 16,630 |
| `jleague_official` | irregular | 8,733 | 8,733 | 2020-02-08 至 2026-08-30 | 899 | 8,733 | 441,128 |
| `organizer_official` | daily | 1 | 1 | 2023-10-01 | 1 | 1 | 4,193 |
| `organizer_official` | irregular | 14 | 14 | 2023-07-21 至 2026-07-31 | 14 | 14 | 43,846 |
| `organizer_official` | yearly | 1 | 1 | 2025-01-01 | 1 | 1 | 4,217 |

- `jleague_official` 是日本 J.League 官方赛果库披露的逐场实际入场人次。中国足球职业联赛 `cfl_schedule` 包含中超、中甲、中乙和 U21 的完赛对象资料。[J.League 官方赛果](https://data.j-league.or.jp/SFMS01/search) · [中足联官方赛程](https://www.cfl-china.cn/zh/fixtures/list.html?competition_code=CSL)
- 国内 `organizer_official` 保留公告原统计期。成都国际乒联混合团体世界杯有实际售票和门票收入，中国网球公开赛有入园和票房。杭州亚运采用公告中的单日入场量，中国田协 A/B 类认证路跑采用年度实际完赛人次。展会和音乐节的客流按各公告人次或观众口径保存。[活动来源和提取规则](../configs/economic_events.yaml)
- 会员购和大麦提供历史活动资料。会员购主要从冻结的 B 站视频介绍中的公开项目链接发现，`price` 是人民币最低挂牌票价。对已确认属于同一届的 BilibiliWorld 2026 和 2025 东莞草莓音乐节复用对象 ID。中国大陆活动逐场观众、实际售票和票房普遍缺少连续公开历史。[会员购](https://show.bilibili.com/) · [大麦](https://www.damai.cn/)

## 服务来源

| 来源 | 原统计频率 | 记录 | 对象 | 统计期起止 | 统计期数 | 非空需求记录 | 字节 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `city_statistics` | irregular | 10 | 2 | 2022-01-01 至 2026-01-01 | 5 | 10 | 19,750 |
| `city_statistics` | monthly | 104 | 2 | 2020-03-01 至 2026-08-01 | 52 | 104 | 205,408 |
| `city_statistics` | yearly | 12 | 2 | 2020-01-01 至 2025-01-01 | 6 | 12 | 23,704 |
| `city_statistics_hk` | quarterly | 156 | 6 | 2020-01-01 至 2026-04-01 | 26 | 156 | 103,357 |
| `hotels_macao_dsec` | monthly | 560 | 7 | 2020-01-01 至 2026-08-01 | 80 | 560 | 320,393 |
| `hotels_macao_dsec` | quarterly | 182 | 7 | 2020-01-01 至 2026-04-01 | 26 | 182 | 104,091 |
| `hotels_macao_dsec` | yearly | 42 | 7 | 2020-01-01 至 2025-01-01 | 6 | 42 | 24,012 |
| `hotels_macao_mha` | monthly | 304 | 4 | 2020-01-01 至 2026-08-01 | 76 | 304 | 324,677 |
| `hotels_taiwan_mota` | monthly | 13,064 | 347 | 2020-01-01 至 2026-08-01 | 80 | 13,064 | 878,360 |
| `hotels_taiwan_mota` | yearly | 998 | 217 | 2020-01-01 至 2025-01-01 | 6 | 998 | 67,142 |
| `mct_hotel_bulletin` | yearly | 2 | 1 | 2024-01-01 至 2025-01-01 | 2 | 2 | 8,092 |
| `mct_hotels` | quarterly | 1,421 | 80 | 2020-01-01 至 2024-07-01 | 18 | 1,421 | 121,550 |
| `mct_hotels` | yearly | 287 | 79 | 2020-01-01 至 2023-01-01 | 4 | 287 | 26,409 |
| `metro_hk_td` | monthly | 240 | 3 | 2020-01-01 至 2026-08-01 | 80 | 240 | 317,648 |
| `metro_macao_lrt_avg` | monthly | 74 | 1 | 2020-01-01 至 2026-08-01 | 74 | 74 | 281,496 |
| `metro_mot` | monthly | 18 | 1 | 2023-01-01 至 2026-08-01 | 18 | 18 | 68,904 |
| `metro_official` | monthly | 1,724 | 55 | 2021-01-01 至 2023-12-01 | 35 | 1,724 | 180,591 |
| `metro_shenzhen_operator` | monthly | 72 | 1 | 2020-01-01 至 2026-08-01 | 72 | 72 | 288,936 |
| `metro_taipei_daily` | daily | 2,435 | 1 | 2020-01-01 至 2026-08-31 | 2,435 | 2,435 | 331,449 |
| `metro_taipei_monthly` | monthly | 240 | 3 | 2020-01-01 至 2026-08-01 | 80 | 240 | 331,464 |
| `metrodb` | yearly | 210 | 36 | 2020-01-01 至 2025-01-01 | 6 | 210 | 29,740 |

- `metro_official` 来自交通运输部逐城月报的公开整理。单位为乘次，排除整理方从累计量反推的 2022 年 12 月。 `metro_mot` 为交通运输部可读月报中的全国月客运量。 `metrodb` 是完整年度的日均乘次，研究期纳入 2020–2025 年。MetroWatch 公开图表的日期在研究期以后。 [逐城月报整理](https://github.com/Caoxq21/Rail_Traffic_database) · [交通运输部运力分析](https://www.mot.gov.cn/shuju/fenxigongbao/yunlifenxi/) · [MetroDB](https://metrodb.org/) · [MetroWatch](https://metrowatch.net/about)
- 深圳地铁集团数据覆盖其运营线路，香港运输署月报分列港铁线路、机场快线和轻铁。各运营范围使用对应对象 ID。 [深圳地铁月客流](https://www.szmc.net/shentieyunying/yunyingfuwu/meiyuekeliu/index.html) · [香港运输署](https://data.gov.hk/en-data/dataset/hk-td-tis_17-monthly-traffic-and-transport-digest-csv)
- 国家统计局餐饮收入采用人民币元，按全口径、限额以上单位和原统计期查询。1–2 月合计使用 `irregular`。香港餐饮收入按餐馆类型保存季度金额，使用港元。 [国家统计局新闻发布](https://www.stats.gov.cn/sj/zxfb/) · [香港政府统计处餐饮收入](https://data.gov.hk/en-data/dataset/hk-censtatd-tablechart-625-68003)
- 文旅部星级饭店收入按人民币元，平均房价按人民币元每间夜，平均出租率用 0–1 比例。季度和年度沿用调查通过审核的星级饭店范围。2024 和 2025 年度统计公报提供全国值。2023 年第三季度分地区附件以图片发布。 [文旅部统计信息](https://zwgk.mct.gov.cn/zfxxgkml/447/465/index_3081.html)
- 大众点评和携程的完整历史评价量仍有缺口。已查阅的公开样本只覆盖 4 家酒店各 200 条近期评价。 [评价样本方法](https://huggingface.co/datasets/fact-den/trip-com-and-ctrip-hotel-reviews-sample-2026)
- 台北捷运日资料保存公司逐日客运人次。月资料分别保留全系统、中运量和高运量的实载人次、票务收入，金额为新台币元。澳门轻轨的月值为官方约计日均人次，停运期间缺报。 [台北捷运日资料](https://data.gov.tw/dataset/128641) · [台北捷运月资料](https://data.taipei/dataset/detail?id=a0183350-7951-4f4b-993d-0e8ebae04b4c) · [澳门轻轨](https://www.mlm.com.mo/en/statistics.html)
- 澳门统计暨普查局住宿调查保存各类住宿设施的月、季、年入住率。澳门酒店业协会会员样本单独保存月均房价与入住率，房价为澳门元，2022 年 9–12 月原表以影像发布。台湾观光署旅馆月表和年表保留旅馆及地区汇总的总住客人次、营业收入、平均房价和入住率，金额为新台币元，比例为 0–1。旅馆名称发生变化的时期仍需核对主体对应关系。 [澳门住宿入住率](https://dataplus.macaotourism.gov.mo/Indicator/HotelOccupancyRate/HotelOccupancyBar?lang=E) · [澳门旅业统计表](https://dataplus.macaotourism.gov.mo/Publication/StatisticalTables?lang=E) · [台湾观光署旅馆统计](https://admin.taiwan.net.tw/businessinfo/FilePage?a=10425)
- 中国大陆连续的城市日客运、餐饮和住宿消费金额仍有缺口。上海全市轨交进出客流在城市开放平台需要授权。MetroDB 数据的商业历史镜像公开显示 20 行样本，完整文件需授权。

## 写入与校验

采集代码对公开来源按文件、页或对象批次读取，只保存 schema 所列字段。每月分区写入完成后原子替换，来源与频率内按 `entity_id` 和 `date` 合并，完成的批次记录在本地 `.state/economic/checkpoints.sqlite`。经核实的独立来源在 DuckDB 视图中携带 `source` 和 `frequency`，便于沿用原统计口径查询。

DuckDB 汇总核对分区内重复记录为 0，研究期内记录覆盖见上表。代表性 Parquet 分区的字段类型和 ZSTD 压缩经核验。配置、代码和本报告由 Git 管理，数据和断点位于本地。

采集和复查可在项目根目录运行，按需选填 `--source`。 [仓库说明](../README.md)

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic audit
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.collect_economic query "SELECT source, frequency, count(*) FROM games GROUP BY ALL"
~~~
