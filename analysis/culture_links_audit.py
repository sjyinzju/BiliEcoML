"""Q2.2 retrospective sample audit. Never used by the relation learner."""

from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.collect_economic import EconomicStore
from scripts.database import ROOT


def audit(db, tmp):
    db.execute("SET threads=4")
    db.execute("SET memory_limit='3GB'")
    db.execute(f"SET temp_directory='{Path(tmp).as_posix()}'")
    text = [
        "# Q2.2　经济实证有效样本审计",
        "",
        "按正式表和中文查阅表的三元键回连。两层网络单独统计，需求满足排除游戏取材。路径按有同源支持的终端边计，多条中间路线到达同一终端边时合并。关系按现象和经济对象 ID 去重。",
        "",
    ]

    def table(title, headers, sql):
        rows = db.execute(sql).fetchall()
        print(title, rows[:2], flush=True)
        text.extend(
            [
                "## " + title,
                "",
                "| " + " | ".join(headers.split()) + " |",
                "|" + "---|" * len(headers.split()),
            ]
        )
        for row in rows:
            text.append("| " + " | ".join("—" if x is None else str(x) for x in row) + " |")
        text.append("")

    db.read_csv(str(ROOT / "TrendData/outputs/文化经济关联网络.csv"), sample_size=-1).create_view("readout")
    db.read_parquet(str(ROOT / "BilibiliData/processed/culture_occurrences/*.parquet")).create_view("occ")
    db.execute("""
    CREATE TEMP TABLE edges AS
    SELECT tier, n.phenomenon_id AS c,n.source_id AS s,n.target_id AS t,
           n.phenomenon AS culture,n.destination AS obj,n.origin AS role,n.relation AS k,
           n.domain,n.level,n.entity_type AS layer,n.relationship AS link,
           r."同源可达来源数" AS support,r."示例标题" AS title
    FROM culture_economic_network n JOIN readout r USING(phenomenon_id,source_id,target_id)
    CROSS JOIN (VALUES ('完整'),('高置信')) v(tier)
    WHERE tier='完整' OR r."高置信路径"='是';
    CREATE TEMP TABLE pairs AS SELECT DISTINCT tier,c,substr(t,3) AS id,obj,domain,level,layer
        FROM edges WHERE link='需求满足';
    CREATE TEMP TABLE members AS SELECT economic_id AS id,unnest(parent_ids) AS parent FROM economic_catalog WHERE level='specific';
    CREATE TEMP TABLE related AS SELECT DISTINCT tier,c,id FROM pairs WHERE level='specific'
        UNION SELECT p.tier,p.c,m.id FROM pairs p JOIN members m ON p.id=m.parent;
    CREATE TEMP TABLE calendar AS
        SELECT phenomenon_id AS c,type AS kind,start_date AS onset,peak_date AS peak,end_date AS decline FROM culture_catalog;
    CREATE TEMP TABLE active AS
        SELECT d.phenomenon_id AS c,d.date AS dt FROM culture_daily d
        SEMI JOIN (SELECT DISTINCT phenomenon_id,date FROM occ) o USING(phenomenon_id,date)
        WHERE d.intensity>0;
    CREATE TEMP TABLE y AS
        SELECT DISTINCT economic_id AS id,entity_id,source,scope,frequency AS freq,metric,unit,data_kind AS quality,
            period_start AS t0,period_end AS t1
        FROM economic_catalog_demand WHERE value IS NOT NULL AND economic_id IS NOT NULL;
    CREATE TEMP TABLE direct AS SELECT p.*,cal.* EXCLUDE(c),last_dt FROM pairs p JOIN calendar cal USING(c) LEFT JOIN (SELECT c,max(dt) AS last_dt FROM active GROUP BY c) USING(c)
        WHERE p.level='specific';
    CREATE TEMP TABLE periods AS SELECT d.*,y.* EXCLUDE(id)
        FROM direct d JOIN y USING(id);
    """)
    assert (
        db.execute("select count(*) from edges where tier='完整'").fetchone()[0]
        == db.execute("select count(*) from readout").fetchone()[0]
        == db.execute("select count(*) from culture_economic_links").fetchone()[0]
    )
    table(
        "网络规模",
        "网络 全部现象 需求 关联现象 对象 关系 同名关系 终端路径 最少同源",
        """
    SELECT tier,count(distinct c),count(distinct t) filter(k in (2,3)),
        count(distinct c) filter(link='需求满足'),count(distinct t) filter(link='需求满足'),
        count(distinct (c,t)) filter(link='需求满足'),count(distinct (c,obj)) filter(link='需求满足'),
        count(*) filter(link='需求满足'),min(support) filter(k>=3)
    FROM edges GROUP BY ALL ORDER BY tier""",
    )
    table(
        "按文化类型覆盖",
        "网络 类型 目录现象 接到终点 占比% 直接有观测 峰值所在期有观测",
        """
    WITH covered AS (SELECT DISTINCT tier,c FROM pairs), observed AS
    (SELECT tier,c,bool_or(peak between t0 and t1) AS hit FROM periods GROUP BY ALL)
    SELECT tier,kind,count(*),count(covered.c),round(100*count(covered.c)/count(*),2),count(observed.c),count(*) filter(hit)
    FROM calendar CROSS JOIN (SELECT DISTINCT tier FROM pairs)
    LEFT JOIN covered USING(tier,c) LEFT JOIN observed USING(tier,c) GROUP BY ALL ORDER BY 1,2""",
    )
    table(
        "终点层级与直接观测",
        "网络 领域 层级 关系 对象 有观测关系 有观测对象",
        """
    SELECT tier,domain,layer,count(*),count(distinct id),count(yid),count(distinct yid)
    FROM pairs LEFT JOIN (SELECT DISTINCT id AS yid FROM y) ON id=yid GROUP BY ALL ORDER BY 1,2,3""",
    )
    table(
        "广义集合展开审计",
        "网络 集合 成员 有观测成员 多集合共享成员 与直连对象交集 并集有观测对象",
        """
    WITH expanded AS (SELECT p.tier,m.id,count(distinct p.id) AS n FROM pairs p JOIN members m ON m.parent=p.id GROUP BY ALL)
    SELECT tier,(SELECT count(distinct p.id) FROM pairs p WHERE p.tier=x.tier AND p.level='general'),
    count(*),count(yid),count(*) filter(n>1),count(did),
    (SELECT count(distinct r.id) FROM related r SEMI JOIN y USING(id) WHERE r.tier=x.tier)
    FROM expanded x LEFT JOIN (SELECT DISTINCT id AS yid FROM y) ON id=yid
    LEFT JOIN (SELECT DISTINCT tier AS z,id AS did FROM direct) ON tier=z AND id=did GROUP BY tier ORDER BY 1""",
    )
    text.extend(
        [
            "以下仅计直接对应的具体目录 ID，包括有独立序列的平台类目。广义成员仅用于评估潜在覆盖和排除同现象对照。每个对象、来源、口径、指标、频率和起止日的有效记录只计一次，另列去掉来源和指标的对象统计期数。分组行存在交集。",
            "",
        ]
    )
    db.execute("""CREATE TEMP TABLE aligned AS
        SELECT DISTINCT tier,c,id,t0,t1 FROM (SELECT DISTINCT tier,c,id,t0,t1 FROM periods) p
        SEMI JOIN active a ON a.c=p.c AND a.dt BETWEEN p.t0 AND p.t1""")
    for col, label in [("'合计'", "全部"), ("quality", "观测性质"), ("freq", "统计频率"), ("domain", "领域")]:
        table(
            label + "与时间重叠",
            "网络 分组 关系 对象 指标记录 对象期 起点 峰值 末期 未记录末期 起始至最后传播 传播同日或同期",
            f"""
        SELECT tier,{col},count(distinct (c,id)),count(distinct id),
            count(distinct (id,entity_id,source,scope,freq,metric,unit,quality,t0,t1)),count(distinct (id,t0,t1)),
            count(distinct (c,id)) filter(onset between t0 and t1),
            count(distinct (c,id)) filter(peak between t0 and t1),
            count(distinct (c,id)) filter(decline between t0 and t1),
            count(distinct (c,id)) filter(decline IS NULL),count(distinct(c,id)) filter(onset<=t1 AND last_dt>=t0),
            count(distinct (c,id)) filter(present)
        FROM periods LEFT JOIN (SELECT *,true AS present FROM aligned) USING(tier,c,id,t0,t1)
        GROUP BY ALL ORDER BY 1,2""",
        )
    text.extend(
        [
            "起点、峰值、末期取文化目录的起始日、峰值日和回落结束日。未记录末期保留空值。区间重叠按起始日到最后一个有归属的正强度日审计。事件、未记录末期及两种重叠均按关系计。传播同期同时要求该统计期内至少有一天出现归属记录且日强度为正。年度或长区间覆盖峰值只说明同处一个统计期。",
            "",
        ]
    )
    db.execute("""
    CREATE TEMP TABLE series AS WITH registry AS (
        SELECT id,entity_id,source,scope,freq,quality,metric,unit,t0,t1,
            dense_rank() OVER(ORDER BY id,entity_id,source,scope,freq,quality,metric,unit) AS sid
        FROM y WHERE freq IN ('daily','weekly','monthly','quarterly','yearly')
    ), checks AS (SELECT *,IF(lag(t1) OVER(PARTITION BY sid ORDER BY t0,t1)+1=t0,0,1) AS newrun FROM registry),
    runs AS (SELECT *,sum(newrun) OVER(PARTITION BY sid ORDER BY t0,t1) AS run FROM checks)
    SELECT *,row_number() OVER w - 1 AS prior,count(*) OVER w AS size
    FROM runs WINDOW w AS (PARTITION BY sid,run ORDER BY t0,t1 ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING);
    CREATE TEMP TABLE windows AS
        SELECT d.*,s.* EXCLUDE(id),n,evt FROM direct d JOIN series s USING(id)
        CROSS JOIN (VALUES (1),(2),(4),(7),(14)) levels(n) CROSS JOIN (VALUES ('起始'),('峰值')) stages(evt)
        WHERE (CASE WHEN evt='起始' THEN onset ELSE peak END) BETWEEN t0 AND t1
            AND least(prior,size-1-prior)>=n AND (n<=4 OR freq='daily');
    """)
    table(
        "连续事件窗口",
        "网络 事件 单侧期数 关系 对象 现象 去重对象期",
        """
        WITH spans AS (SELECT DISTINCT tier,evt,n,c,id,sid,run,prior FROM windows)
        SELECT tier,evt,n,count(distinct (c,w.id)),count(distinct w.id),count(distinct c),count(distinct(w.id,y.t0,y.t1))
        FROM spans w JOIN series y USING(sid,run) WHERE abs(w.prior-y.prior)<=n
        GROUP BY ALL ORDER BY 1,2,3""",
    )
    table(
        "按频率的峰值前后可用关系",
        "网络 领域 频率 性质 前后1 前后2 前后4 前后7天 前后14天 前后2对象 前后2现象",
        """
        SELECT tier,domain,freq,quality,count(distinct (c,id)) filter(n=1),count(distinct (c,id)) filter(n=2),
        count(distinct (c,id)) filter(n=4),count(distinct (c,id)) filter(n=7),count(distinct (c,id)) filter(n=14),
        count(distinct id) filter(n=2),count(distinct c) filter(n=2)
        FROM windows WHERE evt='峰值' GROUP BY ALL ORDER BY 1,2,3,4""",
    )
    table(
        "缺期与错位",
        "网络 频率 序列 断开序列 中断次数 观察区间内无峰值期 与起始至最后传播无重叠",
        """
    WITH per AS (SELECT d.tier,s.freq,s.sid,max(run) AS islands FROM series s JOIN
        (SELECT DISTINCT tier,id FROM direct) d USING(id) GROUP BY ALL),
    gaps AS (SELECT tier,freq,count(*) AS n,count(*) filter(islands>1) AS gaps,sum(islands-1) AS breaks FROM per GROUP BY ALL),
    pairs AS (SELECT tier,freq,c,id,bool_or(onset<=t1 AND last_dt>=t0) AS overlaps_life,
        peak BETWEEN min(t0) AND max(t1) AND NOT bool_or(peak BETWEEN t0 AND t1) AS hole
        FROM periods GROUP BY tier,freq,c,id,peak)
    SELECT tier,freq,n,gaps,breaks,count(*) filter(hole),count(*) filter(NOT overlaps_life)
        FROM pairs JOIN gaps USING(tier,freq) GROUP BY ALL ORDER BY 1,2""",
    )
    text.extend(
        [
            "连续窗口要求同一对象、原始 ID、来源、统计范围、频率、指标、单位与观测性质。事件所在期前后须各有相应数量的连续完整记录，前一期末日的下一日必须等于后一期起日。7 和 14 只检查日频。非规则区间只做重叠检查。断开包括漏报、榜单覆盖变化和区间重叠，不填零。",
            "",
        ]
    )
    db.execute("""
    CREATE TEMP TABLE peers AS
    SELECT DISTINCT w.tier,w.domain,w.freq,w.c,w.id,u.id AS peer
    FROM windows w JOIN series u ON w.source=u.source AND w.metric=u.metric AND w.unit=u.unit
        AND w.quality=u.quality AND w.freq=u.freq AND w.t0=u.t0 AND w.t1=u.t1 AND w.id<>u.id
    JOIN economic_catalog l ON l.economic_id=w.id JOIN economic_catalog r ON r.economic_id=u.id
    ANTI JOIN related z ON w.tier=z.tier AND w.c=z.c AND u.id=z.id
    WHERE w.evt='峰值' AND w.n=2 AND least(u.prior,u.size-u.prior-1)>=2 AND l.domain=r.domain
        AND l.name<>r.name AND l.category=r.category AND l.category<>''
        AND (w.domain<>'products' OR split_part(w.entity_id,'-',3)=split_part(u.entity_id,'-',3));
    """)
    table(
        "同类可比对象筛查",
        "网络 领域 频率 至少1个对照的关系 至少3个 对象 候选对照",
        """
    WITH sets AS (SELECT tier,domain,freq,c,id,count(distinct peer) AS n FROM peers GROUP BY ALL),
    n AS (SELECT tier,domain,freq,count(distinct peer) AS available FROM peers GROUP BY ALL)
    SELECT tier,domain,freq,count(*),count(*) filter(n>=3),count(distinct id),available FROM sets JOIN n USING(tier,domain,freq)
    GROUP BY ALL ORDER BY 1,2,3""",
    )
    text.extend(
        [
            "可比样本要求峰值所在期前后各两期连续，同来源、同领域、目录细类、指标、单位、性质、频率、统计期和商品统计层级。剔除同名对象及该现象的所有直连和集合展开成员。仅表示有对照候选，正式识别还需核实地区可比性、同期冲击、干扰和事件前趋势。",
            "",
        ]
    )
    table(
        "平台和层级交叉",
        "网络 同名多ID 同名多来源 直连父子交叉 SKU关系 SKU观测对象 SKU峰值期关系 SKU前后各两期",
        """
    WITH repeated AS (SELECT tier,c,obj,count(distinct id) AS ids,count(distinct source) AS sources
        FROM periods WHERE domain='products' GROUP BY ALL),
    overlap AS (SELECT DISTINCT p.tier,p.id,p.c FROM pairs p JOIN members m USING(id)
        JOIN pairs q ON p.c=q.c AND p.tier=q.tier AND q.id=m.parent WHERE p.domain='products'),
    sku AS (SELECT tier,count(distinct (c,id)) AS k,count(distinct id) AS items,
            count(distinct (c,id)) filter(peak BETWEEN t0 AND t1) AS pk FROM periods WHERE layer='平台单品' GROUP BY ALL)
    SELECT tier,count(*) filter(ids>1),count(*) filter(sources>1),(SELECT count(*) FROM overlap x WHERE x.tier=r.tier),
      coalesce(k,0),coalesce(items,0),coalesce(pk,0),(SELECT count(distinct(w.c,w.id)) FROM windows w WHERE w.tier=r.tier
      AND w.layer='平台单品' AND w.evt='峰值' AND n=2) FROM repeated r LEFT JOIN sku USING(tier) GROUP BY ALL ORDER BY 1""",
    )
    table(
        "地域核对与集中度",
        "网络 旅游服务终点边 示例未含地名 多地名风险 乐器关系 关联最多现象 最大现象关系数 最大终点 最大终点关系数",
        """
    WITH geos AS (SELECT DISTINCT name FROM economic_catalog WHERE domain='tourism' AND level='specific' AND length(name)>=2),
    loc AS (SELECT tier,c,t,s,max(contains(coalesce(title,''),g.name)::INT) AS present,
        count(distinct g.name) filter(contains(coalesce(title,''),g.name)) AS geo
        FROM edges CROSS JOIN geos g WHERE link='需求满足' AND domain IN ('tourism','services') GROUP BY ALL),
    topc AS (SELECT tier,culture,count(distinct t) AS num FROM edges WHERE link='需求满足' GROUP BY ALL),
    topo AS (SELECT tier,obj,count(distinct c) AS num FROM edges WHERE link='需求满足' GROUP BY ALL)
    SELECT tier,count(*),count(*) filter(present=0),count(*) filter(geo>1),
       (SELECT count(distinct(c,obj)) FROM edges WHERE link='需求满足' AND role='乐器演奏' AND edges.tier=l.tier),
       (SELECT culture FROM topc WHERE tier=l.tier ORDER BY num DESC,culture LIMIT 1),
       (SELECT max(num) FROM topc WHERE tier=l.tier),
       (SELECT obj FROM topo WHERE tier=l.tier ORDER BY num DESC,obj LIMIT 1),
       (SELECT max(num) FROM topo WHERE tier=l.tier)
    FROM loc l GROUP BY tier ORDER BY tier""",
    )
    table(
        "定向商品采集",
        "来源 样本来源 单品 观测月记录 其中完整网直连单品",
        """
    SELECT source,sample_role,count(distinct entity_id),count(*),count(distinct entity_id) filter(d.id IS NOT NULL)
    FROM products_kleardata_metadata m LEFT JOIN
     (SELECT DISTINCT id,entity_id FROM periods WHERE tier='完整' AND layer='平台单品') d USING(entity_id)
    WHERE m.layer='product' GROUP BY ALL ORDER BY 1,2""",
    )
    table(
        "示例稿件与峰值先后",
        "网络 终端边 示例可回查 示例首次归属晚于峰值 其中高置信",
        """
        WITH seen AS (
         SELECT phenomenon_id,bvid,min(date) AS first_date FROM occ
         SEMI JOIN readout r ON r.phenomenon_id=occ.phenomenon_id AND r."示例稿件"=occ.bvid
         GROUP BY ALL)
        SELECT tier,count(*),count(first_date),count(*) filter(first_date>peak),
            count(*) filter(first_date>peak AND "高置信路径"='是')
        FROM edges JOIN calendar USING(c)
        JOIN readout r ON c=r.phenomenon_id AND s=r.source_id AND t=r.target_id
        LEFT JOIN seen o ON o.phenomenon_id=c AND r."示例稿件"=o.bvid
        WHERE link='需求满足' GROUP BY ALL ORDER BY 1""",
    )
    table(
        "峰值前后各两期的可比性",
        "网络 对照关系 涉及现象 涉及对象 至少3对照对象",
        """
        WITH counts AS (SELECT tier,c,id,freq,count(distinct peer) AS k FROM peers GROUP BY ALL)
        SELECT tier,count(distinct (c,id)),count(distinct c),count(distinct id),count(distinct id) filter(k>=3)
        FROM counts GROUP BY ALL ORDER BY 1""",
    )
    table(
        "日频及单品观测来源",
        "网络 领域 记录 来源 指标 关系 对象 对象期",
        """
        SELECT tier,domain,layer,source,metric,count(distinct (c,id)),count(distinct id),count(distinct (id,t0,t1))
        FROM periods WHERE freq='daily' OR layer='平台单品'
        GROUP BY ALL ORDER BY 1,2,3,4,5""",
    )
    table(
        "峰值日连续前后两周的来源",
        "网络 领域 来源 关系 对象 现象",
        """
        SELECT tier,domain,source,count(distinct(c,id)),count(distinct id),count(distinct c)
        FROM windows WHERE evt='峰值' AND n=14
        GROUP BY ALL ORDER BY 1,2,3""",
    )
    table(
        "跨领域与集中度",
        "网络 现象涉及领域数 现象数 关系数 其中可直接接表",
        """
        WITH breadth AS (SELECT tier,c,count(distinct domain) AS n FROM pairs GROUP BY ALL)
        SELECT tier,n,count(distinct c),count(*),count(yid)
        FROM pairs JOIN breadth USING(tier,c) LEFT JOIN (SELECT DISTINCT id AS yid FROM y) ON id=yid
        GROUP BY ALL ORDER BY 1,2""",
    )
    table(
        "峰值前后两周的独立性",
        "网络 现象 关系 对象 具备同频对照的关系",
        """
        WITH counts AS (SELECT DISTINCT tier,c,id FROM windows WHERE n=14 AND evt='峰值'),
        supported AS (SELECT DISTINCT tier,c,id,true AS ok FROM peers WHERE freq='daily')
        SELECT tier,culture,count(*),count(distinct id),count(*) filter(ok)
        FROM counts JOIN (SELECT DISTINCT c,culture FROM edges) USING(c) LEFT JOIN supported USING(tier,c,id)
        WHERE tier='高置信' GROUP BY ALL ORDER BY 3 DESC,2""",
    )
    text.extend(
        [
            "连续两周表的对照列沿用前后各两期筛查。传播同期覆盖所有正强度日，个别零星传播早于目录起始日。日频旅游代理可能在多个数据源重复，七日平滑序列不宜识别单日冲击。",
            "",
            "示例晚于峰值只能定位信息穿越风险，其他来源可能更早可见。研究期全量标题、现象目录、需求词、关系及强度都使用了事后信息。预测时必须按截点重做发现、训练和建网，按经济数据实际可获得日期滞后接入。",
            "",
            "地名检查只看示例，不含地名或出现多个地点时需核实目的地与统计地域。平台多来源按同现象同名商品计，父子交叉按直连子对象计。不同商品来源和采集角色可能重复。定向补采倾向知名 IP 和热卖期，适用于描述样本内联系。不能把未采到的月份当成零销量。",
            "",
            "后续样本取舍、评价和冻结范围见[关联网络报告](culture_links.md)。",
        ]
    )
    return "\n".join(text)


if __name__ == "__main__":
    with (
        TemporaryDirectory(dir=ROOT / "BilibiliData/.state") as tmp,
        EconomicStore().connect(include_auxiliary=True) as db,
    ):
        result = audit(db, tmp)
    (ROOT / "reports/culture_links_audit.md").write_text(result + "\n", encoding="utf8")
