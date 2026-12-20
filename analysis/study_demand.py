"""Cross-market changes with dated text, commercial topics and destination links."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from analysis.study import BLUE, RED, ROOT, SEED, path, save


# Keep the product linkage distinct from supervised graph edges.
def topics(db):
    folder = ROOT / ".state/economic"
    db.read_parquet(str(folder / "kleardata_culture_cohorts.parquet")).create_view("cohort")
    src = json.loads((folder / "kleardata_culture_candidates.json").read_text(encoding="utf-8"))
    hits = pd.DataFrame(
        [
            (e["name"], pd.Timestamp(m + "-01"), n, e["monthly_title_counts"].get(m, 0))
            for e in src["events"]
            for m, n in sorted(src["observed_titles"].items())
        ],
        columns=["event", "dt", "titles", "hits"],
    )
    assert not hits.duplicated(["event", "dt"]).any()
    db.register("titles_by_topic", hits)
    db.execute("""create temp table topic_x as
       select event,dt::date dt,ln(1+1e6*hits/titles) x from titles_by_topic;
       create temp table selected as select entity_id,event,role,
       try_cast(title_month||'-01' as date) seen, count(distinct event) over(partition by entity_id) choices
       from cohort qualify row_number()over(partition by entity_id order by
       role='control',role='brand_spillover', length(expression) desc,event,role,title_month)=1""")

    # Check cross-period membership from observed titles only, without derived IP tags.
    from analysis.economic_culture import title_matches

    versions = db.sql("""select p.entity_id, p.date, p.name, m.category_l1,m.category_l2,m.category_l3
        from products p join products_kleardata_metadata m using(entity_id,date,source)
        where m.layer='product' and entity_id in (select entity_id from selected)
        order by p.entity_id,p.date""").fetchall()
    catalogue = {
        (item, pd.Timestamp(dt)): [{"title": title, "path": [v or "" for v in cats]}]
        for item, dt, title, *cats in versions
    }
    matches = title_matches(src["events"], catalogue)
    return {(event, *key) for event, items in matches.items() for key in items}


def observations(db):
    db.execute("""
    create temp table market as
    with base as (select y.*,
       case when y.source like 'kleardata%' then '商品'
            when y.source='qimai_cn_iphone' then '游戏'
            when y.source in ('film_fund_weekly','endata_cn_monthly','film_fund_daily_archive') then '电影'
            when y.source='mct_hotels' then '住宿'
            when y.source like 'mct_agency%' or y.source in ('hainan_tourism_city_monthly','beijing_tourism_districts') then '旅游'
            when y.source='nbs_provincial_services' then '年度服务'
            when y.source='nbs_goods_retail' then '零售'
            else '交通' end field,
       case when y.source like 'mct_agency%' then obj else raw_id end item,
       case when y.source like 'kleardata%' then if(m.layer='product','单品','类目')
            when y.source='mct_hotels' then if(ends_with(raw_id,'0000'),'省级','市级')
            when y.source in ('mot_province_urban','nbs_provincial_services') then replace(category,'省级','')
            else '' end segment,
       if(m.layer='product',coalesce(m.category_l1,'未知'),coalesce(m.layer,'')) sub,
       case when y.source='mct_hotels' then replace(obj,'星级旅游饭店','') when y.source in ('metrowatch','metrodb','metro_official','metro_mot_city_monthly')
               then split_part(scope,'｜',2)
            when y.source in ('mot_province_urban','nbs_provincial_services') then replace(obj,segment,'')
            when y.source like 'mct_agency%' or y.source in ('hainan_tourism_city_monthly','beijing_tourism_districts')
               then regexp_replace(obj,'市$','') end place
       from y left join products_kleardata_metadata m on m.entity_id=y.raw_id and m.date=y.dt and y.source=m.source
       where y.value>=0 and (y.source like 'kleardata%' or
       (y.source in ('metro_official','metro_mot_city_monthly','mot_province_urban','hainan_tourism_city_monthly',
       'nbs_goods_retail','endata_cn_monthly') and y.freq='monthly') or
       y.source in ('metrowatch','qimai_cn_iphone','film_fund_weekly','film_fund_daily_archive','nbs_provincial_services')
       or (y.source='metrodb' and y.freq='daily') or
       (y.source in ('beijing_tourism_districts','mct_agency_received','mct_agency_organized','mct_hotels') and y.freq='quarterly'))
       and obj not in ('全国','北京市','新疆生产建设兵团','全国星级旅游饭店','新疆兵团星级旅游饭店')
       qualify count(*)over(partition by y.source,y.freq,metric,item,dt)=1)
    select *,row_number()over(order by source,freq,item,metric,dt) rid from base;
    create temp table places as select distinct if(obj='吉林市','吉林',obj) place,id anchor,category from endpoints
    where tier='完整' and domain='tourism' and category in ('城市','省级地区','全域旅游','北京市分区旅游','北京全市旅游');
    create temp table mapping as
    with links as (select distinct id,layer from endpoints where tier='完整' and level='specific'),
    parents as (select economic_id id,unnest(parent_ids) anchor from economic_catalog where level='specific'),
    paths as (
    select rid,m.id anchor,'对象' route from market m join links l using(id) where m.place is null
    union all select rid,anchor,'集合' from market join parents using(id) where anchor in(select id from evidence)
    and field in ('商品','电影','零售')
    union all select rid,l.id,'零售映射' from market m join
      (select distinct id,case
      when regexp_matches(obj,'美妆|洁面|口红|隔离霜|眼霜|面膜|粉底|眼影|乳液|面霜|唇彩|腮红|卸妆|爽肤水|防晒|眉笔|眼线') then '化妆品类'
      when regexp_matches(obj,'水果蔬菜|零食|糕点') then '粮油、食品类'
      when regexp_matches(obj,'男装|女装|服饰配件|布料') then '服装、鞋帽、针纺织品类'
      when regexp_matches(obj,'书籍|教材|美术材料') then '文化办公用品类'
      when regexp_matches(obj,'乐器|吉他|钢琴|笛子|玩具|积木|拼图|公仔|玩偶') then '体育、娱乐用品类'
      when regexp_matches(obj,'收纳整理|厨具') then '日用品类' end retail
      from endpoints where tier='完整' and layer='平台类目') l on m.obj=l.retail where field='零售'
    union all select rid,anchor,if(field='旅游','目的地','同地') from market m join places p using(place)
    where (p.category='省级地区')=(m.place not in ('北京','天津','重庆','上海') and
        (m.source like 'mct_agency%' or m.source in ('nbs_provincial_services','mot_province_urban') or segment='省级')))
    select * from paths qualify dense_rank() over(partition by rid order by route='集合')=1;
    """)
    # All observed peers, including those with no link. Never bridge a reporting gap.
    db.execute("""create temp table comparable_market as
      with l as (select *,lag(value) over w base,lag(stop) over w prev,
      lag(dt) over w prev_dt,lag(rid) over w prev_id
      from market window w as(partition by source,freq,item,metric,unit,segment,sub order by dt)),
      changes as (select *,if(metric='occupancy_rate',value-base,ln(1+value)-ln(1+base)) dy
      from l where (dt=prev+1 or (source='beijing_tourism_districts' and dt=prev_dt+interval 1 year))
      and (field!='电影' or value+base>0)),
      ranks as (select *,count(*)over w peers,median(dy)over w center,
      rank() over(partition by source,freq,metric,segment,sub,dt,stop,unit order by dy) pos,
      count(*)over(partition by source,freq,metric,segment,sub,dt,stop,unit,dy) ties,
      percent_rank()over(partition by source,freq,metric,segment,sub,dt,stop,unit order by base) prior
      from changes window w as(partition by source,freq,metric,segment,sub,dt,stop,unit))
      select *,100*((pos-1+0.5*ties)/peers-0.5) score,100*(dy-center) growth from ranks where peers>=2;""")


def exposure(db):
    # History ends before the day an expression reaches an object.
    db.execute("""create temp table prior_c as
      with h as (select phenomenon_id c,date dt, sum(intensity)over w volume,
        count(*) filter(intensity>0) over w n_days,
        sum(intensity)over(partition by phenomenon_id order by date range between 7 preceding and 1 preceding) recent,
        sum(comments+danmaku)over w responses,sum(videos)over w posts
        from culture_daily window w as(partition by phenomenon_id order by date range between 28 preceding and 1 preceding))
      select h.*,if(kind='潮流',1,0) trend from h join cat using(c)
      semi join (select distinct c,dt from evidence) using(c,dt);
      create temp table linked as
      with channels as (select distinct rid,anchor,route,dt,stop from mapping join market using(rid)),
      daily_c as (select m.rid,m.route,e.dt,e.origin, min(e.channel) channel,
      avg(coalesce(ln(1+volume),0)) scale_x,avg(coalesce(recent/nullif(volume,0),0)) pace,
      avg(coalesce(n_days,0)/28) persistence,avg(coalesce(responses/nullif(responses+posts,0),0)) participation,
      avg(trend) trend,avg(direct_share) as path_direct,avg(cast(e.explicit as int)) literal
      from channels m join evidence e on m.anchor=e.id and e.dt between m.dt and m.stop and e.tier='完整'
      join (select id as aid,c as cid,avg(direct_edge::int) direct_share from endpoints where tier='完整' group by all) link on link.aid=e.id and link.cid=e.c join prior_c h on h.c=e.c and h.dt=e.dt group by all)
      select rid, sum(if(channel='video',1e6/v,0.6e6/nullif(replies,0))) attention,
        avg(scale_x) scale_x,avg(pace) pace,avg(persistence) persistence,
        avg(participation) participation,avg(trend) trend,avg(path_direct) path_direct,avg(literal) literal
      from daily_c join denom using(dt) group by rid;
      create temp table routes as
      select rid,route,string_agg(distinct anchor,',' order by anchor) anchor from mapping group by all;
      create temp table measures as
      select m.rid,r.route,coalesce(if(place='吉林' and segment='市级','吉林市',place),if(field='零售',m.obj,null),r.anchor) anchor,ln(1+coalesce(attention,0)/(stop-m.dt+1)) x,
      scale_x,pace,persistence,participation,trend,path_direct,literal
      from market m join routes r using(rid) left join linked using(rid)
      union all select m.rid,'商品主题',s.event,t.x,null,null,null,null,null,null,null
      from market m join selected s on raw_id=entity_id join topic_x t on s.event=t.event and m.dt=t.dt;
      """)
    return db.sql("""select m.field,m.source,m.freq,m.metric,m.segment,m.sub,m.dt,m.stop,m.item,m.id,m.prior,m.base,
      m.value,m.score,m.growth,m.peers,m.quality,m.prev_dt,b.x old_x,a.* exclude(rid),
      s.role,s.choices,s.seen,m.obj from comparable_market m
      join measures a using(rid) join measures b on b.rid=m.prev_id and a.route=b.route and a.anchor=b.anchor
      left join selected s on s.entity_id=m.raw_id
      order by m.source,m.freq,m.metric,m.item,a.route,m.dt""").df()


KEY = ["source", "freq", "metric", "item", "route", "anchor"]
STYLE = ["scale_x", "pace", "persistence", "participation", "trend", "path_direct", "literal"]
OUT = ["score", "magnitude", "upper", "lower", "growth"]


def panel(d):
    assert not d.duplicated(KEY + ["dt"]).any()
    d["dx"] = d.x - d.old_x
    d["magnitude"] = abs(d.score)
    d["upper"] = 100.0 * (d.score >= 40)
    d["lower"] = 100.0 * (d.score <= -40)
    d["month"] = d.dt.dt.strftime("%Y-%m")
    d["series"] = d.source + "|" + d.freq + "|" + d.metric + "|" + d.segment + "|" + d.route
    d["shock"] = d.series + "|" + d.anchor + "|" + d.dt.astype(str)
    d["topic"] = d.route.eq("商品主题") & ~d.role.isin(["brand_spillover", "control"])
    d["linked"] = ~d.route.eq("商品主题") & ~(d.field.eq("商品") & d.role.notna())
    d["primary"] = (
        (d.topic | d.linked)
        & d.metric.isin(["visitor_count", "sales_volume", "box_office", "revenue"])
        & ~d.source.isin(["mct_agency_organized", "beijing_tourism_districts"])
        & ~d.field.isin(["年度服务", "零售"])
    )
    # One outcome per unit. For tourism keep arrivals, not departures or overlaps.
    d.loc[(d.field == "电影") & (d.metric != "box_office"), "primary"] = False
    # Retain finer frequency first when two sources cover the same object and interval.
    dated = d[d.primary & d.field.isin(["游戏", "电影", "交通"])].copy()
    dated["length"] = (dated.stop - dated.dt).dt.days
    for _, b in dated.groupby("id"):
        if b.source.nunique() == 1 and b.freq.nunique() < 2:
            continue
        used = set()
        for row in b.sort_values(["length", "dt", "source"]).itertuples():
            span = range(row.dt.toordinal(), row.stop.toordinal() + 1)
            if used.isdisjoint(span):
                used.update(span)
            else:
                d.at[row.Index, "primary"] = False
    assert not d[d.primary].duplicated(["source", "freq", "item", "dt"]).any()
    for delta, name in [(1, "past"), (-1, "future")]:
        shift = d.groupby(KEY, sort=False)[["dx", "dt", "prev_dt"]].shift(delta)
        d[name] = shift.dx.where(shift.dt.eq(d.prev_dt) if delta == 1 else shift.prev_dt.eq(d.dt))
    return d


def weights(d):
    # First divide the common shock across its members. Equal mass per field.
    w = 1 / d.groupby("shock", sort=False).shock.transform("size")
    return w / w.groupby(d.field).transform("sum")


def standard(x, w):
    m = np.average(x, weights=w, axis=0)
    sd = np.sqrt(np.average((x - m) ** 2, axis=0, weights=w))
    return (x - m) / np.where(sd > 1e-9, sd, 1)


def residual(mat, group, w):
    z = pd.DataFrame(mat)
    sums = z.mul(w, axis=0).groupby(group).transform("sum").values
    return mat - sums / pd.Series(w).groupby(group).transform("sum").values[:, None]


def fit(d, label, terms=("dx",), fixed="series", out=OUT, scheme="领域", controls=("prior",)):
    if len(d) < 3:
        return []
    w = weights(d)
    if scheme == "观测":
        w = pd.Series(1.0, index=d.index)
    if scheme == "锚点":
        w = w / w.groupby([d.field, d.anchor]).transform("sum")
        w = w / w.groupby(d.field).transform("sum")
    w = w.to_numpy()
    x = d[[*terms, *controls]].to_numpy(float)
    # Scale in the native market before combining fields.
    for idx in d.groupby("field").indices.values():
        x[idx] = standard(x[idx], w[idx])
    y = d[out].to_numpy(float)
    if fixed:
        both = residual(np.column_stack([x, y]), d[fixed].to_numpy(), w)
        x, y = both[:, : x.shape[1]], both[:, x.shape[1] :]
    gram = (x.T * w) @ x
    inv = np.linalg.pinv(gram)
    proj = inv @ (x.T * w)
    beta = proj @ y
    err = y - x @ beta
    results = []
    groups = [pd.factorize(d[k])[0] for k in ["anchor", "month"]]
    ng = [g.max() + 1 for g in groups]
    dof = min(ng) - 1
    for j, name in enumerate(terms):
        if (inv @ gram)[j, j] < 0.999:
            continue
        inf = proj[j, :, None] * err
        # Sum cluster components without subtracting their overlap.
        var = np.zeros(len(out))
        for g, n in zip(groups, ng):
            sums = np.zeros((n, len(out)))
            np.add.at(sums, g, inf)
            if n > 1:
                var += (sums * sums).sum(axis=0) * n / (n - 1)
        se = np.sqrt(var) if dof >= 2 else np.full(len(out), np.nan)
        ci = t.ppf(0.975, dof) * se
        for k, target in enumerate(out):
            results.append(
                {
                    "sample": label,
                    "term": name,
                    "target": target,
                    "n": len(d),
                    "shocks": d.shock.nunique(),
                    "anchors": ng[0],
                    "months": ng[1],
                    "fields": d.field.nunique(),
                    "start": d.dt.min(),
                    "end": d.stop.max(),
                    "beta": beta[j, k],
                    "lo": beta[j, k] - ci[k],
                    "hi": beta[j, k] + ci[k],
                    "p": 2 * t.sf(abs(beta[j, k]) / se[k], dof) if se[k] > 0 else np.nan,
                }
            )
    return results


def adjust(rows):
    f = pd.DataFrame(rows)
    ok = f.p.notna()
    if ok.any():
        f.loc[ok, "q"] = false_discovery_control(f.loc[ok, "p"])
    return f


def comparisons(d):
    main = d[d.primary].copy()
    rows = []
    for key, b in d.groupby(["field", "source", "metric", "freq", "segment", "route"]):
        rows.append(
            dict(
                zip(["field", "source", "metric", "freq", "segment", "route"], key),
                n=len(b),
                items=b.item.nunique(),
                primary_items=b.loc[b.primary, "item"].nunique(),
                anchors=b.anchor.nunique(),
                change=b.dx.ne(0).sum(),
                primary=b.primary.sum(),
                start=b.dt.min(),
                end=b.stop.max(),
                quality=b.quality.iloc[0],
                peers=b.peers.median(),
            )
        )
    save("03_12", rows)
    main["abs_growth"] = main.growth.abs()
    main["market_date"] = main.series + "|" + main.dt.astype(str)
    main["person"] = main.series + "|" + main.item
    base = fit(main, "领域等权")
    for label, mask in [
        ("单品不混类目", main.segment.ne("类目")),
        ("去集合延伸", main.route.ne("集合")),
        ("本期或上期有语境", main.x.gt(0) | main.old_x.gt(0)),
    ]:
        base += fit(main[mask], label)
    for field, b in main.groupby("field"):
        base += fit(b, field) + fit(main[main.field != field], "去" + field)
    base += fit(main, "观测等权", scheme="观测") + fit(main, "锚点等权", scheme="锚点")
    base += fit(main, "同期固定效应", fixed="market_date") + fit(main, "对象固定效应", fixed="person")
    base += fit(main[main.quality == "actual"], "仅实际统计")
    base += fit(main[main.route != "商品主题"], "仅正式图及其延伸")
    base += fit(main[main.route.isin(["对象", "目的地"])], "具体与目的地")
    base += fit(main[main.peers >= 4], "至少四个同行")
    base += fit(main[main.freq != "daily"], "非日频")
    base += fit(main[main.dt < "2025-07-01"], "前段") + fit(main[main.dt >= "2025-07-01"], "后段")
    base += fit(main[main.field.isin(["旅游", "住宿", "交通"])], "目的地消费")
    base += fit(main[~main.field.isin(["旅游", "住宿", "交通"])], "非目的地消费")
    for label, b in [
        ("领域等权", main),
        *main.groupby("field"),
        ("前段", main[main.dt < "2025-07-01"]),
        ("后段", main[main.dt >= "2025-07-01"]),
        ("实际统计", main[main.quality == "actual"]),
        ("去电影", main[main.field != "电影"]),
        ("同期固定效应", main),
        ("对象固定效应", main),
    ]:
        base += fit(
            b,
            label,
            fixed={"同期固定效应": "market_date", "对象固定效应": "person"}.get(label, "series"),
            out=["abs_growth"],
        )
    estimates = save("03_13", adjust(base))
    timed = []
    for name, b in [("共同样本", main), *main.groupby("field"), *main.groupby("freq")]:
        timed += fit(b.dropna(subset=["past", "future"]), name, ("past", "dx", "future"))
    save("04_13", adjust(timed))
    main["jump"] = main.dx.abs()
    movement = []
    for sample, b in [
        ("领域等权", main),
        *main.groupby("field"),
        ("同期固定效应", main),
        ("前段", main[main.dt < "2025-07-01"]),
        ("后段", main[main.dt >= "2025-07-01"]),
        ("实际统计", main[main.quality == "actual"]),
        ("锚点等权", main),
        ("非日频", main[main.freq != "daily"]),
        *[("去" + f, main[main.field != f]) for f in sorted(main.field.unique())],
    ]:
        movement += fit(
            b,
            sample,
            ["jump", "dx"],
            fixed="market_date" if sample == "同期固定效应" else "series",
            out=["score", "magnitude", "upper", "lower"],
            scheme="锚点" if sample == "锚点等权" else "领域",
        )
    save("05_13", adjust(movement))
    return main, estimates


def breakdown(db, d, dated_titles):
    by = []
    for key, b in d.groupby(["source", "freq", "segment", "metric", "route"]):
        if b.dx.std() > 1e-8:
            by += fit(b, "/".join(key), out=["score", "growth"])
    ip = d[d.topic & d.metric.eq("sales_volume")].copy()
    for name, b in [
        *ip.groupby("role"),
        *ip.groupby("source"),
        ("标题先于本期", ip[ip.seen <= ip.prev_dt]),
        ("唯一匹配", ip[ip.choices == 1]),
        ("去首月", ip[ip.prev_dt > "2025-01-01"]),
        ("剔除单品最多主题", ip[ip.anchor != ip.anchor.value_counts().idxmax()]),
        ("去单品数前三", ip[~ip.anchor.isin(ip.anchor.value_counts().head(3).index)]),
        ("仅原网络单品", d[(d.route == "对象") & (d.segment == "单品") & (d.metric == "sales_volume")]),
        ("集合成员", d[(d.route == "集合") & (d.segment == "单品") & (d.metric == "sales_volume")]),
        ("同品牌外溢和对照", d[(d.route == "商品主题") & ~d.topic & (d.metric == "sales_volume")]),
    ]:
        by += fit(b, name, out=["score", "growth"])
    # Same observations for sales volume, sales value and unit revenue.
    money = d[d.topic & d.metric.eq("sales_amount")]
    ip = ip.merge(
        money[["item", "anchor", "dt", "base", "value"]],
        on=["item", "anchor", "dt"],
        suffixes=("", "_yuan"),
        validate="one_to_one",
    )
    ip = ip[ip[["base", "value", "base_yuan", "value_yuan"]].min(axis=1) > 0].copy()
    ip["observed"] = [
        (r.anchor, r.item, r.prev_dt) in dated_titles and (r.anchor, r.item, r.dt) in dated_titles
        for r in ip.itertuples()
    ]
    ip["quantity"] = 100 * np.log(ip.value / ip.base)
    ip["amount"] = 100 * np.log(ip.value_yuan / ip.base_yuan)
    ip["price"] = ip.amount - ip.quantity
    ip["cell"] = ip.source + "|" + ip["sub"] + "|" + ip.month
    for name, b in [
        ("同平台品类月", ip),
        *ip.groupby("role"),
        ("两期原题命中", ip[ip.observed]),
        ("唯一匹配", ip[ip.choices == 1]),
        ("去前三", ip[~ip.anchor.isin(ip.anchor.value_counts().head(3).index)]),
        ("去首月", ip[ip.prev_dt > "2025-01-01"]),
        ("京东", ip[ip.source == "kleardata_jd"]),
        ("非京东", ip[ip.source != "kleardata_jd"]),
    ]:
        by += fit(b, "量价/" + name, fixed="cell", out=["quantity", "amount", "price", "score"])

    control = db.sql("""with refs as (select distinct event,entity_id from cohort where role='control'
        and entity_id not in(select entity_id from cohort where role not in ('control','brand_spillover')))
        select event anchor,source,dt,sub,avg(score) ctrl,avg(prior) initial,avg(growth) ctrl_growth
        from comparable_market m join refs on refs.entity_id=m.raw_id
        where metric='sales_volume' group by all""").df()
    pairs = ip.merge(control, on=["source", "dt", "anchor", "sub"])
    pairs["gap"] = pairs.score - pairs.ctrl
    pairs["gap_growth"] = pairs.growth - pairs.ctrl_growth
    by += fit(pairs, "同主题平台品类配对", out=["gap", "gap_growth"], controls=["prior", "initial"])
    save("03_14", adjust(by))


def conditions(main):
    a = main[main.x.gt(0) & main.scale_x.notna()].copy()
    a["market_date"] = a.series + "|" + a.dt.astype(str)
    rows = []
    for label, b in [
        ("全部", a),
        ("前段", a[a.dt < "2025-07-01"]),
        ("后段", a[a.dt >= "2025-07-01"]),
        ("同期固定效应", a),
        *[(f"去{f}", a[a.field != f]) for f in sorted(a.field.unique())],
    ]:
        rows += fit(
            b,
            label,
            STYLE,
            "market_date" if label == "同期固定效应" else "series",
            out=["score", "magnitude", "upper", "lower"],
            controls=["prior", "x", "old_x"],
        )
    save("05_10", adjust(rows))
    return a


def other_consumption(db):
    # The same city can host several unrelated events. Keep only one horizon per event.
    events = db.sql("""with cases as (
       select y.*,split_part(scope,'｜',2) place,
       if(source='camet_holiday_rail','节假日客运',if(category='足球赛事','足球','文娱活动')) field
       from y where (source='camet_holiday_rail' or (metric in ('attendance','tickets_sold','revenue')
       and source in ('culture_postshows','culture_awards','organizer_official','cfl_fbref_attendance')))
       and freq='irregular' and dt>=date '2020-01-15' and stop<=date '2026-08-17'
       qualify row_number()over(partition by source,raw_id,metric,if(source='camet_holiday_rail',dt,null)
          order by stop-dt desc,dt)=1),
       parents as (select economic_id id,unnest(parent_ids) anchor from economic_catalog
          where level='specific' and domain='events'),
       event_map as (select distinct id,anchor from cases join parents using(id)
             union select distinct id,id from cases),
       connections as (select id,string_agg(anchor,',' order by anchor) place
          from event_map where anchor in (select id from evidence) group by id),
       relevant as (select * from cases where place in(select place from places where category!='省级地区')
          union all select c.* exclude(place,field),g.place,'活动语境' field
          from cases c join connections g using(id) where field!='节假日客运'),
       dates as (select distinct place,dt,stop from relevant),
       refs as (select distinct place,e.dt,e.origin,e.channel from evidence e join places on id=anchor
          where category!='省级地区' and tier='完整'
          union select g.place,e.dt,e.origin,e.channel from connections g join event_map m using(id)
          join evidence e on e.id=m.anchor where e.tier='完整'),
       daily as (select place,dt,sum(if(channel='video',1e6/v,0.6e6/nullif(replies,0))) hot
          from refs join denom using(dt) group by all),
       aligned as (select p.place,p.dt,p.stop,
          ln(1+coalesce(sum(hot) filter(e.dt<p.dt),0)/14) pre,
          ln(1+coalesce(sum(hot) filter(e.dt between p.dt and p.stop),0)/(p.stop-p.dt+1)) current_x,
          ln(1+coalesce(sum(hot) filter(e.dt>p.stop),0)/14) post
          from dates p left join daily e on p.place=e.place and e.dt between p.dt-14 and p.stop+14 group by p.place,p.dt,p.stop)
       select c.field,c.metric,place anchor,dt,stop,c.source,c.category,c.raw_id,
          strftime(dt,'%Y-%m') as month,ln(1+value)*100 outcome,ln(stop-dt+1) duration,
          pre,current_x,post from relevant c join aligned using(place,dt,stop)
       order by c.source,dt,c.raw_id,c.metric""").df()
    events["shock"] = events.anchor + events.dt.astype(str) + events.stop.astype(str)
    events["series"] = events.anchor + "|" + events.category.str.split("（").str[0]
    events.loc[events.field == "活动语境", "series"] = events.category
    results = []
    for key, a in events.groupby(["field", "metric"]):
        cal = pd.get_dummies(
            a.dt.dt.year.astype(str) if key[0] != "节假日客运" else a.dt.astype(str),
            drop_first=True,
            dtype=float,
        )
        # Only repeated city-category cells can identify a within-cell slope.
        a = a.join(cal)
        a = a[a.groupby("series").series.transform("size") > 1]
        results += fit(
            a,
            "/".join(key),
            ["pre", "current_x", "post"],
            out=["outcome"],
            controls=["duration", *cal.columns],
        )
    # Additional local monthly series lack a national cross section of comparable partners.
    local = db.sql("""with units as (
       select y.*,case when source='hainan_tourism_monthly' then '海南'
          when source='sanya_tourism_hotel_monthly' then '三亚' else split_part(scope,'｜',2) end place
       from y where freq='monthly' and (source in ('beijing_scenic_activity','sanya_tourism_hotel_monthly',
          'shanghai_catering_monthly','hainan_tourism_monthly') or
          (source='beijing_key_hotels' and raw_id='services:beijing-key-hotels'))),
       daily as (select distinct place,e.dt,e.origin,e.channel from evidence e join places on e.id=anchor
          where e.tier='完整' and place in(select place from units)),
       monthly as (select place,date_trunc('month',dt) dt,
          ln(1+sum(if(channel='video',1e6/v,0.6e6/nullif(replies,0)))/day(last_day(dt))) x
          from daily join denom using(dt) group by place,date_trunc('month',dt),day(last_day(dt))),
       obs as (select *,coalesce(x,0) z,if(metric='occupancy_rate',value,ln(1+value)) ly
          from units left join monthly using(place,dt))
       select raw_id||metric as series,place as anchor,metric as field,dt,stop,strftime(dt,'%Y-%m') as month,
           place||dt::varchar shock,z-lag(z)over w dx,ly-lag(ly)over w as dy,lag(ly)over w as prior
       from obs window w as(partition by raw_id,metric order by dt)
       qualify lag(stop)over w +1=dt order by raw_id,metric,dt""").df()
    local["outcome"] = 100 * local.dy
    for name, a in local.groupby("field"):
        cal = pd.get_dummies(a.dt.dt.month.astype(str), drop_first=True, dtype=float)
        results += fit(a.join(cal), "地方月报/" + name, out=["outcome"], controls=["prior", *cal.columns])
    save("04_14", adjust(results))


def transport(a):
    # Retrospective transfer. Hold out an industry and remove all shared anchors.
    rows = []
    a = a.round(9).copy()
    a["length"] = np.log1p((a.stop - a.dt).dt.days + 1)
    a["season"] = np.cos(2 * np.pi * a.dt.dt.month / 12)
    a["season_sin"] = np.sin(2 * np.pi * a.dt.dt.month / 12)
    basic = ["prior", "length", "season", "season_sin"]
    sizes = basic + ["old_x", "x"]
    for field, test in a.groupby("field"):
        train = a[(a.field != field) & ~a.anchor.isin(test.anchor)]
        wt = weights(train).to_numpy()
        w = weights(test).to_numpy()
        for target in ["score", "magnitude"]:
            for name in ["LASSO", "Boosting"]:
                for j, features in enumerate([basic, sizes, sizes + STYLE]):
                    scaler = StandardScaler().fit(train[features], sample_weight=wt)
                    model = (
                        Lasso(alpha=0.20, max_iter=3000)
                        if name == "LASSO"
                        else HistGradientBoostingRegressor(
                            max_iter=60,
                            max_leaf_nodes=7,
                            learning_rate=0.05,
                            l2_regularization=2,
                            early_stopping=False,
                            random_state=SEED,
                        )
                    )
                    model.fit(
                        scaler.transform(train[features]), train[target], sample_weight=wt / wt.mean()
                    )
                    error = model.predict(scaler.transform(test[features])) - test[target]
                    mse = np.average(error**2, weights=w)
                    if j == 0:
                        base = mse
                    if j == 1:
                        size = mse
                    rows.append(
                        {
                            "field": field,
                            "target": target,
                            "method": name,
                            "features": ["经济与日历", "加入热度", "加入传播特征"][j],
                            "train": len(train),
                            "test": len(test),
                            "anchors": test.anchor.nunique(),
                            "mae": np.average(abs(error), weights=w),
                            "rmse": np.sqrt(mse),
                            "mse": mse,
                            "gain": 100 * (1 - mse / base),
                            "style_gain": 100 * (1 - mse / size) if j == 2 else np.nan,
                        }
                    )
    save("05_11", rows)


def mismatch(main):
    # Exchange whole bundles of units sharing a signal within market and date.
    rows = []
    rng = np.random.default_rng(SEED)
    for sample, b in [
        ("领域等权", main),
        *main.groupby("field"),
        *[("去" + f, main[main.field != f]) for f in sorted(main.field.unique())],
    ]:
        x = b.groupby(["field", "series", "dt", "anchor"], as_index=False)[
            ["dx", "prior", "score", "magnitude"]
        ].mean()
        cell = ["series", "dt"]
        x = x[x.groupby(cell).dx.transform("std").gt(1e-8)].reset_index(drop=True)
        if x.empty:
            continue
        g = x.groupby(cell, sort=False).ngroup().to_numpy()
        assert (np.diff(g) >= 0).all()
        w = (1 / x.groupby("field").dx.transform("size")).values
        z = residual(x[["dx", "prior", "score", "magnitude"]].values, g, w)
        for idx in x.groupby("field").indices.values():
            z[idx, 0] = standard(z[idx, 0], w[idx])
        y = z[:, 2:]
        p = z[:, 1] * np.sqrt(w)
        if p @ p > 0:
            y = y - z[:, 1, None] * (p @ (y * np.sqrt(w[:, None]))) / (p @ p)
        obs = z[:, 0] @ (y * w[:, None]) / w.sum()
        draws = []
        for _ in range(999):
            ix = np.argsort(g + rng.random(len(g)))
            draws.append(z[ix, 0] @ (y * w[:, None]) / w.sum())
        draws = np.asarray(draws)
        for i, targ in enumerate(["score", "magnitude"]):
            rows.append(
                {
                    "sample": sample,
                    "target": targ,
                    "n": len(x),
                    "groups": len(np.unique(g)),
                    "fields": x.field.nunique(),
                    "actual": obs[i],
                    "null_mean": draws[:, i].mean(),
                    "p": (1 + (abs(draws[:, i]) >= abs(obs[i])).sum()) / 1000,
                    "p025": np.quantile(draws[:, i], 0.025),
                    "p975": np.quantile(draws[:, i], 0.975),
                }
            )
    save("05_12", adjust(rows))


def figures(r):
    use = [
        "领域等权",
        "交通",
        "住宿",
        "商品",
        "旅游",
        "游戏",
        "电影",
        "观测等权",
        "锚点等权",
        "同期固定效应",
        "对象固定效应",
        "仅实际统计",
        "前段",
        "后段",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.6), sharey=True)
    for ax, k, title in zip(axes, ["score", "magnitude"], ["增速在同行中的排名", "增速排名偏离中位的幅度"]):
        s = r[r.target.eq(k)].set_index("sample").loc[use]
        loc = np.arange(len(s))
        ax.axvline(0, color="#8b9aa3", lw=1)
        ax.hlines(loc, s.lo, s.hi, color=BLUE, lw=1.3)
        ax.scatter(s.beta, loc, c=[RED] + [BLUE] * 6 + [RED] * 7, s=21, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("百分点 / 注意力变化增加一个标准差")
        ax.grid(axis="y", alpha=0.13)
        for split in [0.5, 6.5, 11.5]:
            ax.axhline(split, lw=0.6, color="#c2c9ce")
    axes[0].set_yticks(loc, [f"{n}  ({int(v):,})" for n, v in zip(use, s.n)], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("图 3.3    关注度增加时，相关对象的需求增速会领先同行吗？", fontsize=14)
    fig.text(
        0.015,
        0.019,
        "2020—2026.08 · 括号为对象期数。点为调整前期规模后的斜率，线为按关联对象及月份聚类的 95% 区间。\n按原频率比较，含市场监测和收入估算，未纳入迁入指数。前后段以 2025 年 7 月为界。",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(path(3, "F03_03.pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    f = pd.read_csv(path(5, "T05_11.csv"))
    f = f[f.features == "加入传播特征"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
    for ax, target, title in zip(axes, ["score", "magnitude"], ["增速排名", "排名偏离幅度"]):
        tab = f[f.target == target].pivot(index=["field", "test"], columns="method", values="style_gain")
        pos = np.arange(len(tab))
        for j, (m, col) in enumerate([("LASSO", BLUE), ("Boosting", RED)]):
            ax.barh(pos + (j - 0.5) * 0.32, tab[m], height=0.30, color=col, label=m)
        ax.axvline(0, color="#84929a", lw=0.9)
        ax.set_title(title)
        ax.set_xlabel("均方误差下降幅度（%）")
        ax.grid(axis="x", alpha=0.15)
    axes[0].set_yticks(pos, [f"{name}  ({n:,})" for name, n in tab.index])
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=2,
        frameon=False,
    )
    fig.suptitle("图 5.4    留出一个领域后，传播特征还能改善判断吗？", fontsize=14)
    fig.text(
        0.02,
        0.02,
        "2020—2026.08 · 同期回顾检验，括号为有语境的测试对象期数。相对已加入热度的模型，正值为改善。",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    fig.savefig(path(5, "F05_04.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def demand(db):
    dated_titles = topics(db)
    observations(db)
    d = panel(exposure(db))
    main, r = comparisons(d)
    breakdown(db, d, dated_titles)
    other_consumption(db)
    a = conditions(main)
    transport(a)
    mismatch(main)
    figures(r)
