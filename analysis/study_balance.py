"""Same-object contrasts and transfer tests at observed reporting frequencies."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chinese_calendar import holidays, workdays
from scipy.stats import t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from analysis.study import BLUE, RED, SEED, path, save

TARGETS = ["direction", "magnitude", "tail", "up", "down"]
GROUPS = ["field", "source", "freq", "metric", "layer"]
SERIES = ["source", "freq", "metric", "id"]


def comparable(db):
    # Rank against the whole observed market, including objects outside the graph.
    db.execute("""create temp table growth as
      with raw as (
       select *,case when source like 'kleardata%' then split_part(scope,'｜',-1)
             when source='baiduqianxi' then category else '' end segment
       from y where freq in ('daily','weekly','monthly','quarterly') and value>=0
       and (freq!='daily' or source in ('baiduqianxi','metrowatch','qimai_cn_iphone','maoyan_day_rank','metrodb'))
       and (source!='baiduqianxi' or category='城市')
       qualify count(*) over(partition by source,freq,metric,id,dt)=1),
      step as (select *,lag(stop) over w prev,lag(value) over w last_y from raw
         window w as (partition by source,freq,metric,id,segment,unit order by dt))
      select id,source,metric,freq,dt,stop,unit,segment,last_y,value,
          ln(1+value)-ln(1+last_y) change_y from step where prev+1=dt;
      create temp table matched as
      with ranked as (select *, count(*) over w peers,
       rank() over(partition by source,metric,freq,unit,segment,dt,stop order by change_y) pos,
       count(*) over(partition by source,metric,freq,unit,segment,dt,stop,change_y) ties,
       percent_rank() over(partition by source,metric,freq,unit,segment,dt,stop order by last_y) prior
       from growth window w as (partition by source,metric,freq,unit,segment,dt,stop))
      select p.*,r.peers,r.prior,r.change_y, (pos-1+ties*0.5)/peers-0.5 as direction
      from periods p join ranked r using(id,dt,stop,source,freq,unit,metric)
      where p.tier='完整' and peers>=4""")
    panel = db.sql("""select *,case sector when 'games' then '游戏' when 'products' then '商品'
      when 'services' then '轨交' when 'movies' then '电影' when 'events' then '活动'
      when 'tourism' then if(quality='proxy','迁入','旅游') end field
      from matched order by source,freq,metric,id,dt""").df()
    assert not panel.duplicated(SERIES + ["dt"]).any()
    panel["main"] = (
        panel.metric.isin(
            ["sales_volume", "visitor_count", "box_office", "migration_in", "attendance", "revenue"]
        )
        & ~((panel.sector == "events") & (panel.metric == "revenue"))
        & panel.source.ne("mct_agency_organized")
    )
    panel["magnitude"] = panel.direction.abs()
    panel["up"] = (panel.direction >= 0.4).astype(float)
    panel["down"] = (panel.direction <= -0.4).astype(float)
    panel["tail"] = panel.up + panel.down
    return panel


def contrasts(d, lag=0):
    # Compare the same object's active and silent periods. Keep day of week fixed.
    a = d.copy()
    if lag:
        z = a.groupby(SERIES)[[*TARGETS, "dt", "stop"]].shift(-lag)
        mask = (
            z.dt.eq(a.stop + pd.Timedelta(days=1)) if lag == 1 else z.stop.eq(a.dt - pd.Timedelta(days=1))
        )
        a = a.loc[mask].copy()
        a[TARGETS] = z.loc[mask, TARGETS]
    daily = a.freq.eq("daily")
    a["calendar"] = np.where(daily, a.dt.dt.year * 1000 + a.dt.dt.month * 10 + a.dt.dt.weekday, 0)
    group = SERIES + ["calendar"]
    controls = a[a.uses == 0].groupby(group)[TARGETS].mean()
    pairs = a[a.uses > 0].join(controls, on=group, rsuffix="_ref").dropna(subset=["direction_ref"]).copy()
    for k in TARGETS:
        pairs[k] = (pairs[k] - pairs.pop(k + "_ref")) * 100
    return pairs


def equal(d, keys):
    weights = np.ones(len(d))
    for i, key in enumerate(keys):
        weights /= d.groupby(keys[:i])[key].transform("nunique").values if i else d[key].nunique()
    return weights / d.groupby(keys)[keys[0]].transform("size").values if keys else weights / len(d)


def estimate(d, weights):
    w = np.array(weights) / sum(weights)
    values = d[TARGETS].to_numpy()
    avg = w @ values
    out = {
        "n": len(d),
        "objects": d.id.nunique(),
        "domains": d["group" if "group" in d else "field"].nunique(),
        "effective": 1 / (w @ w),
        **dict(zip(TARGETS, avg)),
    }
    # Separate cluster checks protect against repeated objects and shared dates.
    u = pd.DataFrame(w[:, None] * (values - avg))
    bands = []
    for cluster in [d.id, d.dt.dt.to_period("M")]:
        score = u.groupby(cluster.to_numpy()).sum()
        n = len(score)
        if n >= 6:
            bands.append(t.ppf(0.975, n - 1) * np.sqrt((score**2).sum(axis=0) * n / (n - 1)))
    if len(bands) == 2:
        for k, r in zip(TARGETS, np.maximum(*bands)):
            out[k + "_lo"] = out[k] - r
            out[k + "_hi"] = out[k] + r
    return out


def features(db, p):
    # Each exposed economic observation is scored once. Share its weight among phenomena.
    keys = SERIES + ["dt", "stop"]
    db.register("active_sample", p[keys])
    links = db.sql("""with scope as (select c,count(distinct id) breadth from net
        where tier='完整' group by c),
       joint as (select a.*,s.c, sum(s.n) n, count(distinct s.dt) as days,
          sum(s.interactions) replies, sum(s.intensity) intensity,
          sum(s.intensity) filter(s.dt<=a.dt::date+cast(floor(date_diff('day',a.dt,a.stop)/2) as int)) front,
          bool_or(marketing) promo
        from active_sample a join signals s on a.id=s.id and s.dt between a.dt and a.stop
        where s.tier='完整' group by all)
       select j.*, h.history_days,h.history_volume,kind='潮流' trend,breadth,weight,via from joint j left join lateral (select count(*) history_days,coalesce(sum(s.intensity),0) history_volume from signals s where s.c=j.c and s.id=j.id and s.tier='完整' and s.dt between j.dt::date-7 and j.dt::date-1) h on true join cat using(c)
       join scope using(c) join net using(c,id) where tier='完整'
       order by source,freq,metric,id,dt,c""").df()
    db.unregister("active_sample")
    links["share"] = links.n / links.groupby(keys).n.transform("sum")
    links["cw"] = links.share / links.groupby("c").share.transform("sum")
    links["span"] = (links.stop - links.dt).dt.days + 1
    links["density"] = links.days / links.span
    links["pace"] = links.front.fillna(0) / links.intensity.replace(0, np.nan)
    links["participation"] = links.replies / links.n
    daily = links.span.eq(1)
    links.loc[daily, "density"] = links.history_days / 7
    links.loc[daily, "pace"] = links.intensity / (links.intensity + links.history_volume / 7)
    cols = ["trend", "breadth", "weight", "via", "density", "pace", "participation", "promo"]
    links[cols] = links[cols].astype(float).mul(links.share, axis=0)
    x = links.groupby(keys)[cols + ["cw"]].sum()
    x["volume"] = np.log1p(links.groupby(keys).intensity.sum())
    x["culture"] = links.loc[links.groupby(keys).n.idxmax()].set_index(keys).c
    x["members"] = links.groupby(keys).c.agg(frozenset)
    result = p.join(x, on=keys, validate="1:1").reset_index(drop=True)
    assert result.culture.notna().all()
    result["group"] = result.field.replace({"迁入": "旅游"})
    membership = links[keys + ["c", "share", "trend", "weight", "via"]].merge(
        result[keys + ["field"]].reset_index(), on=keys
    )
    rows = []
    for label, g in [
        ("全体", membership),
        ("前段", membership[membership.stop < "2025-07-01"]),
        ("后段", membership[membership.dt >= "2025-07-01"]),
        ("热梗", membership[membership.trend == 0]),
        ("潮流", membership[membership.trend > 0]),
        ("可传递", membership[membership.via > 0]),
        ("仅直接", membership[membership.via == 0]),
        ("强度至少一成", membership[membership.weight >= 0.1 * membership.share]),
        ("强度低于一成", membership[membership.weight < 0.1 * membership.share]),
        ("跨指标组", membership[membership.groupby("c").field.transform("nunique") >= 2]),
        ("去游戏", membership[membership.field != "游戏"]),
        ("仅游戏", membership[membership.field == "游戏"]),
        ("至少五期", membership[membership.groupby("c").dt.transform("nunique") >= 5]),
        ("多对象", membership[membership.groupby("c").id.transform("nunique") >= 2]),
    ]:
        w = g.share / g.groupby("c").share.transform("sum")
        w = w.groupby(g["index"]).sum()
        score = result.loc[g["index"], "up"].to_numpy() * g.share / g.groupby("c").share.transform("sum")
        by_culture = score.groupby(g.c).sum()
        radius = t.ppf(0.975, len(by_culture) - 1) * by_culture.sem()
        rows.append(
            {
                "sample": label,
                "cultures": g.c.nunique(),
                "up_median": by_culture.median(),
                "up_positive": by_culture.gt(0).sum(),
                "culture_low": by_culture.mean() - radius,
                "culture_high": by_culture.mean() + radius,
                **estimate(result.loc[w.index], w),
            }
        )
    save("05_08", rows)
    return result


def balanced(db, p):
    rows = []
    for key, g in p.groupby(GROUPS):
        a = contrasts(g)
        record = {
            **dict(zip(GROUPS, key)),
            "main": g.main.iloc[0],
            "transitions": len(g),
            "active": g.uses.gt(0).sum(),
            "first": g.dt.min(),
            "last": g.stop.max(),
            "n": 0,
        }
        # Include continuously active series in a separate within-object dose check.
        dose = g.groupby("id").uses.rank(pct=True)
        x = dose - dose.groupby(g.id).transform("mean")
        varied = g.groupby("id").uses.transform("nunique") > 1
        if varied.any():
            record["varied"] = int(varied.sum())
            for k in TARGETS[:3]:
                y = g[k] - g.groupby("id")[k].transform("mean")
                w = equal(g[varied], ["id"])
                record["dose_" + k] = 50 * (w @ (x * y)[varied]) / (w @ (x * x)[varied])
        if len(a):
            record.update(estimate(a, equal(a, ["id"])))
        rows.append(record)
    save("03_09", rows)
    rows = []
    for lag in [0, -1, 1]:
        active = contrasts(p[p.main], lag)
        for freq, g in active.groupby("freq"):
            for field, a in g.groupby("field"):
                rows.append({"freq": freq, "lag": lag, "scheme": field, **estimate(a, equal(a, ["id"]))})
            rows.append(
                {"freq": freq, "lag": lag, "scheme": "领域等权", **estimate(g, equal(g, ["field", "id"]))}
            )
        if lag:
            continue
        data = features(db, active)

        for name, keys in [
            ("观测", []),
            ("对象", ["id"]),
            ("领域", ["group", "id"]),
            ("指标分层", ["group", "field", "freq", "id"]),
            ("文化", None),
        ]:
            rows.append(
                {
                    "freq": "综合",
                    "lag": 0,
                    "scheme": name,
                    **estimate(data, data.cw if keys is None else equal(data, keys)),
                }
            )
        for field in sorted(data.group.unique()):
            sub = data[data.group != field]
            rows.append(
                {
                    "freq": "综合",
                    "lag": 0,
                    "scheme": "去" + field,
                    **estimate(sub, equal(sub, ["group", "id"])),
                }
            )
        sub = data[data.field != "迁入"]
        rows.append(
            {"freq": "综合", "lag": 0, "scheme": "去迁入代理", **estimate(sub, equal(sub, ["group", "id"]))}
        )
    r = save("04_11", rows)
    print(
        r.query("lag==0")[["freq", "scheme", "n", "objects", "direction", "magnitude", "tail"]].to_string(
            index=False
        )
    )
    return data


def rotation(panel, data):
    """Rotate outcomes inside the same comparison sets, keeping all links and weights fixed."""
    keys = SERIES + ["dt"]
    cal = SERIES + ["calendar"]
    d = panel[panel.main].copy()
    d["calendar"] = np.where(
        d.freq.eq("daily"), d.dt.dt.year * 1000 + d.dt.dt.month * 10 + d.dt.dt.weekday, 0
    )
    d = d.merge(data[cal].drop_duplicates(), on=cal).sort_values(cal + ["dt"]).reset_index(drop=True)
    group = d.groupby(cal)
    codes = group.ngroup().to_numpy()
    starts = group.cumcount().to_numpy()
    counts = np.bincount(codes)
    offset = np.arange(len(d)) - starts
    assert np.all(codes[offset] == codes)
    active = d.uses.gt(0).to_numpy()
    location = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(data[keys]))
    assert len(location) == active.sum() and (location >= 0).all()
    schemes = {
        "观测": equal(data, []),
        "对象": equal(data, ["id"]),
        "领域": equal(data, ["group", "id"]),
        "指标分层": equal(data, ["group", "field", "freq", "id"]),
        "文化": data.cw / data.cw.sum(),
    }
    coeff = np.zeros((len(d), len(schemes)))
    coeff[location] = np.column_stack(list(schemes.values()))
    for w in coeff.T:
        w[~active] = (-np.bincount(codes, weights=w) / np.bincount(codes[~active], minlength=len(counts)))[
            codes[~active]
        ]
    y = d[TARGETS].to_numpy() * 100
    actual = coeff.T @ y
    assert np.allclose(actual, np.column_stack(list(schemes.values())).T @ data[TARGETS].values)
    rng = np.random.default_rng(SEED)
    null = np.empty((999, *actual.shape))
    for j in range(len(null)):
        ix = offset + (starts + rng.integers(counts)[codes]) % counts[codes]
        null[j] = coeff.T @ y[ix]
    from scipy.stats import false_discovery_control

    p = (1 + (np.abs(null) >= np.abs(actual)).sum(axis=0)) / 1000
    q = false_discovery_control(p.ravel()).reshape(p.shape)
    rows = []
    for i, s in enumerate(schemes):
        for j, k in enumerate(TARGETS):
            lo, hi = np.quantile(null[:, i, j], [0.025, 0.975])
            rows.append(
                {
                    "scheme": s,
                    "target": k,
                    "actual": actual[i, j],
                    "null_low": lo,
                    "null_high": hi,
                    "p": p[i, j],
                    "q": q[i, j],
                }
            )
    save("05_09", rows)


def transfer(data):
    # Retrospective responses, not operational forecasts. No IDs in X.
    d = data.copy()
    d["length"] = (d.stop - d.dt).dt.days + 1
    d["month"] = d.dt.dt.month
    d["year"] = d.dt.dt.year
    base = ["prior", "peers", "length", "month", "year", "promo"]
    blocks = {
        "规模": ["volume"],
        "传播": ["trend", "density", "pace", "participation"],
        "结构": ["weight", "breadth", "via"],
    }
    full = base + [col for block in blocks.values() for col in block]
    variants = {
        "基础": base,
        "仅加规模": base + blocks["规模"],
        "全部": full,
        "去结构": [c for c in full if c not in blocks["结构"]],
    }
    rows = []
    splits = [("领域", field, d.group != field, d.group == field) for field in sorted(d.group.unique())]
    for key in ["id", "culture"]:
        for i, (train, test) in enumerate(GroupKFold(5).split(d, groups=d[key])):
            if key == "culture":
                held = set().union(*d.members.iloc[test])
                cells = pd.MultiIndex.from_frame(d[SERIES + ["calendar"]])
                overlap = cells.isin(cells[test])
                train = [j for j in train if d.members.iloc[j].isdisjoint(held) and not overlap[j]]
            splits.append(("对象" if key == "id" else "文化", str(i + 1), train, test))
    for unit, label, train, test in splits:
        a, b = d.loc[train], d.loc[test]
        w = equal(a, ["group", "id"]) * len(a)
        v = equal(b, ["group", "id"])
        for target in TARGETS:
            errors = {}
            for name, cols in variants.items():
                model = HistGradientBoostingRegressor(
                    max_iter=50,
                    max_leaf_nodes=7,
                    learning_rate=0.06,
                    early_stopping=False,
                    random_state=SEED,
                )
                model.fit(a[cols], a[target], sample_weight=w)
                errors[name] = v @ ((model.predict(b[cols]) - b[target].values) ** 2)
            rows.append(
                {
                    "unit": unit,
                    "held": label,
                    "target": target,
                    "train": len(a),
                    "test": len(b),
                    "objects": b.id.nunique(),
                    "cultures": b.culture.nunique(),
                    **errors,
                    "gain": 1 - errors["全部"] / errors["基础"] if errors["基础"] > 0 else np.nan,
                }
            )
    result = save("05_07", rows)
    print(result.groupby(["unit", "target"])[["基础", "仅加规模", "全部", "去结构"]].mean())


def daily_check(errors):
    d = errors.dropna(subset=["z"]).copy()
    d["uses"] = d.local_x.gt(0).astype(int)
    d["freq"] = "daily"
    d["metric"] = d.field
    d["stop"] = d.dt
    d["direction"] = d.z
    d["magnitude"] = d.z.abs()
    d["tail"] = d.up | d.down
    d[TARGETS] = d[TARGETS].astype(float)
    out = []
    for lag in [-1, 0, 1]:
        a = contrasts(d, lag)
        a[["direction", "magnitude"]] /= 100
        for field, b in [*a.groupby("field"), ("领域等权", a)]:
            out.append({"field": field, "lag": lag, **estimate(b, equal(b, ["field", "id"]))})
    save("03_10", out)
    checks = []
    special = pd.DatetimeIndex(list(holidays) + list(workdays))
    for name, h in [
        ("全部", d),
        ("前段", d[d.dt < "2025-07-01"]),
        ("后段", d[d.dt >= "2025-07-01"]),
        ("去节假调休", d[~d.dt.isin(special)]),
        ("去宣传", d[d.promo == 0]),
        ("去头部", d.assign(uses=d.trim_x.gt(0).astype(int))),
        ("高置信", d.assign(uses=d.high_x.gt(0).astype(int))),
        ("缩尾", d.assign(magnitude=d.magnitude.clip(upper=3))),
    ]:
        a = contrasts(h, 1)
        a[["direction", "magnitude"]] /= 100
        for field, b in [*a.groupby("field"), ("领域等权", a)]:
            checks.append({"sample": name, "field": field, **estimate(b, equal(b, ["field", "id"]))})
    save("04_12", checks)


def event_cases(db):
    save(
        "03_11",
        db.sql("""select p.obj,p.source,p.metric,p.dt,p.stop,p.value,p.unit,
      p.stop-p.dt+1 duration,
      count(distinct (x.dt,x.origin)) filter(x.dt<p.dt) before14,
      count(distinct (x.dt,x.origin)) filter(x.dt between p.dt and p.stop) during,
      count(distinct (x.dt,x.origin)) filter(x.dt>p.stop) after14
      from periods p left join evidence x on x.id=p.id and x.tier=p.tier
      and x.dt between p.dt-14 and p.stop+14
      where p.sector='events' and p.tier='完整' group by all order by p.dt,p.obj,p.metric""").df(),
    )


def figure():
    r = pd.read_csv(path(4, "T04_11.csv"))
    a = r[(r.freq == "综合") | ((r.lag == 0) & (r.scheme != "领域等权"))].copy()
    a["label"] = (
        a.freq.map({"daily": "日", "weekly": "周", "monthly": "月", "quarterly": "季", "综合": "汇总"})
        + " · "
        + a.scheme
    )
    fig, axs = plt.subplots(1, 3, figsize=(10, 7.7), sharey=True)
    for ax, k, label in zip(axs, TARGETS, ["增速相对排名", "偏离中位的幅度", "两端出现率"]):
        y = np.arange(len(a))
        ax.axvline(0, color="#8999a0", lw=0.8)
        ax.hlines(y, a[k + "_lo"], a[k + "_hi"], color=BLUE, lw=1)
        ax.scatter(a[k], y, c=np.where(a.freq.eq("综合"), RED, BLUE), s=20)
        ax.set_title(label)
        ax.set_xlabel("百分点")
        ax.grid(axis="y", alpha=0.16)
    axs[0].set_yticks(y, a.label + "  (" + a.n.astype(str) + ")", fontsize=8)
    axs[0].invert_yaxis()
    fig.suptitle("图 5.3    有文化语境时，经济增速在同类对象中的位置有何变化？", fontsize=14)
    fig.text(
        0.02,
        0.025,
        "2020—2026.08 · 同对象有语境期减无语境期，括号为活跃期数。线为对象和月份聚类中较宽的95%区间，稀疏组只画点。",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    fig.savefig(path(5, "F05_03.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def balance(db, errors):
    p = comparable(db)
    data = balanced(db, p)
    daily_check(errors)
    event_cases(db)
    rotation(p, data)
    transfer(data)
    figure()
