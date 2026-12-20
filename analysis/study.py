"""Frozen-table study. Run from repository root with python -m analysis.study."""

import argparse
import time
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import linear_sum_assignment
from scipy.stats import t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.collect_economic import EconomicStore
from scripts.database import ROOT

OUT = ROOT / "reports/study"
DIRS = ["", "attention", "network", "response", "dynamics", "heterogeneity", "prediction"]
SEED = 20261219
BLUE, RED = "#135678", "#c44e29"
mpl.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#adb9bf",
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)


def path(i, file):
    folder = OUT / (f"{i:02}_{DIRS[i]}" if i else "")
    folder.mkdir(exist_ok=True)
    return folder / file


def save(code, rows):
    data = pd.DataFrame(rows)
    data.to_csv(path(int(code[:2]), f"T{code}.csv"), index=False, encoding="utf-8-sig", float_format="%.9g")
    return data


def plot(i, title, note, ylabel, xlabel="", number=1):
    ax = plt.gca()
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5e9", lw=0.7)
    ax.set_title(f"图 {i}.{number}   {title}", loc="left", fontsize=14, color="#142f41", pad=14)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    plt.figtext(0.025, 0.025, note, fontsize=8.5, color="#425761")
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(path(i, f"F{i:02}_{number:02}.pdf"), metadata={"CreationDate": None})
    plt.close()


def setup(db, stages):
    db.execute("""create temp table cat as select phenomenon_id c,name,type kind,
        independent_video_count works, regions[1] section, start_date onset,peak_date peak,
        end_date finish,year(peak_date) yr, lifecycle life,peak_intensity height,
        peak_date-start_date speed,end_date-start_date+1 span,
        date '2026-08-31'-start_date+1 horizon from culture_catalog""")
    if stages - {1, 7}:
        db.read_csv(str(ROOT / "TrendData/outputs/文化经济关联网络.csv"), sample_size=-1).create_view(
            "readout"
        )
        db.execute("""create temp table edges as select tier,phenomenon_id c,source_id s,
          target_id dest,origin activity,destination obj,domain,level,category,entity_type as layer,relation k,
          relationship link, 同源可达来源数 support,示例标题 title
          from culture_economic_network join readout using(phenomenon_id,source_id,target_id)
          cross join (values ('高置信'),('完整')) v(tier)
          where tier='完整' or 高置信路径='是';
          create temp table endpoints as
          with demand as (select tier,c,dest s,bool_or(k=2) direct_edge,bool_or(k=3) transfer
          from edges where k in (2,3) group by all)
          select e.*,substr(dest,3) id,direct_edge,transfer from edges e
          join demand using(tier,c,s) where link='需求满足'""")
    if stages & {0, 3, 4, 5, 6}:
        db.execute("""create temp table y as select economic_id id,entity_id raw_id,name obj,
          period_start dt,period_end stop,source,scope,frequency freq,metric,unit,
          data_kind quality,category,value from economic_catalog_demand where value is not null""")


def audit(db):
    db.read_parquet(str(ROOT / "BilibiliData/processed/culture_occurrences/*.parquet")).create_view("occ")
    keys = {
        "culture_catalog": ("phenomenon_id", "peak_date"),
        "culture_daily": ("phenomenon_id,date", "date"),
        "culture_occurrences": ("phenomenon_id,bvid,date,channel,origin", "date"),
        "economic_catalog": ("economic_id", None),
        "economic_demand": (
            "entity_id,source,frequency,metric,period_start,period_end,scope",
            "period_start",
        ),
        "culture_economic_links": ("phenomenon_id,source_id,target_id", None),
    }
    rows = []
    for name, (key, date) in keys.items():
        table = "occ" if name == "culture_occurrences" else name
        dates = f"min({date}),max({date})" if date else "null,null"
        r = db.execute(f"select count(*),count(distinct ({key})),{dates} from {table}").fetchall()[0]
        rows.append([name, key, *r])
    print(save("00_01", pd.DataFrame(rows, columns=["输入", "组合键", "行数", "唯一组合", "最早", "最晚"])))
    assert db.execute("""select count(*)=35114 and count(distinct(c,s,dest))=35114
        from edges where tier='完整'""").fetchall()[0][0]
    assert db.execute("select count(*) from endpoints").fetchall()[0][0] == 13554
    save(
        "00_02",
        db.sql("""select source,freq,metric,unit,quality,min(dt) first_day,max(stop) last_day,
         count(distinct id) objects,count(*) n from y group by all order by all""").df(),
    )
    flow = db.sql("""with a as (select distinct tier,c,id,peak from endpoints join cat using(c)),
       windows as (select tier,c,id,raw_id,source,scope,metric,unit,quality,
       count(distinct dt) filter(freq='daily' and abs(dt-peak)<=14 and dt=stop) ndays
       from a join y using(id) group by all)
       select tier,count(distinct(c,id)) pairs,count(distinct(c,id)) filter(ndays>=0) observed,
       count(distinct(c,id)) filter(ndays=29) peak14,count(distinct c) filter(ndays=29) phenomena,
       count(distinct id) filter(ndays=29) objects from a left join windows using(tier,c,id)
       group by tier order by tier""").df()
    print(save("00_03", flow))
    assert sorted(flow.peak14) == [125, 640]


def attention(db):
    cat = db.sql("from cat order by c").df()
    out = []
    for cols in [["kind"], ["kind", "yr"], ["kind", "life"]]:
        for _, g in cat.groupby(cols):
            row = {k: g[k].iloc[0] for k in cols}
            row.update(n=len(g), closed=g.finish.count(), left_boundary=g.onset.eq("2020-01-01").sum())
            for col in ["works", "height", "speed", "span"]:
                for p in [25, 50, 75]:
                    row[f"{col}{p}"] = g[col].quantile(p / 100)
            out.append(row)
    print(save("01_01", out).head(2).to_string())
    save(
        "01_02",
        db.sql("""with d as (select date,max(video_exposure) v,
        max(comment_exposure+danmaku_exposure) i from culture_daily group by date)
        select year(date) yr,count(*) ndays,median(v) video_median,median(i) interaction_median
        from d group by all order by yr""").df(),
    )
    curve = save(
        "01_03",
        db.sql("""with x as (select kind,c,date-peak as lagday,intensity,
       count(*) over(partition by c) n from cat join culture_daily on phenomenon_id=c
       where abs(date-peak)<=28)
       select kind,lagday,count(*) n,median(intensity) y,avg(intensity) mean_y
       from x where n=57 group by all order by all""").df(),
    )
    save(
        "01_04",
        db.sql("""select name,kind,works,onset,peak,finish,life,height from cat
       where name in ('搭子','班味','旅行转场','citywalk','苏超城市对阵','我的阿勒泰','特种兵旅游','跟着悟空游山西')
       order by peak""").df(),
    )
    plt.figure(figsize=(8, 4.4))
    for (kind, g), color in zip(curve.groupby("kind"), [RED, BLUE]):
        plt.plot(g.lagday, g.y, color=color, label=f"{kind}  n={g.n.iloc[0]}")
    plot(
        1,
        "峰值前后四周的典型传播轨迹",
        "B站 · 2020.01—2026.08   仅纳入完整57日序列，按现象等权取中位数",
        "曝光标准化日强度",
        "距峰值日（天）",
    )


def network(db):
    summary, groups, channels = [], [], []
    for tier in ["高置信", "完整"]:
        for omit in [False, True]:
            sql = f"""from endpoints where tier='{tier}'""" + (" and activity!='乐器演奏'" if omit else "")
            stats = db.sql(f"""select c, count(distinct id) ids,count(distinct obj) names,
              count(distinct domain) sectors,count(distinct activity) needs,
              bool_or(transfer and not direct_edge)::int via {sql} group by c""").df()
            g = db.sql("from cat order by c").df().join(stats.set_index("c"), on="c")
            cols = ["ids", "names", "sectors", "needs", "via"]
            g[cols] = g[cols].fillna(0)
            g["hit"] = (g.ids > 0).astype(int)
            g["multi"] = (g.sectors > 1).astype(int)
            g["trend"] = (g.kind == "潮流").astype(int)
            g["bucket"] = pd.qcut(g.works, 5, labels=False)
            tag = {"tier": tier, "omit_music": omit}
            for keys in [["kind"], ["kind", "bucket"]]:
                for key, v in g.groupby(keys):
                    groups.append(
                        {
                            **tag,
                            **dict(zip(keys, key)),
                            "n": len(v),
                            "min": v.works.min(),
                            "max": v.works.max(),
                            "matched": v.hit.sum(),
                            "cross": v.multi.sum(),
                            "pairs": v.ids.sum(),
                            **v[cols + ["hit", "multi"]].mean().to_dict(),
                        }
                    )
            ranges = g.groupby("kind")[["works", "horizon"]]
            lo, hi = ranges.min().max(), ranges.max().min()
            g = g[((g[lo.index] >= lo) & (g[hi.index] <= hi)).all(axis=1)].copy()
            g["section"] = g.section.where(g.section.map(g.section.value_counts()) >= 60, "其他")
            g = g[g.groupby("section").trend.transform("nunique") == 2]
            X = pd.get_dummies(
                g[["trend", "yr", "section"]], columns=["yr", "section"], drop_first=True, dtype=float
            )
            X = sm.add_constant(X.assign(size_log=np.log1p(g.works), time_log=np.log(g.horizon)))
            model = sm.GLM(g.hit, X, family=sm.families.Binomial()).fit(cov_type="HC0")
            p, q = [model.predict(X.assign(trend=j)) for j in [1, 0]]
            grad = ((p * (1 - p)) @ X.assign(trend=1) - (q * (1 - q)) @ X.assign(trend=0)) / len(g)
            se = (grad @ model.cov_params() @ grad) ** 0.5
            d = (p - q).mean()
            summary.append(
                {
                    **tag,
                    "n": len(g),
                    "min_works": lo.works,
                    "max_works": hi.works,
                    "min_time": lo.horizon,
                    "max_time": hi.horizon,
                    "trend": p.mean(),
                    "meme": q.mean(),
                    "diff": d,
                    "low": d - 1.96 * se,
                    "high": d + 1.96 * se,
                    "size_OR_double": 2**model.params.size_log,
                }
            )
            if not omit:
                routes = db.sql(f"""select activity,count(distinct c) phenomena,
                  count(distinct id) objects,count(distinct(c,id)) pairs,
                  count(distinct(c,obj)) named,count(distinct c) filter(transfer and not direct_edge) via_only
                  {sql} group by activity order by pairs desc,activity""").df()
                routes["tier"] = tier
                channels.append(routes)
    save("02_01", groups)
    adj = save("02_02", summary)
    print(adj.to_string(index=False))
    save("02_03", pd.concat(channels))
    plt.figure(figsize=(8, 4))
    for i, r in adj.iterrows():
        plt.errorbar(
            r["diff"] * 100,
            3 - i,
            xerr=(r.high - r.low) * 50,
            fmt="o",
            color=RED if r.omit_music else BLUE,
            capsize=4,
        )
    plt.yticks(range(4), ["完整 · 去乐器", "完整", "高置信 · 去乐器", "高置信"])
    plt.axvline(0, color="gray", lw=1)
    plt.ylim(-0.6, 3.6)
    plot(
        2,
        "控制传播条件后，潮流与热梗的经济连接率差",
        f"B站与文化经济网络 · 2020.01—2026.08   共同范围 n={adj.n.iloc[0]}，点为平均概率差，线为95%区间",
        "",
        "潮流减热梗（百分点）",
    )


# Frozen examples reviewed before fitting. Geographic exclusions apply to both tiers.
REJECT = {
    "搭子": "三亚 丽江 佛山 合肥 广州 成都 西安 郑州 福州 昆明",
    "我的阿勒泰": "乌鲁木齐",
    "旅行转场": "莆田",
    "班味": "杭州",
    "苏超城市对阵": "淮安",
    "南方小土豆": "厦门 白山 大连",
    "特种兵旅游": "上海 佛山 天门 广州 张家口 成都 山南",
}


def city_data(db):
    return db.sql("""select id,raw_id,obj,dt,value from y where source='baiduqianxi'
        and category='城市' and freq='daily' and metric='migration_in' and dt=stop
        order by id,dt""").df()


def windows(db):
    cities = city_data(db)
    wide = cities.pivot(index="dt", columns="id", values="value")
    meta = cities.drop_duplicates("id").set_index("id")
    meta["province"] = meta.raw_id.str.extract(r"city-(..)")
    assert meta.province.notna().all()
    edges = db.sql("""select tier,c,id,name,kind,works,span,life,onset,peak,
        bool_or(direct_edge) d,bool_or(transfer) v,
        bool_or(contains(title,replace(obj,'地区',''))) named
        from endpoints join cat using(c) where category='城市' and level='specific'
        group by all order by tier,c,id""").df()
    excluded = (
        db.sql("""select c,id from endpoints where tier='完整'
        union select c,economic_id id from (select economic_id,unnest(parent_ids) p from economic_catalog)
        join endpoints on p=id where tier='完整'""")
        .df()
        .groupby("c")
        .id.agg(set)
    )
    for anchor in ["onset", "peak"]:
        used = {}
        for (tier, c), g in edges.sort_values([anchor, "c", "id"]).groupby(["tier", "c"], sort=False):
            a = g.iloc[0]
            date = a[anchor]
            days = pd.date_range(date - pd.Timedelta(14, "D"), periods=29)
            block = wide.reindex(days).dropna(axis=1)
            ids = block.columns.intersection(g.id)
            if not len(ids):
                continue
            g = g.set_index("id").loc[ids]
            controls = block.columns.difference(list(excluded[c]))
            controls = controls[~meta.loc[controls, "obj"].isin(meta.loc[ids, "obj"])]
            base = block.iloc[:14].mean()
            trend = (block.iloc[7:14].mean() - block.iloc[:7].mean()) / base.clip(lower=0.01)
            valid = [
                i
                for i in ids
                if meta.at[i, "obj"] not in REJECT.get(a["name"], "").split() and g.at[i, "named"]
            ]
            matches = {}
            if valid and len(controls):

                def diff(s, valid=valid, controls=controls):
                    return s.loc[valid].to_numpy()[:, None] - s.loc[controls].to_numpy()

                gap = abs(diff(np.log(base.clip(lower=0.01))))
                slope = abs(diff(trend))
                same = (
                    meta.loc[valid, "province"].to_numpy()[:, None]
                    == meta.loc[controls, "province"].to_numpy()
                )
                cost = np.where(same | (gap > np.log(2)) | (slope > 0.25), 1e5, gap + 2 * slope)
                ii, jj = linear_sum_assignment(cost)
                matches = {valid[i]: controls[j] for i, j in zip(ii, jj) if cost[i, j] < 1e5}
            for i, r in g.iterrows():
                j = matches.get(i)
                status = "地名或语境" if i not in valid else ("无可比对照" if j is None else "纳入")
                rec = {
                    "tier": tier,
                    "anchor": anchor,
                    "c": c,
                    "event": a["name"],
                    "kind": a.kind,
                    "works": a.works,
                    "span": a.span,
                    "life": a.life,
                    "date": date,
                    "city": meta.at[i, "obj"],
                    "id": i,
                    "route": "双入口" if r.d and r.v else ("直接" if r.d else "传递"),
                    "status": status,
                }
                if j is None:
                    yield rec, None, None
                    continue
                overlap = any((tier, k) in used and (date - used[tier, k]).days <= 28 for k in (i, j))
                if not overlap:
                    for k in (i, j):
                        used[tier, k] = date
                rec.update(
                    control=meta.at[j, "obj"],
                    control_id=j,
                    overlap=overlap,
                    pre=base[i],
                    pre_c=base[j],
                    trend=trend[i],
                    trend_c=trend[j],
                )
                yield (
                    rec,
                    (block[i] - block[j]).values,
                    wide[i].reindex(days - pd.Timedelta(28, "D")).values
                    - wide[j].reindex(days - pd.Timedelta(28, "D")).values,
                )


def response(db):
    x = db.sql("""select phenomenon_id,date-peak lagday,intensity from culture_daily
          join cat on cat.c=phenomenon_id semi join (select distinct c from endpoints where category='城市') b
          on b.c=phenomenon_id where abs(date-peak)<=14 order by phenomenon_id,date""").df()
    series = x.pivot(index="phenomenon_id", columns="lagday", values="intensity")
    # Positive measured attention summed once per phenomenon and city.
    exposure = db.sql("""select tier,id,date,sum(intensity) total
        from (select distinct tier,id,c from endpoints where category='城市' and level='specific')
        join culture_daily on c=phenomenon_id where intensity>0 group by all""").df()
    daily = exposure.pivot(index="date", columns=["tier", "id"], values="total")
    records = []
    for r, delta, _ in windows(db):
        if delta is not None and r["anchor"] == "peak" and not r["overlap"]:
            z = series.loc[r["c"]].values
            dates = pd.date_range(r["date"] - pd.Timedelta(14, "D"), periods=29)
            cols = [(r["tier"], r[key]) for key in ("id", "control_id")]
            u, v = daily.reindex(index=dates, columns=cols).fillna(0).values.T
            diff = u - v
            assert np.isfinite(z).all()
            r.update(
                all_xy=(diff - diff.mean()) @ delta,
                all_xx=((diff - diff.mean()) ** 2).sum(),
                all_sum=diff.sum(),
            )
            w = z - z.mean()
            r.update(
                n=len(z),
                xy=w @ delta,
                xx=w @ w,
                sum_x=z.sum(),
                base_change=delta[15:22].mean() - delta[:7].mean(),
            )
        records.append(r)
    pairs = save("03_01", records)
    out = []
    paired = pairs.dropna(subset=["xy"])
    for exposure_type in ["锚定现象", "全关联"]:
        for tier, g in paired.groupby("tier"):
            if exposure_type == "全关联":
                g = g.assign(xx=g.all_xx, xy=g.all_xy, sum_x=g.all_sum)
            # Pair-day effects difference away common shocks. Demeaning absorbs pair-specific levels.
            sd = np.sqrt((g.xx + g.sum_x**2 / g.n).sum() / g.n.sum() - (g.sum_x.sum() / g.n.sum()) ** 2)

            def fit(h, sd=sd):
                return h.xy.sum() / h.xx.sum() * sd

            beta = fit(g)
            loo = np.array([fit(g[g.c != c]) for c in g.c.unique()])
            se = loo.std() * np.sqrt(len(loo) - 1)
            crit = t.ppf(0.975, len(loo) - 1)
            signs = np.random.default_rng(SEED).choice([-1, 1], size=(4999, len(g)))
            perm = signs @ g.xy.to_numpy() / g.xx.sum() * sd
            out.append(
                {
                    "tier": tier,
                    "exposure": exposure_type,
                    "events": len(loo),
                    "pairs": len(g),
                    "cities": g.id.nunique(),
                    "objects": len(set(g.id) | set(g.control_id)),
                    "object_days": 2 * g.n.sum(),
                    "start": g.date.min(),
                    "end": g.date.max(),
                    "baseline": g.pre.mean(),
                    "abs_trend_gap": abs(g.trend - g.trend_c).mean(),
                    "sd": sd,
                    "beta": beta,
                    "low": beta - crit * se,
                    "high": beta + crit * se,
                    "loo_min": loo.min(),
                    "loo_max": loo.max(),
                    "null_mean": perm.mean(),
                    "null025": np.quantile(perm, 0.025),
                    "null975": np.quantile(perm, 0.975),
                    "p": (1 + (abs(perm) >= abs(beta)).sum()) / 5000,
                }
            )
    print(save("03_02", out).to_string(index=False))
    plt.figure(figsize=(8, 3.8))
    for i, r in enumerate(out[:2]):
        plt.plot(
            [r["null025"], r["null975"]],
            [i, i],
            lw=8,
            color="#b6d4df",
            label="换边中间95%" if i == 0 else None,
        )
        plt.scatter(r["beta"], i, color=RED, zorder=4, s=55, label="真实网络" if i == 0 else None)
    plt.axvline(0, color="grey", lw=0.8)
    plt.ylim(-0.55, 1.65)
    plt.yticks([0, 1], [f"{r['tier']}  {r['pairs']}对" for r in out[:2]])
    plot(
        3,
        "同类城市随机换边与真实网络的同期斜率",
        "B站 × 百度迁徙 · 2020.01—2026.08   峰值±14天，4,999次配对置换",
        "",
        "每增加一个标准差注意力的迁入指数差（点）",
    )
    other = db.sql("""with a as (select distinct tier,c,id,name,peak from endpoints join cat using(c)),
       w as (select tier,c,id,name,peak,source,obj,unit,dt-peak lagday,value
       from a join y using(id) where freq='daily' and dt=stop and abs(dt-peak)<=14
       and source in ('metrowatch','qimai_cn_iphone')),
       z as (select tier,c,id,name,peak,source,obj,unit,
       avg(value) filter(lagday between -14 and -8) baseline,
       avg(value) filter(lagday between -7 and -1) pre,
       max(value) filter(lagday=0) day0,avg(value) filter(lagday between 1 and 7) post,
       avg(value) filter(lagday>=8) late from w group by all having count(distinct lagday)=29)
       select *,post-baseline change1,late-baseline change2 from z order by tier,source,obj,peak,c""").df()
    # Drop overlapping windows within each game for the independent-date comparison.
    extra = []
    history = (
        db.sql("""select id,dt,value from y where freq='daily' and source in
         ('metrowatch','qimai_cn_iphone') and dt=stop""")
        .df()
        .pivot(index="dt", columns="id", values="value")
    )
    for (tier, i), g in other.groupby(["tier", "id"]):
        last = pd.Timestamp.min
        for r in g.itertuples():
            selected = r.peak > last + pd.Timedelta(28, "D")
            if selected:
                last = r.peak
            prev = history[i].reindex(pd.date_range(r.peak - pd.Timedelta(49, "D"), periods=29)).values
            extra.append(
                [
                    r.Index,
                    selected,
                    prev[15:22].mean() - prev[:7].mean() if np.isfinite(prev).all() else np.nan,
                ]
            )
    other = other.join(pd.DataFrame(extra, columns=["idx", "separate", "placebo35"]).set_index("idx"))
    save("03_03", other)
    save(
        "03_05",
        other[other.separate]
        .groupby(["tier", "source", "obj", "unit"])
        .agg(
            windows=("peak", "size"),
            first=("peak", "min"),
            last=("peak", "max"),
            week1=("change1", "mean"),
            median=("change1", "median"),
            week2=("change2", "mean"),
            placebos=("placebo35", "count"),
            placebo_mean=("placebo35", "mean"),
        )
        .reset_index(),
    )
    save(
        "03_04",
        db.sql("""with a as (select distinct tier,c,id,name,peak,domain from endpoints join cat using(c)
       where domain in ('movies','events') or (domain='products' and layer='平台单品'))
       select tier,name,peak,obj,source,metric,unit,quality,dt,stop,value from a join y using(id)
       where peak between dt and stop order by all""").df(),
    )


def dynamics(db):
    rows = []
    for r, d, p in windows(db):
        if d is None:
            continue
        for label, u, h in [("14天", d, 14), ("7天", d, 7), ("提前28天", p, 14)]:
            if not np.isfinite(u).all():
                continue
            base = u[:7].mean() if h == 14 else u[7:14].mean()
            for lag in range(-h, h + 1):
                rows.append(
                    [
                        r["tier"],
                        r["anchor"],
                        label,
                        r["event"],
                        r["id"],
                        r["control_id"],
                        r["date"] - pd.Timedelta(28 if label == "提前28天" else 0, "D"),
                        r["overlap"],
                        lag,
                        u[14 + lag] - base,
                    ]
                )
    panel = pd.DataFrame(
        rows,
        columns=["tier", "anchor", "window", "event", "id", "control", "date", "overlap", "lag", "effect"],
    )
    curves = []
    effects = []
    for keys, g in panel.groupby(["tier", "anchor", "window"]):
        for clean in [True, False]:
            if not clean and not g.overlap.any():
                continue
            data = g[~g.overlap] if clean else g
            per = data.groupby(["event", "lag"]).effect.mean().unstack()
            tag = dict(zip(["tier", "anchor", "window"], keys), clean=clean)
            pairs = data[data.lag == 0]
            periods = {
                (k, d)
                for i, j, a in pairs[["id", "control", "date"]].itertuples(index=False, name=None)
                for k in (i, j)
                for d in pd.date_range(a - pd.Timedelta(int(data.lag.max()), "D"), periods=len(per.columns))
            }
            n = {
                "events": len(per),
                "pairs": len(pairs),
                "cities": pairs.id.nunique(),
                "object_days": len(periods),
            }
            for lag, v in per.items():
                curves.append(
                    {
                        **tag,
                        **n,
                        "lag": lag,
                        "effect": v.mean(),
                        "sd": v.std(),
                        "weighted": data.loc[data.lag == lag, "effect"].mean(),
                    }
                )
            for name, v in per.iterrows():
                one = pairs[pairs.event == name]
                effects.append(
                    {
                        **tag,
                        "event": name,
                        "date": one.date.iloc[0],
                        "pairs": len(one),
                        "lead": v.loc[-7:-1].mean() if keys[2] != "7天" else np.nan,
                        "day0": v[0],
                        "week1": v.loc[1:7].mean(),
                        "week2": v.loc[8:14].mean(),
                    }
                )
    curve = save("04_01", curves)
    save("04_02", effects)
    results = []
    for keys, g in pd.DataFrame(effects).groupby(["tier", "anchor", "window", "clean"]):
        for metric in ["lead", "day0", "week1", "week2"]:
            z = g[metric].dropna()
            if len(z):
                loo = (z.sum() - z) / (len(z) - 1) if len(z) > 1 else pd.Series(dtype=float)
                results.append(
                    dict(
                        zip(["tier", "anchor", "window", "clean"], keys),
                        phase=metric,
                        events=len(z),
                        pairs=g.pairs.sum(),
                        effect=z.mean(),
                        sd=z.std(),
                        weighted=np.average(z, weights=g.pairs),
                        loo_min=loo.min(),
                        loo_max=loo.max(),
                    )
                )
    stats = save("04_03", results)
    print(stats[(stats.tier == "高置信") & stats.clean].to_string(index=False))
    plt.figure(figsize=(8, 4.5))
    for anchor, label, color in [("onset", "起始", BLUE), ("peak", "峰值", RED)]:
        g = curve[
            (curve.tier == "高置信") & (curve.anchor == anchor) & curve.clean & (curve.window == "14天")
        ]
        plt.plot(
            g.lag,
            g.effect,
            color=color,
            marker=".",
            label=f"{label} · {g.events.iloc[0]}个现象 / {g.pairs.iloc[0]}对",
        )
    plt.axhline(0, color="grey", lw=0.8)
    plt.axvline(0, color="grey", lw=0.8, ls="--")
    plt.axvspan(-14, -8, color=BLUE, alpha=0.07)
    plot(
        4,
        "文化传播前后，关联城市相对对照的迁入变化",
        "B站 × 百度迁徙 · 2023—2025   高置信，现象等权，阴影为基期（前14至8日）",
        "迁入指数差的变化（点）",
        "距锚点（天）",
    )


def heterogeneity(db):
    data = pd.read_csv(path(3, "T03_01.csv"))
    data = data[data.status.eq("纳入") & data.overlap.eq(False)].copy()
    phases = pd.read_csv(path(4, "T04_02.csv"))
    phases = phases[phases.clean & phases.window.eq("14天")]
    data["size"] = np.where(data.works >= 1000, "千件及以上", "不足千件")
    data["duration"] = np.where(
        data.span.isna(), "未闭合", np.where(data.span >= 365, "至少一年", "不足一年")
    )
    rows = []
    heads = ["搭子", "旅行转场", "citywalk"]
    for (tier, anchor), g in data.groupby(["tier", "anchor"]):
        z = phases[(phases.tier == tier) & (phases.anchor == anchor)].set_index("event")

        def report(key, label, h, z=z, tier=tier, anchor=anchor):
            u = z.loc[h.event.unique()]
            rec = dict(
                tier=tier,
                anchor=anchor,
                group=key,
                label=label,
                events=len(u),
                pairs=len(h),
                cities=h.id.nunique(),
                **u[["lead", "day0", "week1", "week2"]].mean().to_dict(),
            )
            if anchor == "peak" and len(h):
                rec["pair_mean"] = h.base_change.mean()
                rec["per_unit"] = h.xy.sum() / h.xx.sum()
            rows.append(rec)

        report("剔除", "无", g)
        for head in heads:
            report("剔除", head, g[g.event != head])
        report("剔除", "三者", g[~g.event.isin(heads)])
        for key in ["kind", "size", "duration"]:
            for label, h in g.groupby(key):
                report(key, label, h)
    res = save("05_01", rows)
    # Direct roots already include the full support for that activity. Mixed entries are ambiguous.
    save(
        "05_02",
        data.groupby(["tier", "anchor", "route"])
        .agg(
            events=("c", "nunique"),
            pairs=("id", "size"),
            objects=("id", "nunique"),
            peak_change=("base_change", "mean"),
        )
        .reset_index(),
    )
    v = res[(res.tier == "高置信") & (res.anchor == "peak") & (res.group == "剔除")]
    print(v.to_string(index=False))
    plt.figure(figsize=(8, 4))
    plt.barh(range(5), v.week1, color=[BLUE, RED, RED, RED, BLUE], height=0.55)
    plt.axvline(0, color="grey", lw=0.8)
    plt.yticks(range(5), [f"{r.label}（{r.events}个 / {r.pairs}对）" for r in v.itertuples()])
    plt.gca().invert_yaxis()
    plot(
        5,
        "剔除头部现象后，峰值后首周的平均变化",
        "B站 × 百度迁徙 · 2024—2025   高置信，现象等权，括号内为现象数与配对数",
        "剔除项",
        "相对前14至8日的迁入指数净变化（点）",
    )


def title_attention(db, names):
    """Title-only replay, independent of the retrospective cultural graph."""
    months = pd.period_range("2024-06", "2026-06", freq="M")
    records = []
    for month in months:
        file = ROOT / f"BilibiliData/raw/videos/{month}.parquet"
        # One title can connect several destinations. Retain its fractional degree.
        daily = db.sql(f"""with videos as (
          select publish_date dt,case when regexp_matches(title,'旅行|旅游|游玩|打卡|攻略|出游|探店|徒步|一日游|周边游|自驾|骑行|露营|看展|逛街|演唱会')
          then list_distinct(regexp_extract_all(title,'{"|".join(names)}')) end cities
          from '{file.as_posix()}'), grouped as (select dt,cities,count(*) ct from videos group by all)
          select dt,city,sum(ct) n,sum(ct/nullif(len(cities),0)) wt,
          sum(case when cities is null then 0 when len(cities)=0 then ct else ct/len(cities) end) active from grouped
          left join lateral unnest(cities) u(city) on true group by all order by all""").df()
        records.append(daily)
        print(month, flush=True)
    raw = pd.concat(records, ignore_index=True)
    assert raw.dt.nunique() == len(pd.date_range("2024-06-01", "2026-06-30"))
    return raw


def predict_data(db):
    y = city_data(db).pivot(index="dt", columns="obj", values="value")
    first = y.loc["2024-01-23":"2024-06-30"].dropna(axis=1)
    names = first.mean().nlargest(30).index
    y = y[names].reindex(pd.date_range("2024-06-01", "2026-06-30"))
    raw = title_attention(db, names)
    # Unmatched titles count once. Fractional weights restore one count per matched title.
    total = raw[raw.city.isna()].set_index("dt").n + raw.dropna(subset="city").groupby("dt").wt.sum()
    total = total.round()

    def matrix(col):
        return (
            raw.dropna(subset="city")
            .pivot(index="dt", columns="city", values=col)
            .reindex_like(y)
            .fillna(0)
        )

    hits = matrix("n")
    weighted = matrix("wt")
    all_activity = raw.groupby("dt").active.sum().round()
    full = []
    for city in names:
        s = y[city]
        z = pd.DataFrame(
            {
                "target": s,
                "city": city,
                "lag2": s.shift(2),
                "lag7": s.shift(7),
                "lag14": s.shift(14),
                "avg7": s.shift(2).rolling(7).mean(),
                "avg28": s.shift(2).rolling(28).mean(),
                "weekday": s.index.weekday,
                "month": s.index.month,
                "sine": np.sin(2 * np.pi * s.index.dayofyear / 365.25),
                "cosine": np.cos(2 * np.pi * s.index.dayofyear / 365.25),
            }
        )

        def add(k, x, z=z):
            z[k] = x.shift(1)
            z[k + "7"] = x.shift(1).rolling(7).mean()

        add("volume", np.log1p(total))
        add("global", all_activity / total * 1e4)
        add("local", hits[city] / total * 1e6)
        add("share", weighted[city] / all_activity.clip(lower=1) * 1e4)
        add("joint", (hits[city] - weighted[city]) / hits[city].clip(lower=1))
        full.append(z.loc["2024-07-01":])
    panel = pd.concat(full).sort_index(kind="stable")
    assert not panel.isna().any().any()
    return panel


def prediction(db):
    frame = predict_data(db)
    X = pd.get_dummies(frame.drop(columns="target"), columns=["city", "weekday", "month"], dtype=float)
    y = frame.target
    extras = [
        ["volume", "volume7", "global", "global7"],
        ["local", "local7"],
        ["share", "share7", "joint", "joint7"],
    ]
    test = frame.index >= "2026-01-01"
    assert len(frame[test]) == 181 * 30 and frame[test].index.nunique() == 181
    folds = [("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"), ("2026-01-01", "2026-07-01")]
    scores = []
    pred = {"季节朴素": frame.lag7[test].values}
    for model, grid in [("LASSO", [0.001, 0.01]), ("Boosting", [7, 15])]:
        for m in range(4):
            features = X.drop(columns=[k for group in extras[m:] for k in group])
            errors = {}
            for j, (start, end) in enumerate(folds):
                train = frame.index < pd.Timestamp(start) - pd.Timedelta(1, "D")
                valid = (frame.index >= start) & (frame.index < end)
                assert frame.index[train].max() <= pd.Timestamp(start) - pd.Timedelta(2, "D")
                if j == 2:
                    best = min(errors, key=errors.get)
                for param in grid if j < 2 else [best]:
                    est = (
                        make_pipeline(StandardScaler(), Lasso(alpha=param, max_iter=5000))
                        if model == "LASSO"
                        else HistGradientBoostingRegressor(
                            max_leaf_nodes=param,
                            max_iter=120,
                            learning_rate=0.06,
                            early_stopping=False,
                            random_state=SEED,
                        )
                    )
                    est.fit(features[train], y[train])
                    p = est.predict(features[valid])
                    mae = np.abs(y[valid].values - p).mean()
                    scores.append(
                        [
                            model,
                            m,
                            param,
                            frame.index[train].max(),
                            train.sum(),
                            start,
                            frame.index[valid].max(),
                            valid.sum(),
                            mae,
                        ]
                    )
                    if j < 2:
                        errors[param] = errors.get(param, 0) + mae
                    else:
                        pred[f"{model} M{m}"] = p
    save(
        "06_01",
        pd.DataFrame(
            scores,
            columns=[
                "model",
                "group",
                "param",
                "last_label",
                "train_n",
                "first_target",
                "last_target",
                "n",
                "mae",
            ],
        ),
    )
    data = frame[test].copy()
    for label, p in pred.items():
        data[label] = p - data.target
    results = []
    for key, groups in [
        ("总体", [("合计", data)]),
        ("城市", data.groupby("city")),
        ("月份", data.groupby(data.index.strftime("%Y-%m"))),
    ]:
        for label, g in groups:
            for name in pred:
                err = g[name]
                mae = err.abs().mean()
                base = name.split()[0] + " M0" if " " in name else name
                prev = name[:-1] + str(int(name[-1]) - 1) if " " in name and name[-1] != "0" else name
                results.append(
                    {
                        "group": key,
                        "label": label,
                        "model": name,
                        "n": len(g),
                        "mae": mae,
                        "rmse": np.sqrt((err**2).mean()),
                        "r2": 1 - (err**2).sum() / ((g.target - g.target.mean()) ** 2).sum(),
                        "r2_m0": 1 - (err**2).sum() / (g[base] ** 2).sum() if " " in name else np.nan,
                        "gain": g[prev].abs().mean() - mae,
                        "gain_m0": g[base].abs().mean() - mae,
                    }
                )
    result = save("06_02", results)
    print(result.head(9).to_string(index=False))
    intervals = []
    plt.figure(figsize=(8, 4))
    for i, (model, color) in enumerate([("LASSO", BLUE), ("Boosting", RED)]):
        v = result[(result.group == "月份") & (result.model == model + " M2")]
        plt.bar(np.arange(6) + 0.36 * (i - 0.5), v.gain, width=0.35, color=color, label=model)
        daily = (data[model + " M1"].abs() - data[model + " M2"].abs()).groupby(level=0).mean().values
        starts = np.random.default_rng(SEED).integers(0, len(daily), size=(2000, 26, 1))
        idx = ((starts + np.arange(7)) % len(daily)).reshape(2000, -1)[:, : len(daily)]
        lo, hi = np.quantile(daily[idx].mean(axis=1), [0.025, 0.975])
        intervals.append({"model": model, "gain": daily.mean(), "low": lo, "high": hi})
    print(save("06_03", intervals))
    plt.xticks(range(6), [f"{m}月" for m in range(1, 7)])
    plt.axhline(0, lw=0.8, color="gray")
    plot(
        6,
        "加入城市关联投稿后的次日预测改善",
        "百度迁徙 × B站投稿 · 2026年上半年   30城，5,430个城市日，正值表示误差降低",
        "M1 − M2 平均绝对误差（指数点）",
    )


def verify():
    from pypdf import PdfReader

    def read(code):
        return pd.read_csv(path(int(code[:2]), f"T{code}.csv"))

    keys = read("00_01")
    assert keys["行数"].equals(keys["唯一组合"])
    assert read("01_01").iloc[:2].n.sum() == 2999
    breadth = read("02_01")
    pairs = breadth[breadth.bucket.isna() & ~breadth.omit_music].groupby("tier").pairs.sum()
    assert pairs.equals(read("00_03").set_index("tier").pairs.sort_index())
    dyn = read("04_01")
    dyn = dyn[dyn.clean & dyn.window.eq("14天") & dyn.anchor.eq("peak")]
    for r in read("03_02").itertuples():
        block = dyn[dyn.tier == r.tier]
        assert len(block) == 29 and block.object_days.eq(r.object_days).all()
        assert r.pairs * 58 == r.object_days
        v = read("05_01")
        v = v[(v.tier == r.tier) & v.anchor.eq("peak") & v.label.eq("无")].iloc[0]
        assert np.isclose(v.week1, block[block.lag.between(1, 7)].effect.mean())
    folds = read("06_01")
    assert ((pd.to_datetime(folds.first_target) - pd.to_datetime(folds.last_label)).dt.days >= 2).all()
    test = read("06_02")
    overall = test[test.group == "总体"].set_index("model")
    assert len(overall) == 9 and overall.n.eq(5430).all()
    for row in read("06_03").itertuples():
        assert np.isclose(overall.at[row.model + " M2", "gain"], row.gain)
    assert read("00_05").query("tier=='完整'").pairs.sum() == 7426
    for field, h in read("03_07").groupby("field"):
        curve = read("04_05")
        assert h.n.sum() == curve[(curve.field == field) & curve.lag.eq(0)].n.sum()
    for code in ("06_06", "06_07"):
        f = read(code)
        if code == "06_07":
            f = f[f.group.eq("总体")].assign(start="2026-01-01")
            assert f.groupby(["field", "method", "horizon"]).n.nunique().eq(1).all()
        assert ((pd.to_datetime(f.start) - pd.to_datetime(f.last_label)).dt.days > f.horizon).all()
    common = read("04_11").query("freq=='综合'").set_index("scheme")
    sample = common.loc["领域", "n"]
    assert read("03_09").query("main").n.sum() == sample
    assert read("05_07").groupby(["unit", "target"]).test.sum().eq(sample).all()
    assert np.isclose(read("05_08").iloc[0].up, common.loc["文化", "up"])
    placebo = read("05_09")
    assert placebo.q.between(0, 1).all() and len(placebo) == 25
    for r in placebo.itertuples():
        assert np.isclose(r.actual, common.loc[r.scheme, r.target])
    coverage = read("03_12")
    full = read("03_13").query("target=='score'").set_index("sample")
    assert coverage.primary.sum() == full.at["领域等权", "n"]
    fields = coverage.groupby("field").primary.sum()
    assert fields.gt(0).sum() == 6
    for name, n in fields[fields.gt(0)].items():
        assert full.at[name, "n"] == n
        assert full.at["去" + name, "n"] + n == full.at["领域等权", "n"]
    price = read("03_14").query("sample=='量价/同平台品类月'").set_index("target")
    assert np.isclose(price.at["amount", "beta"], price.at["quantity", "beta"] + price.at["price", "beta"])
    assert read("04_13").groupby("sample").n.nunique().eq(1).all()
    assert read("04_14")["sample"].str.contains("文娱活动").any()
    features = read("05_10").query("sample=='全部'")
    transfer = read("05_11")
    assert transfer.groupby(["method", "target", "features"]).test.sum().eq(features.iloc[0].n).all()
    assert transfer.groupby(["method", "target", "field"]).test.nunique().eq(1).all()
    assert read("05_12").q.between(0, 1).all()
    assert read("05_13").iloc[0].n == full.at["领域等权", "n"]
    for i, count in enumerate((1, 1, 3, 2, 4, 2), 1):
        for j in range(1, count + 1):
            assert len(PdfReader(path(i, f"F{i:02}_{j:02}.pdf")).pages) == 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="*", type=int, choices=None)
    parser.add_argument("--resume", type=int, choices=range(8), help="从指定阶段开始，重算到07")
    parser.add_argument("--rebuild", action="store_true", help="从原始稿件和互动重建语境与历史表达图")
    args = parser.parse_args()
    stages = set(range(args.resume, 8) if args.resume is not None else args.stages or range(8))
    if not stages <= set(range(8)):
        parser.error("阶段编号应为0至7")
    if stages == {7}:
        return verify()
    with (
        TemporaryDirectory(dir=ROOT / "BilibiliData/.state") as tmp,
        EconomicStore().connect(include_auxiliary=True) as db,
        threadpool_limits(4),
    ):
        db.execute(
            f"set threads=4; set memory_limit='4GB'; set temp_directory='{tmp.replace(chr(92), '/')}'"
        )
        setup(db, stages)
        dynamic = None
        for i in sorted(stages):
            if i in (0, 3, 4, 5, 6) and dynamic is None:
                from analysis.study_panel import Research

                dynamic = Research(db, stages, args.rebuild)
            start = time.monotonic()
            if i == 7:
                verify()
            else:
                [audit, attention, network, response, dynamics, heterogeneity, prediction][i](db)
                if i in (0, 3, 4, 5, 6):
                    dynamic.run(i)
            print(f"{i:02} OK {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
