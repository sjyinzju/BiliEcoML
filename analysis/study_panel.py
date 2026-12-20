"""Object-period analysis shared by Q3–Q6."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from chinese_calendar import holidays, workdays
from scipy.stats import false_discovery_control
from scipy.stats import t as student
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.study import BLUE, RED, SEED, path, plot, save
from analysis.study_exposure import CACHE, STATE, history, rebuild

HISTORY = STATE / "study_history.parquet"

CORE = ["城市", "游戏", "轨交"]
MEASURES = ["total", "weighted", "local_x", "strict_x", "high_x", "trim_x"]
CUTOFF = pd.Timestamp("2025-07-01")


def prepare(db):
    db.read_parquet(str(CACHE)).create_view("evidence")
    db.execute("""
    create temp table denom as select date dt,max(video_exposure) v,
      max(comment_exposure+danmaku_exposure) replies, sum(intensity) site,
      count(*) filter(intensity>0) active from culture_daily group by date;
    create temp table net as
    select tier,c,id,any_value(domain) sector,any_value(layer) layer,
      arg_max(activity,(support,activity)) need,
      max(strength) weight,bool_or(direct_edge) direct,bool_or(transfer) via
    from endpoints join (select phenomenon_id c,source_id s,target_id dest,strength from culture_economic_links)
       using(c,s,dest) where level='specific' group by tier,c,id;
    create temp table context as
    select tier,c,id,dt,count(distinct origin) n,
      count(distinct origin) filter(channel='video') videos,
      count(distinct origin) filter(channel!='video') interactions,
      bool_or(campaign) marketing,bool_or(explicit) literal
    from evidence group by all;
    create temp table signals as
    select x.*,ln(1+1e6*videos/v)+0.6*ln(1+1e6*interactions/nullif(replies,0)) intensity
      from context x join denom using(dt);
    create temp table units as select id,dt,stop,source,raw_id,obj,freq,metric,unit,quality,category,value,
        case when source='baiduqianxi' and category='城市' then '城市'
             when source='qimai_cn_iphone' then '游戏'
             when source='metrowatch' then '轨交' end field
      from y where freq='daily' and dt=stop and field is not null and id in (select id from net);
    """)
    # Frequency and source remain separate. Sum only observed occurrences inside each real period.
    db.execute("""create temp table periods as
      select n.tier,n.sector,n.layer,y.id,y.obj,source,metric,unit,quality,freq,y.dt,y.stop,value,
             count(distinct n.c) relations,count(distinct x.c) contextual,
             count(distinct x.dt) active_days,count(distinct(x.dt,x.origin)) filter(x.c is not null) uses
      from (select distinct tier,sector,layer,id,c from net) n join y using(id)
      left join evidence x on x.c=n.c and x.tier=n.tier and x.id=y.id and x.dt between y.dt and y.stop
      group by all""")
    # Unique source per object/day even when a single work carries several phenomena.
    db.execute(
        """create temp table exposures as
      with ranked as (select c,id,count(distinct origin) hits from evidence where tier='完整'
          group by c,id qualify row_number() over(partition by id order by hits desc,c)=1),
      counts as (select e.id,e.dt,
      count(distinct origin) filter(channel='video') v1,count(distinct origin) filter(channel!='video') r1,
      count(distinct origin) filter(channel='video' and explicit and not campaign) v2,
      count(distinct origin) filter(channel!='video' and explicit and not campaign) r2,
      count(distinct origin) filter(channel='video' and tier='高置信') v3,
      count(distinct origin) filter(channel!='video' and tier='高置信') r3,
      count(distinct origin) filter(channel='video' and h.c is null) v4,
      count(distinct origin) filter(channel!='video' and h.c is null) r4,
      count(distinct e.c) breadth,count(distinct origin) filter(campaign) promo
      from evidence e left join ranked h on e.c=h.c and h.id=e.id group by all)
      select id,dt,breadth,promo,"""
        + ",".join(
            f"ln(1+1e6*v{k}/v)+.6*ln(1+1e6*r{k}/nullif(replies,0)) {key}"
            for k, key in enumerate(MEASURES[2:], 1)
        )
        + """ from counts join denom using(dt)"""
    )
    daily = db.sql("""with static as (select id,date dt,sum(intensity) total,
         sum(weight*intensity) weighted from net join culture_daily on c=phenomenon_id
         where tier='完整' and intensity>0 and id in (select distinct id from units)
         group by all)
      select field,u.id,u.obj,dt,value,source,unit,site,active,ln(v) volume,
             coalesce(total,0) total,coalesce(weighted,0) weighted,coalesce(local_x,0) local_x,
             coalesce(strict_x,0) strict_x,coalesce(high_x,0) high_x,coalesce(trim_x,0) trim_x,
             coalesce(breadth,0) breadth,coalesce(promo,0) promo
      from units u join denom using(dt) left join static using(id,dt) left join exposures using(id,dt)
      order by field,id,dt""").df()
    assert not daily.duplicated(["field", "id", "dt"]).any()
    return daily


def coverage(db):
    flow = db.sql("""select tier,sector,layer,source,metric,freq,unit,quality,
      count(distinct id) objects,count(*) periods,count(*) filter(uses>0) positive,
      count(distinct id) filter(uses>0) linked,min(dt) first_obs,max(stop) last_obs
      from periods group by all order by all""").df()
    save("00_04", flow)
    peaks = db.sql("""with a as (select tier,c,id,count(*) nd,sum(n) origins,
        first(dt order by intensity desc,dt) local_peak,
        count(*) filter(marketing) campaigns from signals group by all),
      b as (select distinct tier,c,id,sector from net semi join y using(id)),
      aligned as (select distinct tier,c,id from signals x semi join y
        on x.id=y.id and x.dt between y.dt and y.stop)
      select tier,sector,count(*) pairs,count(aligned.c) aligned_pairs,
         count(*) filter(nd>=5) recurring,count(*) filter(abs(local_peak-peak)<=14) near_peak,
         median(abs(local_peak-peak)) distance_days,median(nd) active_days,sum(campaigns) campaigns
         from b join cat using(c) join a using(tier,c,id) left join aligned using(tier,c,id)
         group by all order by all""").df()
    print(save("00_05", peaks).to_string(index=False))
    # Keep all usable short-frequency contextual cases. Economic measures never determine inclusion.
    save(
        "03_06",
        db.sql("""select * from periods where tier='完整' and uses>0
       and (sector in ('products','events','movies') or (sector='games' and freq in ('weekly','monthly'))
       or source in ('hainan_tourism_city_monthly','metro_official'))
       order by sector,source,id,metric,dt""").df(),
    )
    low = db.sql("""with changes as (select *,lag(stop) over w prev,lag(value) over w y0,
      lag(uses) over w x0 from periods where tier='完整' and freq in ('weekly','monthly','quarterly')
      window w as (partition by id,source,metric,freq order by dt))
      select sector,layer,source,metric,unit,freq,count(*) transitions,count(distinct id) objects,
      count(*) filter(uses>x0) increases,median(value-y0) filter(uses>x0) median_gain,
      median(value-y0) filter(uses<=x0) median_other,
      corr(ln(1+uses)-ln(1+x0),ln(1+value)-ln(1+y0)) growth_corr
      from changes where dt=prev+1 and value>=0 and y0>=0 group by all order by all""").df()
    save("04_04", low)


def calendar(dates):
    t = pd.DatetimeIndex(dates)
    days = pd.DatetimeIndex(list(holidays))
    return pd.DataFrame(
        {
            "weekday": t.weekday,
            "month": t.month,
            "year": t.year,
            "sine": np.sin(t.dayofyear * 2 * np.pi / 365.25),
            "cosine": np.cos(t.dayofyear * 2 * np.pi / 365.25),
            "holiday": t.isin(days).astype(int),
            "makeup": t.isin(pd.DatetimeIndex(list(workdays))).astype(int),
            "before": t.isin(days - pd.Timedelta(1, "D")).astype(int),
            "after": t.isin(days + pd.Timedelta(1, "D")).astype(int),
        }
    )


def shifted(d, col, k):
    lag = d.groupby("id", sort=False)[[col, "dt"]].shift(k)
    return lag[col].where((d.dt - lag.dt).dt.days == k)


def economic_features(d, lag):
    x = calendar(d.dt)
    x.index = d.index
    for k in sorted({lag, lag + 1, 7 if lag <= 7 else 14, 14, 28}):
        x[f"lag{k}"] = shifted(d, "value", k)
    for win in (7, 28):
        x[f"avg{win}"] = x[f"lag{lag}"].groupby(d.id).transform(lambda s, win=win: s.rolling(win).mean())
        x.loc[shifted(d, "value", lag + win - 1).isna(), f"avg{win}"] = np.nan
    return x


def tree():
    return HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, learning_rate=0.07, early_stopping=False, random_state=SEED
    )


def anomalies(d):
    pieces = []
    for field, g in d.groupby("field"):
        x = economic_features(g, 2).dropna()
        frame = g.loc[x.index].copy()
        frame["pred"] = np.nan
        frame["seasonal"] = x.lag7
        # Expanding calendar quarters. Labels at least two days old at the first prediction.
        for quarter in sorted(frame.dt.dt.to_period("Q").unique()):
            train = frame.dt < quarter.start_time - pd.Timedelta(1, "D")
            test = frame.dt.dt.to_period("Q") == quarter
            if frame.loc[train, "dt"].nunique() < 45:
                continue
            model = tree().fit(x[train], np.log1p(frame.loc[train, "value"]))
            frame.loc[test, "pred"] = np.expm1(model.predict(x[test])).clip(min=0)
        frame = frame.dropna(subset=["pred"])
        frame["error"] = frame.value - frame.pred
        frame["excess"] = np.log1p(frame.value) - np.log1p(frame.pred)
        frame["growth"] = frame.value / frame.pred.replace(0, np.nan) - 1
        frame["common"] = frame.groupby("dt").excess.transform("median")
        frame["net_error"] = frame.excess - frame.common.where(
            frame.groupby("dt").id.transform("size") >= 4, 0
        )
        pieces.append(frame)
    d = pd.concat(pieces, ignore_index=True)
    d["phase"] = np.where(d.dt < CUTOFF, "发现", "验证")
    # Only preceding forecast errors define an unusually large surprise.
    series = d.groupby("id").excess
    mu = series.transform(lambda x: x.shift().expanding(28).mean())
    sigma = series.transform(lambda x: x.shift().expanding(28).std())
    d["z"] = (d.excess - mu) / sigma.replace(0, np.nan)
    d["up"] = d.z >= 2
    d["down"] = d.z <= -2
    d["start"] = d.up & ~(
        d.groupby("id").up.shift(fill_value=False) & d.groupby("id").dt.diff().dt.days.eq(1)
    )
    return d


def baseline(d):
    out = []
    for keys, h in d.groupby(["field", "phase"]):
        base = h.value - h.seasonal
        out.append(
            {
                "field": keys[0],
                "phase": keys[1],
                "unit": h.unit.iloc[0],
                "objects": h.id.nunique(),
                "start": h.dt.min(),
                "end": h.dt.max(),
                "n": len(h),
                "exposed": h.local_x.gt(0).sum(),
                "mae": h.error.abs().mean(),
                "rmse": np.sqrt((h.error**2).mean()),
                "seasonal": base.abs().mean(),
                "r2_season": 1 - (h.error**2).sum() / (base**2).sum(),
                "evaluated": h.z.count(),
                "up": h.up.sum(),
                "down": h.down.sum(),
                "episodes": h.start.sum(),
                "duration": h.up.sum() / max(h.start.sum(), 1),
                "median_excess": h.loc[h.up, "growth"].median(),
            }
        )
    print(save("03_07", out).to_string(index=False))


def within(x, codes):
    return x - (np.bincount(codes, x) / np.maximum(np.bincount(codes), 1))[codes]


def slope(x, y, codes, month):
    """Within object-month estimate, common calendar months as clusters."""
    a, b = within(x, codes), within(y, codes)
    xx = a @ a
    if xx < 1e-9 or b @ b < 1e-9:
        return {}
    coef = a @ b / xx
    scale = np.sqrt(xx / len(x))
    score = np.bincount(month, weights=a * (b - coef * a))
    usable = (np.bincount(month, weights=a * a) > 1e-10).sum()
    se = (
        np.sqrt(score @ score) / xx * np.sqrt(usable / (usable - 1))
        if usable >= 10 and np.count_nonzero(x) >= 25
        else np.nan
    )
    return {
        "beta": coef * scale,
        "corr": coef * np.sqrt(xx / (b @ b)),
        "se": se * scale,
        "clusters": usable,
        "p": 2 * student.sf(abs(coef) / se, usable - 1) if se else np.nan,
    }


def estimate(h, key="local_x", outcome="net_error"):
    month = h.dt.dt.to_period("M").astype("int64").values
    codes = pd.factorize(h.id.astype("category").cat.codes.values.astype("int64") * 1000 + month)[0]
    return slope(h[key].to_numpy(float), h[outcome].to_numpy(float), codes, month - month.min())


def associations(d):
    d = d.copy()
    d["level"] = np.log1p(d.value)
    d["growth_y"] = d.level - shifted(d, "level", 1)
    d["change_x"] = d.local_x - shifted(d, "local_x", 1)
    d["shock"] = d.local_x - d.groupby("id").local_x.transform(lambda s: s.shift().rolling(28).mean())
    d.loc[shifted(d, "local_x", 28).isna(), "shock"] = np.nan
    rows = []
    for (field, phase), g in d.groupby(["field", "phase"]):
        for x, y in [(k, "net_error") for k in MEASURES] + [
            ("local_x", "level"),
            ("local_x", "excess"),
            ("change_x", "growth_y"),
            ("shock", "net_error"),
        ]:
            h = g.dropna(subset=[x, y])
            rows.append(
                dict(
                    field=field,
                    phase=phase,
                    x=x,
                    y=y,
                    n=len(h),
                    objects=h.id.nunique(),
                    active=h[x].ne(0).sum(),
                    **estimate(h, x, y),
                )
            )
    scores = save("03_08", rows)
    print(scores.query("field!='轨交' and x in ['local_x','total','weighted']").to_string(index=False))
    _, ax = plt.subplots(figsize=(8, 4.8))
    for field, sign, color in [("城市", -0.13, BLUE), ("游戏", 0.13, RED)]:
        sub = scores[
            (scores.field == field)
            & scores.x.isin(MEASURES)
            & scores.phase.eq("验证")
            & scores.y.eq("net_error")
        ]
        ax.errorbar(
            sub.beta.where(sub.se.notna()) * 100,
            np.arange(6) + sign,
            xerr=student.ppf(0.975, sub.clusters - 1) * sub.se * 100,
            fmt="o",
            label=field,
            color=color,
            capsize=3,
        )
    plt.yticks(range(6), ["整体传播", "静态权重", "动态语境", "显式且去营销", "高置信", "去首位现象"])
    ax.axvline(0, color="grey", lw=0.8)
    plot(
        3,
        "不同注意力测度与经济异常的同期关联",
        "2025.07—2026.08 · 百度迁徙 83,430 城市日、七麦 2,497 游戏日 · 月聚类近似95%区间",
        "",
        "每个组内标准差对应的净对数偏差 × 100",
        2,
    )


def dynamics_full(d):
    paths = []
    events = []
    for (field, phase), g in d.groupby(["field", "phase"]):
        for lag in [*range(-14, 15), 28]:
            h = g.assign(response=shifted(g, "net_error", -lag) if lag else g.net_error).dropna(
                subset=["response"]
            )
            paths.append(
                dict(
                    field=field,
                    phase=phase,
                    lag=lag,
                    objects=h.id.nunique(),
                    n=len(h),
                    active=h.local_x.gt(0).sum(),
                    **estimate(h, "local_x", "response"),
                )
            )
        for i, u in g.groupby("id"):
            dates = u.dt.to_numpy()
            x = u.local_x
            base = x.shift().rolling(28)
            spike = (x > base.mean() + 2 * base.std()) & (x > 0)
            last = -100
            for j in np.flatnonzero(spike):
                if (
                    j <= last + 14
                    or j + 7 >= len(u)
                    or (dates[j + 7] - dates[j - 28]) / np.timedelta64(1, "D") != 35
                ):
                    continue
                last = j
                y = u.net_error.iloc[j - 7 : j + 8].values
                events.append(
                    {
                        "field": field,
                        "phase": phase,
                        "id": i,
                        "obj": u.obj.iloc[0],
                        "dt": u.dt.iloc[j],
                        "intensity": x.iloc[j],
                        "lead": y[:7].mean(),
                        "day0": y[7],
                        "post3": y[8:11].mean(),
                        "late": y[11:].mean(),
                        "week": y[8:].mean(),
                        "delta": y[8:].mean() - y[:7].mean(),
                        "raw": u.error.iloc[j],
                        "episode": u.up.iloc[j],
                    }
                )
    curve = pd.DataFrame(paths)
    curve.loc[curve.p.notna(), "q"] = false_discovery_control(curve.p.dropna())
    save("04_05", curve)
    e = pd.DataFrame(events)
    e["round"] = e.groupby(["field", "id"]).cumcount() + 1
    save("04_06", e)
    v = e.groupby(["field", "phase"]).agg(
        events=("dt", "size"),
        objects=("id", "nunique"),
        repeated=("round", lambda z: z.gt(1).sum()),
        lead=("lead", "mean"),
        day0=("day0", "mean"),
        post3=("post3", "mean"),
        late=("late", "mean"),
        median=("delta", "median"),
        positive=("delta", lambda z: z.gt(0).mean()),
        high=("episode", "mean"),
    )
    print(save("04_07", v.reset_index()).to_string(index=False))
    print(curve.query("q<0.05 or lag==0").to_string(index=False))
    plt.figure(figsize=(8, 4.6))
    for (field, phase), g in curve[(curve.lag != 28) & curve.field.ne("轨交")].groupby(["field", "phase"]):
        plt.plot(
            g.lag,
            g["corr"],
            label=field + " · " + phase,
            color=RED if field == "游戏" else BLUE,
            ls="-" if phase == "验证" else "--",
            lw=1.7,
        )
    plt.axhline(0, color="grey", lw=0.8)
    plt.axvline(0, color="grey", lw=0.8)
    plot(
        4,
        "文化语境与经济异常的双向时间关系",
        "2021.01—2026.08 · 百度迁徙与七麦，零期共 205,262 对象日 · 2025年7月分期，逐期分母见表",
        "对象月内相关系数",
        "经济观测相对文化注意力的天数（正值表示文化在先）",
        2,
    )


def heterogeneity_full(db, d):
    # One test per relationship. No concatenation of its economic series across phenomena.
    signals = db.sql("""select s.id,c,s.dt,intensity,need,direct,via,weight,kind,works,life,name
          from signals s join net using(tier,c,id) join cat using(c)
          where tier='完整' and s.id in (select id from units) order by s.id,c,dt""").df()
    outcomes = {i: h.set_index("dt") for i, h in d.groupby("id")}
    results = []
    for (i, c), g in signals.groupby(["id", "c"]):
        if i not in outcomes:
            continue
        y = outcomes[i]
        m = g.iloc[0]
        z = g.set_index("dt").intensity.reindex(y.index, fill_value=0.0)
        r = {
            "field": y.field.iloc[0],
            "obj": y.obj.iloc[0],
            "event": m["name"],
            "c": c,
            "id": i,
            "need": m.need,
            "route": "双入口" if m.direct and m.via else "直接" if m.direct else "传递",
            "kind": m.kind,
            "works": m.works,
            "life": m.life,
            "weight": m.weight,
        }
        for label, index in [("early", y.index < CUTOFF), ("late", y.index >= CUTOFF)]:
            h = y[index]
            a = z[index]
            n = int(a.gt(0).sum())
            r[label + "_days"] = n
            if n >= 5 and len(h) >= 90:
                months = h.index.to_period("M").asi8
                stats = slope(a.values, h.net_error.values, months - months.min(), months - months.min())
                r.update({label + "_" + k: v for k, v in stats.items()})
        if r["early_days"] + r["late_days"]:
            results.append(r)
    pairs = pd.DataFrame(results)
    for phase in ["early", "late"]:
        mask = pairs[phase + "_p"].notna()
        pairs[phase + "_q"] = np.nan
        if not mask.any():
            continue
        pairs.loc[mask, phase + "_q"] = false_discovery_control(pairs.loc[mask, phase + "_p"])
    save("05_03", pairs)
    summary = []
    for field, g in pairs.groupby("field"):
        g = g.assign(
            scale=np.where(g.works >= 1000, "千件以上", "千件以下"),
            strength=np.where(g.weight >= 0.1, "至少一成", "低于一成"),
        )
        for group in ["field", "route", "need", "kind", "life", "scale", "strength"]:
            for label, h in g.groupby(group):
                both = h.dropna(subset=["early_corr", "late_corr"])
                summary.append(
                    {
                        "field": field,
                        "group": group,
                        "label": label,
                        "pairs": len(h),
                        "objects": h.id.nunique(),
                        "events": h.c.nunique(),
                        "early": h.early_corr.count(),
                        "late": h.late_corr.count(),
                        "median": h.late_corr.median() if h.late_corr.count() else np.nan,
                        "both": len(both),
                        "same": (both.early_corr * both.late_corr > 0).sum(),
                        "validated": (
                            (both.early_q < 0.05)
                            & (both.late_q < 0.05)
                            & (both.early_corr * both.late_corr > 0)
                        ).sum(),
                    }
                )
    print(save("05_04", summary).query("group=='field'").to_string(index=False))
    rows = []
    for (field, phase), g in d.groupby(["field", "phase"]):
        for obj, h in g.groupby("obj"):
            rows.append(
                dict(
                    field=field,
                    phase=phase,
                    obj=obj,
                    n=len(h),
                    positive=h.local_x.gt(0).sum(),
                    raw_mae=h.error.abs().mean(),
                    **estimate(h),
                )
            )
    objs = save("05_05", rows)
    print(objs[objs.field == "游戏"].to_string(index=False))
    game = objs[(objs.field == "游戏") & (objs.positive >= 5)].pivot(
        index="obj", columns="phase", values="corr"
    )
    plt.figure(figsize=(8, 4.4))
    for ph, color, off in [("发现", BLUE, -0.14), ("验证", RED, 0.14)]:
        plt.scatter(game[ph], np.arange(len(game)) + off, label=ph, color=color)
    plt.ylim(-0.6, len(game) + 0.4)
    plt.yticks(range(len(game)), game.index)
    plt.axvline(0, color="grey", lw=0.8)
    plot(
        5,
        "不同游戏的关联方向及跨期稳定性",
        "七麦中国大陆 iPhone 收入估算 × B站 · 2021.01—2026.08，6,116 游戏日，仅展示至少5个活跃日的分期",
        "",
        "动态语境与收入净偏差的对象月内相关系数",
        2,
    )


def stress(d):
    # Test the one-day feature against matched calendar rotations and changes of composition.
    robust = []
    dose = []
    for (field, phase), v in d[d.field != "轨交"].groupby(["field", "phase"]):
        v = v.assign(
            next_y=shifted(v, "net_error", -1),
            next_raw=shifted(v, "error", -1),
            next_up=shifted(v, "z", -1),
        ).dropna(subset=["next_y"])
        for label, h in [
            ("全部", v),
            ("去宣传日", v[v.promo == 0]),
            ("去最大对象", v[v.obj != v.local_x.gt(0).groupby(v.obj).sum().idxmax()]),
            ("去头部现象", v),
            ("显式去营销", v),
            ("极值缩尾", v),
        ]:
            key = {"去头部现象": "trim_x", "显式去营销": "strict_x"}.get(label, "local_x")
            month = h.dt.dt.to_period("M").astype("int64").values
            codes = pd.factorize(pd.MultiIndex.from_arrays([h.id, month, h.dt.dt.weekday]))[0]
            x = h[key].values
            y = h.next_y.values
            if label == "极值缩尾":
                y = y.clip(*np.quantile(y, [0.01, 0.99]))
            r = slope(x, y, codes, month - month.min())
            robust.append(
                dict(field=field, phase=phase, condition=label, n=len(h), active=(x > 0).sum(), **r)
            )
        # Fixed bands count distinct attributed phenomena, unaffected by sampling-denominator changes.
        for label, h in v.groupby(
            pd.cut(v.breadth, [-1, 0, 1, 2, np.inf], labels=["无", "一种", "两种", "三种以上"]),
            observed=True,
        ):
            dose.append(
                {
                    "field": field,
                    "phase": phase,
                    "band": label,
                    "n": len(h),
                    "objects": h.id.nunique(),
                    "next_net": h.next_y.mean(),
                    "median": h.next_y.median(),
                    "next_raw": h.next_raw.mean(),
                    "up": h.next_up.dropna().ge(2).mean(),
                }
            )
    print(save("04_08", robust).to_string(index=False))
    print(save("05_06", dose).to_string(index=False))


def paired(data, err, previous):
    a = previous.abs() - err.abs()
    means = a.groupby(data.dt).mean().to_numpy()
    starts = np.random.default_rng(SEED).integers(len(means), size=(1500, (len(means) + 6) // 7, 1))
    idx = ((starts + np.arange(7)) % len(means)).reshape(len(starts), -1)[:, : len(means)]
    lo, hi = np.quantile(means[idx].mean(axis=1), [0.025, 0.975])
    return {"gain": a.mean(), "day_gain": means.mean(), "low": lo, "high": hi}


def scores(data, errors, meta):
    rows = []
    baseline = errors["M0"]
    for name, err in errors.items():
        prev = errors[{"M1": "M0", "M2": "M1", "M3": "M2", "正式回溯": "M3"}.get(name, "M0")]
        info = paired(data, err, prev)
        for group, labels in [
            ("总体", [("合计", data.index)]),
            ("对象", data.groupby("obj").groups.items()),
            ("月份", data.groupby(data.dt.dt.strftime("%Y-%m")).groups.items()),
        ]:
            for label, idx in labels:
                v = err.loc[idx]
                truth = data.value.loc[idx]
                tot = ((truth - truth.mean()) ** 2).sum()
                rows.append(
                    dict(
                        **meta,
                        model=name,
                        group=group,
                        label=label,
                        n=len(v),
                        mae=v.abs().mean(),
                        rmse=np.sqrt((v**2).mean()),
                        r2=1 - (v**2).sum() / tot if tot else np.nan,
                        r2_m0=1 - (v**2).sum() / (baseline.loc[idx] ** 2).sum(),
                        gain0=baseline.loc[idx].abs().mean() - v.abs().mean(),
                        **(
                            info
                            if group == "总体"
                            else {"gain": prev.loc[idx].abs().mean() - v.abs().mean()}
                        ),
                    )
                )
    return rows


def recent(frame, cols, h):
    now = frame[cols].groupby(frame.id).shift(h)
    avg = now.groupby(frame.id).rolling(7).mean().reset_index(level=0, drop=True)
    return pd.concat([now, avg.add_suffix("_week")], axis=1)


def fit_model(x, d, train, test, model):
    estimator = (
        tree() if model == "Boosting" else make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=5000))
    )
    estimator.fit(x.loc[train], np.log1p(d.value.loc[train]))
    return (
        pd.Series(np.expm1(estimator.predict(x.loc[test])).clip(min=0), index=d.index[test])
        - d.value.loc[test]
    )


def retrospective(db, d):
    # Use only object histories observed before the comparison period. The text graph is retrospective.
    rows = []
    placebo = []
    overall = db.sql("""select d.date dt,ln(max(comment_exposure+danmaku_exposure)) interaction_volume,sum(intensity) filter(kind='潮流') trend,
        sum(intensity) filter(kind='热梗') meme from culture_daily d join cat on c=phenomenon_id group by all""").df()
    for field in CORE:
        g = d[d.field == field].merge(overall, on="dt").sort_values(["id", "dt"]).reset_index(drop=True)
        x = economic_features(g, 2)
        ok = x.notna().all(axis=1) & g.dt.ge("2024-01-01")
        known = g[ok & g.dt.lt(CUTOFF - pd.Timedelta(1, "D"))].id.value_counts()
        ok &= g.id.isin(known[known >= 90].index)
        train = ok & g.dt.lt(CUTOFF - pd.Timedelta(1, "D"))
        test = ok & g.dt.ge(CUTOFF)
        print("A", field, train.sum(), test.sum(), flush=True)
        block = recent(g, ["total", "weighted", "local_x", "breadth", "promo"], 0)
        errors = {}
        econ = x.copy()
        for name, cols in [
            ("M0", None),
            ("M1", g[["volume", "interaction_volume"]]),
            ("M2", recent(g, ["trend", "meme", "active"], 0)),
            ("M3", block),
        ]:
            if cols is not None:
                x = pd.concat([x, cols], axis=1)
            errors[name] = fit_model(x, g, train, test, "Boosting")
        errors["纯对象增量"] = fit_model(pd.concat([econ, block], axis=1), g, train, test, "Boosting")
        rows.extend(scores(g[test], errors, {"field": field, "train": train.sum()}))
        # Randomly permute entire network profiles within the same field. Text series do not depend on Y coverage.
        ids = sorted(g.loc[ok, "id"].unique())
        profile = db.sql("""with static as (select id,date dt,sum(intensity) total,sum(weight*intensity) weighted
           from net join culture_daily on c=phenomenon_id where tier='完整' and intensity>0
           and id in (select id from units) group by all)
           select id,dt,total,weighted,local_x,breadth,promo from static full join exposures using(id,dt)
           where id in (select id from units)""").df()
        index = pd.MultiIndex.from_product(
            [ids, pd.date_range("2023-11-01", "2026-08-31")], names=["id", "dt"]
        )
        panel = profile.set_index(["id", "dt"]).reindex(index).fillna(0).reset_index()
        lookup = recent(panel, ["total", "weighted", "local_x", "breadth", "promo"], 0)
        lookup.index = index
        rng = np.random.default_rng(SEED)
        fixed = x.drop(columns=block.columns)
        for rep in range(20):
            perm = ids
            if rep:
                order = rng.permutation(ids)
                mapping = dict(zip(order, np.roll(order, 1)))
                perm = [mapping[k] for k in ids]
            shifted_days = g.dt if rep else g.dt - pd.Timedelta(28, "D")
            match = pd.MultiIndex.from_arrays([g.id.map(dict(zip(ids, perm))), shifted_days])
            fake = lookup.reindex(match).set_axis(g.index)
            assert fake[ok].notna().all().all()
            err = fit_model(pd.concat([fixed, fake], axis=1), g, train, test, "Boosting")
            placebo.append(
                {
                    "field": field,
                    "rep": rep,
                    "mae": err.abs().mean(),
                    "real_gain": err.abs().mean() - errors["M3"].abs().mean(),
                }
            )
    print(save("06_04", rows).query("group=='总体'").to_string(index=False))
    save("06_05", placebo)


def forecasting(db, d):
    graph = pd.read_parquet(HISTORY)
    graph["dt"] = pd.to_datetime(graph.dt)
    pool = db.sql("""select dt,id,obj,value,case when source='baiduqianxi' then '城市' else '游戏' end field
        from y where ((source='baiduqianxi' and category='城市') or (source='qimai_cn_iphone' and freq='daily'))
        and dt between '2024-12-01' and '2026-06-30'""").df()
    pool = pool.merge(graph, on=["obj", "dt"], validate="1:1")
    formal = ["total", "weighted", "local_x", "breadth", "promo"]
    panel = pool.merge(d[["id", "dt", *formal]], how="left", on=["id", "dt"])
    panel[formal] = panel[formal].fillna(0)
    rows = []
    peaks = []
    folds = []
    for field, g in panel.groupby("field"):
        g = g.sort_values(["id", "dt"]).reset_index(drop=True)
        g[["hit", "prob", "shared"]] = np.log1p(g[["hit", "prob", "shared"]].div(g.volume, axis=0) * 1e6)
        g["volume"] = np.log1p(g.volume)
        for horizon in [1, 7]:
            econ = economic_features(g, horizon + 1)
            econ = pd.concat([econ, pd.get_dummies(g[["obj"]], dtype=float)], axis=1)
            ok = econ.notna().all(axis=1) & g.dt.ge("2025-01-01")
            train = ok & g.dt.lt(pd.Timestamp("2026-01-01") - pd.Timedelta(horizon, "D"))
            test = ok & g.dt.ge("2026-01-01")
            assert g.dt[train].max() <= g.dt[test].min() - pd.Timedelta(horizon + 1, "D")
            for model in ["LASSO", "Boosting"]:
                meta = {
                    "field": field,
                    "horizon": horizon,
                    "method": model,
                    "train": train.sum(),
                    "last_label": g.dt[train].max(),
                }
                errors = {}
                x = econ
                for name, cols in [
                    ("M0", []),
                    ("M1", ["volume"]),
                    ("M2", ["hit"]),
                    ("M3", ["prob", "shared"]),
                    ("正式回溯", formal),
                ]:
                    if cols:
                        x = pd.concat([x, recent(g, cols, horizon)], axis=1)
                    for start, end in [("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01")]:
                        past = ok & g.dt.lt(pd.Timestamp(start) - pd.Timedelta(horizon, "D"))
                        val = ok & g.dt.ge(start) & g.dt.lt(end)
                        err = fit_model(x, g, past, val, model)
                        folds.append(
                            {
                                "field": field,
                                "horizon": horizon,
                                "method": model,
                                "model": name,
                                "train": past.sum(),
                                "last_label": g.dt[past].max(),
                                "start": start,
                                "n": val.sum(),
                                "mae": err.abs().mean(),
                                "rmse": np.sqrt((err**2).mean()),
                            }
                        )
                    errors[name] = fit_model(x, g, train, test, model)
                rows.extend(scores(g[test], errors, meta))
                # Ranking target: unusually high demand relative to the known trailing mean.
                ratio = (1 + g.value) / (1 + econ.avg28)
                cutoff = ratio[train].quantile(0.90)
                actual = ratio[test] > cutoff
                for name, err in errors.items():
                    pred = ratio[test] + err / (1 + econ.loc[test, "avg28"])
                    peaks.append(
                        dict(
                            **meta,
                            model=name,
                            cutoff=cutoff,
                            n=test.sum(),
                            positives=actual.sum(),
                            prevalence=actual.mean(),
                            ap=average_precision_score(actual, pred),
                        )
                    )
    save("06_08", peaks)
    save("06_06", folds)
    result = save("06_07", rows)
    v = result[result.group == "总体"].copy()
    print(
        v[["field", "method", "horizon", "model", "n", "mae", "gain", "low", "high"]].to_string(index=False)
    )
    plt.figure(figsize=(8, 4.5))
    for name, color, off, label in [
        ("M3", BLUE, -0.13, "历史表达图相对名称"),
        ("正式回溯", RED, 0.13, "另加冻结网络（回溯）"),
    ]:
        s = v[v.model == name]
        pos = np.arange(len(s)) + off
        ref = v[v.model == "M0"].mae.to_numpy()
        plt.hlines(pos, 100 * s.low / ref, 100 * s.high / ref, color=color)
        plt.scatter(100 * s.day_gain / ref, pos, color=color, label=label)
    plt.axvline(0, lw=0.8, color="grey")
    plt.yticks(range(len(s)), [f"{r.field} {r.horizon}日 {r.method}" for r in s.itertuples()])
    plt.ylim(-0.6, len(s) + 0.8)
    plot(
        6,
        "表达与网络信息能否降低样本外误差？",
        "2026年上半年 · 百度迁徙 30 城与七麦 5 款游戏 · 逐日配对，7日块重抽95%区间",
        "",
        "增量 MAE 改善 / M0 误差（%，正值为改善）",
        2,
    )


def game_controls(d):
    """Compare formal context to simple names on identical observed game dates."""
    from itertools import permutations

    graph = pd.read_parquet(HISTORY)
    graph["dt"] = pd.to_datetime(graph.dt)
    games = d[d.field == "游戏"].drop(columns="volume")
    data = (
        games.assign(next_y=shifted(games, "net_error", -1))
        .merge(graph, on=["obj", "dt"], validate="1:1")
        .dropna(subset=["next_y"])
    )
    data = data[data.dt.between("2025-01-01", "2026-06-29")].copy()
    data["names"] = np.log1p(1e6 * data.hit / data.volume)
    data["campaign"] = np.log1p(data.promo)
    names = sorted(data.obj.unique())
    data = data[data.groupby("dt")["obj"].transform("size") == len(names)].sort_values(["dt", "obj"])
    assert len(names) == 5
    index = np.arange(len(names))
    swaps = [p for p in permutations(index) if np.all(index != p)]
    rows = []
    for period, g in [("共同期", data), *data.groupby(data.dt.dt.year)]:
        month = g.dt.dt.to_period("M").astype("int64").values
        cells = pd.factorize(pd.MultiIndex.from_arrays([g.id, month, g.dt.dt.weekday]))[0]
        y = within(g.next_y.values, cells)
        x = np.column_stack([within(g[c].values, cells) for c in ["local_x", "names", "campaign"]])
        x /= x.std(axis=0)
        for k in range(1, 4):
            fit = sm.OLS(y, x[:, :k]).fit(cov_type="cluster", cov_kwds={"groups": month}, use_t=True)
            # Keep each game's own name and campaign variables fixed, swap only context.
            residual = x[:, 0].reshape(-1, len(names))
            controls = x[:, 1:k]
            fake = np.array(
                [
                    np.linalg.lstsq(np.column_stack((residual[:, p].ravel(), controls)), y, rcond=None)[0][
                        0
                    ]
                    for p in swaps
                ]
            )
            lo, hi = fit.conf_int()[0]
            rows.append(
                {
                    "period": period,
                    "start": g.dt.min(),
                    "end": g.dt.max(),
                    "n": len(g),
                    "objects": len(names),
                    "months": len(np.unique(month)),
                    "spec": ["语境", "加名称", "再加宣传"][k - 1],
                    "beta": fit.params[0],
                    "low": lo,
                    "high": hi,
                    "name_beta": fit.params[1] if k >= 2 else np.nan,
                    "campaign_beta": fit.params[2] if k == 3 else np.nan,
                    "swaps": len(fake),
                    "swap_median": np.median(fake),
                    "swap_max": fake.max(),
                    "higher": (fake >= fit.params[0]).sum(),
                }
            )
    print(save("04_10", rows).to_string(index=False))


def joint_lags(d):
    """Estimate the lag profile jointly, partialling out calendar and local fixed effects."""

    out = []
    for (field, phase), g in d[d.field != "轨交"].groupby(["field", "phase"]):
        cols = {f"L{k}": shifted(g, "local_x", k) if k else g.local_x for k in range(-7, 8)}
        frame = g.assign(**cols).dropna(subset=cols)
        month = frame.dt.dt.to_period("M").astype("int64").values
        cells = pd.factorize(pd.MultiIndex.from_arrays([frame.id, month, frame.dt.dt.weekday]))[0]
        x = np.column_stack([within(frame[col].values, cells) for col in cols])
        y = within(frame.net_error.values, cells)
        fit = sm.OLS(y, x / x.std(axis=0)).fit(cov_type="cluster", cov_kwds={"groups": month}, use_t=True)
        for j, k in enumerate(range(-7, 8)):
            lo, hi = fit.conf_int()[j]
            out.append(
                {
                    "field": field,
                    "phase": phase,
                    "n": len(frame),
                    "lag": k,
                    "beta": fit.params[j],
                    "low": lo,
                    "high": hi,
                    "p": fit.pvalues[j],
                }
            )
    all_lags = pd.DataFrame(out)
    all_lags["q"] = false_discovery_control(all_lags.p)
    print(save("04_09", all_lags).query("lag==1").to_string(index=False))


class Research:
    def __init__(self, db, stages, refresh):
        self.db = db
        if refresh or not CACHE.exists():
            rebuild()
        if stages & {4, 6} and (refresh or not HISTORY.exists() or not path(6, "T06_09.csv").exists()):
            history(db, HISTORY)
        self.daily = prepare(db)
        if stages & {3, 4, 5}:
            self.errors = anomalies(self.daily)

    def run(self, i):
        if i == 0:
            coverage(self.db)
        elif i == 3:
            baseline(self.errors)
            associations(self.errors)
        elif i == 4:
            dynamics_full(self.errors)
            stress(self.errors)
            joint_lags(self.errors)
            game_controls(self.errors)
        elif i == 5:
            from analysis.study_balance import balance
            from analysis.study_demand import demand

            heterogeneity_full(self.db, self.errors)
            balance(self.db, self.errors)
            demand(self.db)
        elif i == 6:
            retrospective(self.db, self.daily)
            forecasting(self.db, self.daily)
