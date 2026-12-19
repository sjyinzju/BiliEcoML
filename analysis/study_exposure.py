"""Reconstruct dated same-source evidence for frozen edges. No outcome input."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from processing import culture_links as cl

STATE = cl.BILI / ".state"
CACHE = STATE / "study_context.parquet"


def evidence(work):
    graph = pl.read_parquet(cl.ROOT / "TrendData/processed/culture_economic_links/links.parquet")
    flags = pl.read_csv(cl.ROOT / "TrendData/outputs/文化经济关联网络.csv", infer_schema_length=None)
    graph = graph.join(
        flags.select("phenomenon_id", "source_id", "target_id", "高置信路径", "同源可达来源数"),
        on=["phenomenon_id", "source_id", "target_id"],
    )
    keep = cl.edge_keys(graph.filter((pl.col("relation") >= 3) & (pl.col("source_id") != "D:游戏图案取材")))
    chunks = []
    for path in sorted(work.glob("*.parquet")):
        raw = pl.read_parquet(
            path, columns=["phenomenon_id", "category", "title", "date", "origin", "channel"]
        )
        hits = cl.read_hits(work, path, raw).select("i", "node", "direct")
        # The terminal and the activity must occur in the same utterance.
        src = hits.filter(~pl.col("node").str.starts_with("eco:")).rename({"node": "src", "direct": "left"})
        u = (
            raw.with_row_index("i")
            .rename({"phenomenon_id": "c"})
            .join(src, on="i")
            .join(keep, on=["c", "src"])
            .join(hits.rename({"node": "dst"}), on=["i", "dst"])
            .filter(pl.col("direct") | pl.col("left") | pl.col("dst").str.starts_with("eco:"))
            .filter(
                ((pl.col("src") != "游戏操作") & (pl.col("dst") != "游戏操作"))
                | pl.col("category").fill_null("").str.contains("游戏|单机|电竞|手机游戏|电子竞技|桌游")
            )
            .select(
                *cl.KEY,
                "origin",
                "date",
                "channel",
                (pl.col("direct") & pl.col("left")).alias("explicit"),
                pl.col("title")
                .fill_null("")
                .str.contains(
                    "卡池|版本|抽卡|复刻|更新|上线|前瞻|新角色|限定|周年|开服|官宣|联动|广告|直播间|促销|折扣|带货"
                )
                .alias("campaign"),
            )
        )
        chunks.append(u)
    all_hits = pl.concat(chunks)
    all_hits.group_by(cl.KEY).agg(pl.col("origin").unique()).write_parquet(work / "hits/support.parquet")
    outputs = []
    for tier, block in [("完整", graph), ("高置信", graph.filter(pl.col("高置信路径") == "是"))]:
        proof = pl.DataFrame(
            [
                (c, s, d, sorted(o))
                for c, s, d, o in cl.supported_origins(block, work)
                if d.startswith("eco:") and len(o) >= 2
            ],
            schema=[*cl.KEY, "origin"],
            orient="row",
        )
        check = block.filter((pl.col("relation") == 4) & (pl.col("source_id") != "D:游戏图案取材"))
        counts = (
            cl.edge_keys(check).with_columns(check["同源可达来源数"]).join(proof, on=cl.KEY, how="left")
        )
        print(
            tier,
            proof.height,
            check.height,
            "same count",
            counts.filter(pl.col("origin").list.len() == pl.col("同源可达来源数")).height,
            flush=True,
        )
        assert proof.height == check.height
        if tier == "完整":
            assert (
                counts.filter(pl.col("origin").list.len() == pl.col("同源可达来源数")).height
                == check.height
            )
        # A source may support two activities. Keep one contribution per carrier and day.
        roots = (
            cl.edge_keys(block.filter(pl.col("relation") == 2))
            .select("c", pl.col("dst").alias("src"))
            .unique()
        )
        out = (
            all_hits.join(proof.explode("origin"), on=[*cl.KEY, "origin"], how="semi")
            .join(roots.with_columns(root=pl.lit(True)), on=["c", "src"], how="left")
            .group_by("c", "dst", "date", "channel", "origin")
            .agg(pl.col("campaign").any(), pl.col("explicit").any(), pl.col("root").fill_null(False).any())
            .with_columns(tier=pl.lit(tier))
        )
        outputs.append(out)
    sparse = (
        pl.concat(outputs)
        .rename({"dst": "id", "date": "dt"})
        .sort(["tier", "c", "id", "dt", "channel", "origin"])
    )
    tmp = CACHE.with_suffix(".tmp")
    sparse.write_parquet(tmp, compression="zstd")
    tmp.replace(CACHE)


def rebuild():
    with TemporaryDirectory(dir=STATE) as tmp:
        work = Path(tmp)
        cl.extract(work)
        economy = pl.read_parquet(cl.EconomicStore().catalog_path)
        cl.scan(work, economy)
        cl.enrich(work, economy)
        cl.refine_hits(work, economy)
        evidence(work)


def history(db, cache):
    """Fit an expression-to-object probability graph before any forecast target."""
    import pandas as pd

    ids = db.sql("""with pool as (select obj,source,count(*) n,avg(value) av from y where
        (source='baiduqianxi' and category='城市' and dt between '2024-01-23' and '2024-06-30')
        or (source='qimai_cn_iphone' and freq='daily' and dt between '2024-07-01' and '2024-11-30')
        group by all)
        select obj,source from pool where (source='baiduqianxi' and n=160)
        or (source='qimai_cn_iphone' and n>=120)
        qualify row_number() over(partition by source order by av desc,obj)<=30 order by obj""").df()
    names = ids.obj.tolist()
    aliases = {n.split("：")[-1]: n for n in names}
    train = []
    games = ids[ids.source == "qimai_cn_iphone"].obj.tolist()
    local = pl.col("category").fill_null("").str.contains("游戏|电子竞技")
    travel = pl.col("category").fill_null("").str.contains("出行|旅游|人文|地理|美食侦探|户外")
    scope = pl.col("obj").is_in(games) == pl.col("game")
    cues = sorted(
        {
            word
            for line in cl.SEEDS.splitlines()
            if line.split()[:1] and line.split()[0] in cl.TRAVEL
            for word in line.split()[1:]
        }
    )
    for m in pd.period_range("2023-01", "2024-11", freq="M"):
        f = (
            pl.scan_parquet(cl.BILI / f"raw/videos/{m}.parquet")
            .select(
                "publish_date",
                "title",
                "tags",
                (
                    local | pl.col("title").str.contains_any([k for k, v in aliases.items() if v in games])
                ).alias("game"),
                (travel | pl.col("title").str.contains_any(cues)).alias("travel"),
            )
            .drop_nulls()
            .with_columns(obj=pl.col("title").str.extract_many(list(aliases)).list.unique())
            .filter((pl.col("obj").list.len() == 1) & (pl.col("game") | pl.col("travel")))
            .unique(["publish_date", "title"], keep="first")
            .select(
                "publish_date",
                "game",
                pl.col("obj").list.first().replace(aliases),
                pl.col("tags").list.unique(),
            )
            .filter(scope)
            .explode("tags")
            .filter(
                pl.col("tags").str.len_chars().is_between(2, 10)
                & ~pl.col("tags").str.contains_any(list(aliases))
                & pl.col("tags").str.contains("[一-龥]")
            )
            .group_by("game", "tags", "obj")
            .agg(pl.len().alias("n"), pl.col("publish_date").n_unique().alias("days"))
            .collect(engine="streaming")
        )
        train.append(f)
    # Empirical-Bayes shrinkage to each destination's training share.
    terms = (
        pl.concat(train)
        .group_by("game", "obj", "tags")
        .agg(pl.col("n", "days").sum(), pl.col("n").max().alias("maxmonth"))
        .with_columns(
            prior=pl.col("n").sum().over("obj") / pl.col("n").sum().over("game"),
            den=pl.col("n").sum().over("game", "tags"),
        )
        .with_columns(prob=(pl.col("n") + 10 * pl.col("prior")) / (pl.col("den") + 10))
        .filter(
            (pl.col("n") >= 10)
            & (pl.col("days") >= 4)
            & (pl.col("prob") > pl.col("prior") + 0.12)
            & (pl.col("maxmonth") >= pl.col("n") * 0.15)
        )
        .sort(["obj", "prob", "n", "tags"], descending=[False, True, True, False])
    )
    from analysis.study import save

    stats = terms.group_by("obj", maintain_order=True).agg(
        pl.len().alias("links"), pl.col("tags").head(5).str.join("、").alias("examples")
    )
    save("06_09", ids.merge(stats.to_pandas(), on="obj", how="left").fillna({"links": 0}))
    pattern = sorted(set(terms["tags"]))
    # Track distinctive expressions even when the title omits the destination.
    chunks = []
    for m in pd.period_range("2024-12", "2026-06", freq="M"):
        f = (
            pl.scan_parquet(cl.BILI / f"raw/videos/{m}.parquet")
            .filter(local | travel)
            .select(pl.col("publish_date").alias("dt"), "title", local.alias("game"))
            .drop_nulls()
            .unique()
            .collect(engine="streaming")
            .with_row_index("i")
        )
        total = f.group_by("dt", "game").len().rename({"len": "volume"})
        direct = (
            f.select(
                "i",
                "dt",
                "game",
                pl.col("title").str.extract_many(list(aliases)).list.unique().alias("obj"),
            )
            .explode("obj")
            .drop_nulls()
            .with_columns(pl.col("obj").replace(aliases), hit=pl.lit(1))
            .filter(scope)
            .drop("game")
        )
        links = (
            f.select(
                "i", "dt", "game", pl.col("title").str.extract_many(pattern).list.unique().alias("tags")
            )
            .explode("tags")
            .drop_nulls()
            .join(terms.select("game", "tags", "obj", "prob"), on=["game", "tags"])
            .group_by("i", "dt", "obj")
            .agg(pl.col("prob").max())
        )
        joined = (
            direct.join(links, on=["i", "dt", "obj"], how="full", coalesce=True)
            .group_by("dt", "obj")
            .agg(
                pl.col("hit").sum(),
                pl.col("prob").sum(),
                (pl.col("prob") * pl.col("hit")).sum().alias("shared"),
            )
        )
        chunks.append(
            total.join(
                pl.DataFrame({"obj": names}).with_columns(game=pl.col("obj").is_in(games)), on="game"
            )
            .join(joined, on=["dt", "obj"], how="left")
            .fill_null(0)
        )
        print(m, flush=True)
    data = pl.concat(chunks).sort("dt", "obj")
    assert data.height == len(pd.date_range("2024-12-01", "2026-06-30")) * len(names)
    tmp = cache.with_suffix(".tmp")
    data.write_parquet(tmp)
    tmp.replace(cache)
