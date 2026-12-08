"""Collapse repeated advertisements while preserving dated BV occurrences."""

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq


TEXT = ("title", "description", "tags", "topic")
HINTS = (
    "商单", "广告", "推广", "优惠", "领券", "报价", "下单", "购买", "券后", "淘宝", "京东", "tmall.com",
    "taobao.com", "jd.com", "新服", "登录", "登陆", "上线", "首充", "开局", "vx", "微信", "QQ", "试戴",
)
PAID_PLACEMENT = (
    r"(?m)^[\s【\[]*(?:品牌商单合作|本视频(?:包含|为)商业推广|"
    r"(?:已获|已获得)品牌授权推广|付费推广|广告投放素材)"
)
RETAIL_OFFER = (
    r"(?:券后(?:到手|仅需|价)[：:\s]*[0-9]|(?:优惠券|折扣码)[：:\s]+[0-9]|"
    r"下单立减[0-9]|购买前.{0,10}领券|(?:点击|扫码)(?:直播间|链接|小店)?(?:领券|领取优惠|下单购买)|"
    r"(?:复制链接|点击链接).{0,16}(?:下单|领取优惠|购买))"
)
STOREFRONT = (
    r"(?i)https?://(?:item\.jd\.com|u\.jd\.com|detail\.tmall\.com|item\.taobao\.com|"
    r"s\.click\.taobao\.com|p\.pinduoduo\.com)/"
)
CONTACT = r"(?i)(?:VX|QQ|微信|薇信|微店)[\s：:+＋]*(?:[a-z][a-z0-9_-]{4,}|[0-9]{6,})"
OFFER_ACTION = r"(?i)(?:下单|领券|优惠券|到手价|批发|工厂直销|询价|报价|接单|定制服务|需[^\n]{0,30}(?:mp3|wav|纯伴奏))"
GAME_OFFER = (
    r"(?:《[^》]{2,28}》.{0,14}(?:新服开启|新服开服)|"
    r"(?:开局|登陆|登录|上线|首充|预约)(?:直接|立刻|就|即)?(?:送|领|赠)"
    r"[0-9０-９一二三四五六七八九十百千万亿]{1,12}(?:连?抽|元宝|钻|代金|灵石|次|联盟)|"
    r"(?:新人|新手)(?:登陆|登录|上线)(?:即|就)?(?:送|领取)好礼)"
)
INDEPENDENT_USE = (
    r"(?:自费(?:购买|入手|购入)|开箱测评|深度测评|用户实测|对比测试|避坑指南|"
    r"(?:没有|并无|无|非)(?:任何|商业)?(?:广告合作|品牌商单|付费推广))"
)


def repeated_ads(path, cfg, protected):
    context = pl.concat_str("title", "description", separator="\n", ignore_nulls=True)
    eligible = pl.scan_parquet(path).filter(
        pl.any_horizontal(pl.col("title", "description").str.contains_any(HINTS, ascii_case_insensitive=True))
    )
    ads = (eligible.with_columns(context.alias("_copy"))
           .filter(~pl.col("_copy").str.contains(INDEPENDENT_USE))
           .with_columns(
               pl.when(pl.col("_copy").str.contains(PAID_PLACEMENT)).then(pl.lit("paid_placement"))
               .when(pl.col("_copy").str.contains(RETAIL_OFFER)
                     | (pl.col("_copy").str.contains(STOREFRONT) & pl.col("_copy").str.contains(OFFER_ACTION)))
               .then(pl.lit("retail_offer"))
               .when(pl.col("_copy").str.contains(CONTACT) & pl.col("_copy").str.contains(OFFER_ACTION))
               .then(pl.lit("sales_contact"))
               .when(pl.col("title").str.contains(GAME_OFFER)).then(pl.lit("game_offer")).alias("ad_type"),
           ).filter(pl.col("ad_type").is_not_null()).drop("_copy").collect(engine="streaming"))
    keys = [*TEXT, "category"]
    daily = [*keys, "publish_date"]
    linked = [bvid for bvid in ads["bvid"] if bvid in protected]
    return (ads.with_columns(pl.len().over(keys).alias("_copies_month"))
            .filter(pl.col("_copies_month") >= pl.when(pl.col("ad_type") == "game_offer")
                    .then(cfg["min_game_copies"]).otherwise(cfg["min_copies"]))
            .with_columns(pl.col("bvid").is_in(linked).alias("_linked"),
                          pl.len().over(daily).alias("occurrences"))
            .filter(pl.col("occurrences") > 1)
            .with_columns(pl.coalesce(
                pl.col("bvid").filter(pl.col("_linked")).min().over(daily), pl.col("bvid").min().over(daily),
            ).alias("representative_bvid"))
            .with_columns((~pl.col("_linked") & (pl.col("bvid") != pl.col("representative_bvid"))).alias("removed")))


def compact_ads(path, output, store, cfg, protected):
    ads = repeated_ads(path, cfg, protected)
    duplicates = ads.filter(pl.col("removed"))
    schema = store.schema("videos")
    ledger = ads.select("bvid", "publish_date", "category", "ad_type", "representative_bvid", "occurrences", "removed")
    removed = duplicates.select(*schema.names(), pl.lit("repeated_ad").alias("reason"))
    if removed.height:
        meta = pq.read_metadata(path)
        (pl.scan_parquet(path).join(removed.select("bvid").lazy(), on="bvid", how="anti", maintain_order="left")
         .sink_parquet(output, compression=store.storage["compression"], compression_level=9,
                       row_group_size=meta.row_group(0).num_rows, engine="streaming"))
        if (pq.read_metadata(output).num_rows != meta.num_rows - removed.height
                or pl.scan_parquet(output).collect_schema() != schema):
            raise ValueError(f"{path.name} 推广归并后的行数或字段与预期不符")
    return ledger, removed


def ad_metrics(metrics, categories, removed, output: Path):
    by_category = removed.group_by("category").agg(
        pl.len().alias("removed_ads"),
        pl.sum_horizontal(pl.col("title", "description").str.len_bytes().cast(pl.UInt64).fill_null(0))
        .sum().alias("_ad_bytes"),
    )
    totals = by_category.select(pl.col("removed_ads", "_ad_bytes").sum()).row(0, named=True)
    metrics["removed_ads"] = totals["removed_ads"]
    metrics["rows_after"] -= totals["removed_ads"]
    metrics["usable_context"] -= totals["removed_ads"]
    metrics["text_bytes_after"] -= totals["_ad_bytes"]
    metrics["bytes_after"] = output.stat().st_size
    return (categories.join(by_category, on="category", how="left", nulls_equal=True, maintain_order="left")
            .with_columns(pl.col("removed_ads").fill_null(0),
                          pl.col("_ad_bytes").cast(categories.schema["text_bytes_after"]).fill_null(0))
            .with_columns(pl.col("rows_after", "usable_context") - pl.col("removed_ads"),
                          pl.col("text_bytes_after") - pl.col("_ad_bytes")).drop("_ad_bytes"))
