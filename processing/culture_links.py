"""Learn culture-conditioned demand edges from attributed works, without outcome variables."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from filelock import FileLock
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from processing.culture_corpus import compact, reply_body, text_expr
from scripts.collect_economic import OUTSIDE_MAINLAND, EconomicStore
from scripts.database import ROOT

BILI = ROOT / "BilibiliData"
OCC = BILI / "processed/culture_occurrences"


def extract(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for path in sorted(OCC.glob("*.parquet")):
        obs = pl.read_parquet(path)
        videos = (
            pl.scan_parquet(BILI / "raw/videos" / path.name)
            .select(
                "bvid",
                "title",
                pl.col("description").str.slice(0, 100).alias("detail"),
                pl.col("tags").list.join(" ").alias("tags"),
            )
            .join(obs.filter(pl.col("channel") == "video").lazy(), on="bvid")
            .collect(engine="streaming")
        )
        replies = (
            pl.scan_parquet(BILI / "raw/interactions" / path.name)
            .select(
                "bvid",
                "date",
                pl.col("content_type").alias("channel"),
                reply_body(pl.col("text"), pl.col("content_type")).alias("title"),
            )
            .join(obs.filter(pl.col("channel") != "video").lazy(), on=["bvid", "date", "channel"])
            .explode("variants")
            .filter(text_expr(pl.col("title")).str.contains(text_expr(pl.col("variants")), literal=True))
            .group_by("phenomenon_id", "origin", "bvid", "date", "channel", "category", "title")
            .agg(pl.col("variants").sort())
            .collect(engine="streaming")
        )
        cols = ["phenomenon_id", "origin", "bvid", "date", "channel", "category", "variants", "title"]
        pl.concat(
            [videos.select(*cols, "detail", "tags"), replies.select(cols)], how="diagonal"
        ).write_parquet(folder / path.name)


# Search seeds describe activities and needs, not culture-to-object assignments.
SEEDS = """
游戏操作 对局 排位 实战 操作 击杀 通关 单排 双排 排位赛 攻略 玩家 开黑 游戏实况 速通 上分 新手 实况 玩法 手游 开局 队友 打野 操作教学 抽卡 天梯 皮肤 连招 实机 跑图 抽到 复活 技能 出装 捏脸 局内 外挂 攻防 闯关 高光 集锦 配队 攻速 团战 射击 对战 吃鸡 关卡 通关 人机 挑战模式 满级 战绩
周边收藏 周边 吃谷 买谷 晒谷 开谷 谷子 拆谷 收谷 吧唧 立牌 痛包 徽章 手办 挂件 盲盒 玩偶 毛绒 手办 盒蛋 棉花娃娃 拆盒 谷美
卡牌收藏 拆卡 开卡 卡包 卡牌 晒卡 卡游 抽实体卡 拆包 卡册 稀有卡 趣影包 彩虹包
专辑收藏 拆专 开专 专辑开箱 专辑拆封 实体专辑 拆专辑 小卡开箱
盲盒抽取 盲盒 盲袋 拆盒 抽盒 隐藏款
手工制作 手作 手工 制作过程 制作教程 材料包 手帐 手账 拼豆 咕卡 扭扭棒 钩针 捏制 滴胶 黏土 粘土 拼装 编织 diy 折纸 剪纸 橡皮章 手搓 热缩片 毛线 手造 捏捏
装饰材料 贴纸 胶带 亮片 奶油胶 装饰件 水钻 卡砖 咕卡套 装饰材料 蝴蝶结
塑形材料 粘土 黏土 软陶 树脂 石塑 超轻土 硅胶
拼豆耗材 拼豆豆子 拼豆材料 拼豆色号 补豆 排豆 烫豆 豆板 豆子 色号
编织材料 毛线 扭扭棒 毛根 绒线 钩针
制作工具 镊子 熨斗 烫板 烫纸 胶枪 模具 针线 热熔胶 刻刀 剪刀 打孔器 钩针
积木拼搭 积木 乐高 拼搭 拼砌
服饰搭配 穿搭 搭配 衣服 同款衣 上身 试穿 外套 裙子 lookbook 服饰 ootd 卫衣 短袖 t恤 秋装 女装 穿什么
美妆造型 妆容 化妆 仿妆 眼妆 口红 眼影 彩妆 美妆 底妆 妆教 妆面 妆造 妆前 变妆 化个妆 淡妆 腮红
彩妆用品 口红 眼影 唇釉 眼线笔 粉底 遮瑕 腮红 美瞳 假睫毛 散粉 化妆品 睫毛膏
角色装扮 cosplay cos服 出cos 出片 还原妆造 假发 coser 扮演 角色扮演
服装道具 cos服 道具制作 假发 道具还原 定做服装 服装制作 演出服 道具服
乐器演奏 钢琴 吉他 古筝 演奏 翻奏 独奏 弹奏 小提琴 二胡 架子鼓 贝斯 弹唱 音乐会演奏 指弹 琴谱 口琴 萨克斯 唢呐
绘画创作 绘画 画画 绘制 绘图 手绘 速写 板绘 画师 临摹 画一 约稿 画笔 摸鱼画
画材使用 马克笔 画笔 彩铅 颜料 绘画工具 丙烯 数位板 水彩笔 油画棒
摄影拍摄 运镜 摄影 拍照 相机 拍摄技巧 拍摄教程 拍出 拍同款 拍法 拍照片 旅拍 自拍
摄影器材 相机 镜头推荐 三脚架 微单 单反 稳定器 无人机 补光灯 胶片机
健身锻炼 健身 减脂 跳操 训练动作 燃脂 跟练 有氧 运动打卡 锻炼 马拉松 跑步 瘦身
运动装备 跑鞋 运动鞋 健身器材 瑜伽垫 哑铃 球鞋 徒步鞋 登山鞋
餐食制作 做法 食谱 教程美食 做饭 复刻美食 自制美食 厨房 菜谱 烘焙 下厨 美食制作 自制甜品 自己做 制作美食 家常菜 下饭菜 做菜 做蛋糕 配方 美食教程 自制饮品
食材使用 食材 原料 材料准备 面粉 蛋挞皮 牛奶 鸡蛋 吐司 面包 蔬菜 三文鱼 黄油 奶油 巧克力 饼干 水果 土豆 淀粉 鸡胸肉 芝士 炼乳
烹饪器具 烤箱 空气炸锅 锅具 电饭煲 打蛋器 不粘锅 破壁机 炒锅 烤盘 电饼铛
饮食体验 试吃 探店 好吃 美食 吃播 品尝 小吃 口感 吃法 测评零食 零食 尝尝 吃一次 吃到了 尝鲜 吃饭
饮品消费 咖啡 奶茶 拿铁 饮品 好喝 试喝 喝一 瑞幸 星巴克 饮料 果茶 冲泡 冰美式
咖啡制作 咖啡液 咖啡豆 自制咖啡 萃取 咖啡机 手冲 在家做咖啡 冰拿铁 特调
城市游览 旅游 旅行 游玩 景区 景点 游客 一日游 citywalk 旅拍 出游 攻略路线 游记 徒步 文旅 打卡地 自驾游 景点打卡 特种兵旅游 旅游攻略 出行攻略 逛街 漫步
异地出行 高铁 机票 火车 跨城 自驾 飞机票 坐飞机 旅游出行 返程 赶车 远征 出发去 飞往 出省 硬座
市内交通 地铁 公交 打车 出租车 轨道交通 骑行 共享单车 巴士
住宿接待 入住 订房 住宿 酒店 民宿 住一晚 青旅 宾馆 客房 过夜 住店
餐饮到店 探店 餐厅 小吃街 排队吃 饭店 餐馆 美食街 打卡美食 夜市 路边摊 下馆子 餐饮 咖啡店
景区参观 景区 景点 游乐园 博物馆 古建 名胜 公园 游览 景点打卡 游客中心 名胜古迹 取景地
赛事观赛 观赛 看球 看比赛 球迷 主场 客场 看台 现场助威 观众席 加油助威 球票 球场现场 现场看球
现场演出 演唱会 音乐节 见面会 现场演出 巡演 音乐会 线下演出
线下展会 漫展 逛展 展会 同人展 展览 动漫展 同人祭 展子 展馆 参展
入场票务 抢票 门票 买票 购票 球票 票价 售票 票根 入场券 开票 一票难求
院线观看 电影院 影院 观影 电影票 看电影 二刷 三刷 包场 看完电影 去看电影 首映礼 点映 观后感 去看哪吒
宠物饲养 养猫 养狗 喂猫 喂狗 养宠 铲屎官 养鱼 喂食 养宠物
宠物食品 猫粮 狗粮 鱼粮 宠物零食 猫条 猫罐头
图书阅读 买书 阅读 读书 看书 书单 实体书 教材 教辅 绘本 练习册 图书 课本
数码外设 键盘 鼠标 手柄 耳机 显卡 显示器 机械键盘 外设
"""
TERMS = {d: set(tokens) for d, *tokens in (line.split() for line in SEEDS.strip().splitlines())}
# Directed activity/function hypotheses. Only joint observations generate candidates.
NEXT = {
    "手工制作": "装饰材料 塑形材料 拼豆耗材 编织材料 制作工具",
    "周边收藏": "卡牌收藏 盲盒抽取",
    "美妆造型": "彩妆用品",
    "角色装扮": "服装道具 美妆造型",
    "绘画创作": "画材使用",
    "摄影拍摄": "摄影器材",
    "健身锻炼": "运动装备",
    "餐食制作": "食材使用 烹饪器具",
    "饮品消费": "咖啡制作",
    "咖啡制作": "食材使用",
    "宠物饲养": "宠物食品",
    "游戏操作": "数码外设",
    "城市游览": "异地出行 市内交通 住宿接待 餐饮到店 景区参观 运动装备",
    "异地出行": "住宿接待",
    "景区参观": "入场票务",
    **{d: "入场票务 异地出行 市内交通 住宿接待 餐饮到店" for d in ("赛事观赛", "现场演出", "线下展会")},
    "院线观看": "入场票务",
}
NEXT["线下展会"] += " 角色装扮 周边收藏"
ALIASES = {
    "Black Myth: Wukong": "黑神话悟空",
    "Counter-Strike 2": "cs2",
    "崩坏：星穹铁道": "星穹铁道 星铁",
    "哪吒之魔童闹海": "哪吒2 哪吒二 魔童闹海",
    "2025 江苏省城市足球联赛": "苏超 苏超联赛 江苏城市足球联赛",
    "Dota 2": "dota2 刀塔2",
    "Terraria": "泰拉瑞亚",
    "Don't Starve Together": "饥荒联机版",
    "Team Fortress 2": "军团要塞2",
    "ELDEN RING": "艾尔登法环 老头环",
    "Stardew Valley": "星露谷物语",
    "PUBG: BATTLEGROUNDS": "绝地求生 pubg",
    "Apex Legends™": "apex英雄",
    "Grand Theft Auto V Legacy": "gta5",
    "The Witcher 3: Wild Hunt": "巫师3",
    "Hollow Knight": "空洞骑士",
    "Sekiro™: Shadows Die Twice - GOTY Edition": "只狼",
    "Wallpaper Engine": "壁纸引擎",
}
PRODUCTS = {
    "卡牌收藏": "卡牌 收藏卡牌/卡片 小马宝莉卡片 宝可梦卡牌",
    "盲盒抽取": "潮流盲盒 库洛米盲盒 前方高能",
    "周边收藏": "动漫徽章 动漫徽章/立牌 靠垫/抱枕 亚克力立牌 游戏/电竞实物周边 原神周边 绝区零周边 手办景品 棉花娃娃·抱枕陪伴 吉伊卡哇",
    "积木拼搭": "积木",
    "服饰搭配": "卫衣 T恤",
    "服装道具": "COSPLAY配件 Cosplay女装",
    "食材使用": "巧克力 包装新鲜蔬菜",
    "饮品消费": "咖啡",
    "饮食体验": "蛋糕 三明治 巧克力 辣条/面筋制品",
    "数码外设": "键盘",
    "宠物食品": "专用鱼粮",
    "图书阅读": "小学教辅",
    "线下展会": "漫展",
}
OBJECT_TERMS = {
    "吉伊卡哇": "chiikawa 乌萨奇",
    "小马宝莉卡片": "小马宝莉",
    "潮流盲盒": "盲盒",
    "动漫徽章": "吧唧",
    "城市轨道交通": "地铁",
    "公共汽电车客运": "公交",
    "住宿": "酒店 民宿 青旅 住宿",
    "包装新鲜蔬菜": "蔬菜",
    "专用鱼粮": "鱼粮",
    "辣条/面筋制品": "辣条",
    "收藏卡牌/卡片": "收藏卡牌",
    "COSPLAY配件": "cos道具",
    "棉花娃娃·抱枕陪伴": "棉花娃娃",
}


def economic_terms(e):
    offers = defaultdict(set)
    for d, names in PRODUCTS.items():
        for name in names.split():
            offers[name].add(d)
    offers.update({"住宿": {"住宿接待"}, "城市轨道交通": {"市内交通"}, "公共汽电车客运": {"市内交通"}})
    for row in e.iter_rows(named=True):
        name, domain, level = (row[k] for k in ("name", "domain", "level"))
        alias = {compact(name), *ALIASES.get(name, "").split(), *OBJECT_TERMS.get(name, "").split()}
        if level == "general" and (domain in ("products", "services") or name == "漫展"):
            sources = offers.get(name)
            if name == "宝可梦卡牌" and row["category"] != "卡牌":
                continue
        elif level != "specific":
            continue
        elif domain == "games":
            if name not in ALIASES and not re.search("[一-鿿]", name) and len(compact(name)) < 7:
                continue
            sources = {"游戏操作"}
        elif domain == "movies":
            sources = {"院线观看"}
        elif domain == "tourism" and row["functions"]:
            sources = {"城市游览", "景区参观"}
        elif domain == "events":
            sources = set()
            for pattern, d in [
                ("展|漫|同人", "线下展会"),
                ("赛|足球|篮球|球联", "赛事观赛"),
                ("音乐|演唱|演出", "现场演出"),
            ]:
                if re.search(pattern, row["category"]):
                    sources.add(d)
            alias.add(compact(re.sub("^20[0-9]{2}年?", "", name)))
        else:
            continue
        if sources:
            yield row["economic_id"], sources, {a for a in alias if len(a) >= 2}


def scan(folder, economy):
    ids = defaultdict(list)
    for d, terms in TERMS.items():
        for t in terms:
            ids[t].append(d)
    for key, _, terms in economic_terms(economy):
        for t in terms:
            ids[t].append(key)
    tags = pl.DataFrame({"term": list(ids), "node": list(ids.values())}).explode("node")
    pattern = list(ids)
    out = folder / "hits"
    out.mkdir(exist_ok=True)
    for path in sorted(folder.glob("*.parquet")):
        f = pl.read_parquet(path).with_row_index("i")
        title = text_expr(pl.col("title"))
        full = pl.concat_str([title, text_expr(pl.col("tags")), text_expr(pl.col("detail"))], separator="|")
        pairs = (
            f.select(
                "i", title.alias("title"), full.str.extract_many(pattern, overlapping=True).alias("term")
            )
            .explode("term")
            .drop_nulls()
            .unique(["i", "term"])
            .join(tags, on="term")
            .with_columns(pl.col("title").str.contains(pl.col("term"), literal=True).alias("direct"))
            .group_by("i", "node")
            .agg(pl.col("direct").max(), pl.len().alias("n"))
        )
        pairs.write_parquet(out / path.name)


def geography(e):
    for key, n in (
        e.filter((pl.col("level") == "specific") & (pl.col("domain") == "services"))
        .select("economic_id", "name")
        .iter_rows()
    ):
        m = re.fullmatch("(.+?)(城市轨道交通|公共汽电车客运)", n)
        if m and m[1] != "全国":
            yield key, m[1], ("地铁|轨道交通" if m[2] == "城市轨道交通" else "公交")


def enrich(folder, economy):
    # Match local service scope and mode jointly, and separate event editions by year.
    locations = pl.DataFrame(list(geography(economy)), schema=["node", "place", "mode"], orient="row")
    years = {
        k: int(n[:4])
        for k, n in economy.filter(
            (pl.col("domain") == "events") & pl.col("name").str.contains("^20[0-9]{2}")
        )
        .select("economic_id", "name")
        .iter_rows()
    }
    for path in sorted(folder.glob("*.parquet")):
        hits = pl.read_parquet(folder / "hits" / path.name)
        raw = pl.read_parquet(path, columns=["title"]).with_row_index("i")
        local = (
            hits.filter(pl.col("node") == "市内交通")
            .select("i")
            .join(raw, on="i")
            .with_columns(text_expr(pl.col("title")).alias("txt"))
            .select(
                "i",
                "txt",
                pl.col("txt").str.extract_many(locations["place"].unique().to_list()).alias("place"),
            )
            .explode("place")
            .join(locations, on="place")
            .filter(pl.col("txt").str.contains(pl.col("mode")))
            .select("i", "node", pl.lit(True).alias("direct"), pl.lit(1, dtype=pl.UInt32).alias("n"))
            .unique()
        )
        hits = pl.concat([hits, local]).filter(
            pl.col("node").replace_strict(years, default=int(path.stem[:4])) == int(path.stem[:4])
        )
        hits.write_parquet(folder / "hits" / path.name)


CATEGORIES = {
    d: pat
    for pat, ds in [
        ("游戏|电竞|电子竞技|桌游|音游", "游戏操作"),
        ("模玩|手工|周边|桌游|粉丝", "盲盒抽取 周边收藏 专辑收藏 卡牌收藏"),
        ("手工|模玩|DIY", "手工制作 装饰材料 塑形材料 拼豆耗材 编织材料 制作工具 积木拼搭"),
        ("美妆|仿妆|穿搭|时尚", "服饰搭配 美妆造型 彩妆用品 角色装扮 服装道具"),
        ("演奏|音乐教学", "乐器演奏"),
        ("绘画|手工", "绘画创作 画材使用"),
        ("摄影|数码|出行|拍摄", "摄影拍摄 摄影器材"),
        ("健身|运动|体育", "健身锻炼 运动装备"),
        ("美食|三农", "餐食制作 食材使用 烹饪器具 饮食体验 饮品消费 咖啡制作 餐饮到店"),
        ("出行|旅游|人文|地理", "城市游览 景区参观 异地出行 市内交通 住宿接待"),
        ("比赛|体育|电竞|足球|篮球|运动", "赛事观赛"),
        ("音乐现场|粉丝", "现场演出"),
        ("仿妆|宅舞|出行|模玩", "线下展会"),
        ("影视|电影", "院线观看"),
        ("喵星人|汪星人|宠", "宠物食品 宠物饲养"),
        ("读书|学习", "图书阅读"),
        ("数码|科技", "数码外设"),
    ]
    for d in ds.split()
}


TRAVEL = ["城市游览", "景区参观", "异地出行", "市内交通", "住宿接待", "餐饮到店"]
ABROAD = OUTSIDE_MAINLAND.pattern.removeprefix("^") + (
    "|马来西亚|吉隆坡|槟城|澳大利亚|悉尼|墨尔本|日本|京都市|北海道|韩国|泰国|越南|菲律宾|印尼|巴厘岛|新西兰"
    "|欧洲|英国|意大利|法国|瑞士|德国|西班牙|土耳其|美国|加拿大|俄罗斯|纽约|迪拜|境外|国外|出境游|出国"
)


def read_hits(folder, path, raw):
    # Keep the phenomenon's original denominator, excluding named overseas travel from domestic activity.
    abroad = raw.select(pl.col("title").str.contains(ABROAD).fill_null(False).alias("abroad")).with_row_index(
        "i"
    )
    return (
        pl.read_parquet(folder / "hits" / path.name)
        .join(abroad, on="i")
        .filter(~pl.col("abroad") | ~pl.col("node").is_in(TRAVEL))
        .drop("abroad")
    )


def aggregate(folder, economy):
    valid = [(a, b) for a, targets in NEXT.items() for b in targets.split()]
    valid += [(d, k) for k, ds, _ in economic_terms(economy) for d in ds]
    valid += [("市内交通", k) for k, _, _ in geography(economy)]
    known = set(valid)
    valid += [
        (d, t) for d in ACTIVITY for t in TERMS if t != d and (t, d) not in known and (d, t) not in known
    ]
    allowed = pl.DataFrame(valid, schema=["src", "dst"], orient="row")
    parts, totals = [], []
    for path in sorted(folder.glob("*.parquet")):
        raw = pl.read_parquet(
            path, columns=["phenomenon_id", "origin", "category", "date", "title", "variants", "channel"]
        )
        base = raw.select(
            pl.col("phenomenon_id").alias("c"),
            "origin",
            pl.col("date").dt.strftime("%Y%m").alias("month"),
            pl.col("category")
            .fill_null("")
            .str.contains("游戏|单机|电竞|手机游戏|电子竞技|桌游")
            .alias("game"),
            pl.col("title")
            .fill_null("")
            .str.contains(
                "测评|实测|自制|实战|教学|攻略|教程|实况|开箱|挑战|体验|打卡|跟练|玩了|第一次|买|制作|出游|试吃|抽卡|开包|穿搭|仿妆|拆卡|复刻|测一测|试玩|分享|收集|入手|上分"
            )
            .alias("action"),
            pl.col("title")
            .fill_null("")
            .str.contains("官方旗舰|直播间|领券|折扣|代练|包邮|广告|促销|橱窗")
            .alias("ad"),
            (pl.col("channel") != "video").alias("reply"),
            text_expr(pl.col("title"))
            .str.contains(text_expr(pl.col("variants").list.first()), literal=True)
            .alias("explicit"),
        ).with_row_index("i")
        totals.append(base.select("c", "origin"))
        hits = read_hits(folder, path, raw)
        root = hits.filter(pl.col("node").is_in(list(TERMS))).rename({"node": "dst"})
        # Join within one utterance, before merging reposts and host interactions.
        joint = (
            root.select("i", pl.col("dst").alias("src"), pl.col("direct").alias("left"))
            .join(hits.rename({"node": "dst"}), on="i")
            .join(allowed, on=["src", "dst"])
            .filter(pl.col("left") | pl.col("direct"))
            .with_columns((pl.col("direct") & pl.col("left")).alias("both"))
            .drop("left")
        )
        selected = pl.concat(
            [root.with_columns(pl.lit("").alias("src"), pl.col("direct").alias("both")), joint],
            how="diagonal",
        ).join(base, on="i")
        selected = selected.filter(
            (pl.col("src") != "游戏操作") & (pl.col("dst") != "游戏操作") | pl.col("game")
        )
        # Category compatibility is a feature; annotations determine how much to trust it.
        category = raw.select(pl.col("category").fill_null("").alias("cat")).with_row_index("i")
        topic = pl.when(pl.col("dst").str.starts_with("eco:")).then("src").otherwise("dst")
        selected = (
            selected.join(category, on="i")
            .with_columns(
                pl.col("cat").str.contains(topic.replace_strict(CATEGORIES, default="a^")).alias("aligned"),
                pl.col("cat")
                .str.contains("鬼畜|配音|影视剪辑|搞笑|翻唱|音乐综合|小剧场|音MAD|影视整活")
                .alias("spoof"),
            )
            .drop("cat")
        )
        parts.append(selected.drop("i").with_columns((pl.col("n") > 1).alias("multi")).drop("n"))
    keys = ["c", "src", "dst"]
    flags = ["aligned", "spoof", "both", "direct", "action", "explicit", "multi", "game", "ad", "reply"]
    t = pl.concat(totals).group_by("c").agg(pl.col("origin").n_unique().alias("total"))
    u = pl.concat(parts).group_by(*keys, "origin").agg(pl.col("month").min(), pl.col(flags).max())
    a = u.group_by(keys).agg(
        pl.len().alias("hits"), pl.col("month").n_unique().alias("months"), pl.col(flags).sum()
    )
    a = a.join(t, on="c")
    a = a.join(
        a.filter(pl.col("src") == "").select("c", pl.col("dst").alias("src"), pl.col("hits").alias("den")),
        on=["c", "src"],
        how="left",
    ).with_columns(pl.coalesce("den", "total").alias("den"))
    main = a.filter(pl.col("src") == "")
    candidates = a.join(
        main.select("c", "dst", pl.col("hits").alias("target_n")), on=["c", "dst"], how="left"
    )
    traditional = pl.DataFrame(sorted(known), schema=["src", "dst"], orient="row").with_columns(
        pl.lit(True).alias("known")
    )
    return (
        candidates.join(traditional, on=["src", "dst"], how="left")
        .filter(
            (pl.col("src") == "")
            | pl.col("known")
            | ((pl.col("both") >= 4) & (pl.col("den") > pl.col("target_n")))
        )
        .drop("target_n", "known")
        .sort(keys)
    )


def prepare(a, c, e):
    names = dict(e.select("economic_id", "name").iter_rows())
    docs = {
        pid: [compact(n), compact(desc), compact(" ".join(kw)), compact(" ".join(ex))]
        for pid, n, desc, kw, ex in c.select(
            "phenomenon_id", "name", "description", "keywords", "examples"
        ).iter_rows()
    }
    targets = {k: sorted(t) for k, t in TERMS.items()}
    existing = set(a["dst"])
    targets.update({k: sorted(ts) for k, _, ts in economic_terms(e) if k in existing})
    targets.update({k: [p] for k, p, _ in geography(e)})
    terms = list(a["dst"].unique().sort())
    queries = [" ".join([names.get(d, d), *targets[d]]) for d in terms]
    tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True)
    x = tf.fit_transform([" ".join(doc[:3]) for doc in docs.values()] + queries)
    idx, col = {v: i for i, v in enumerate(docs)}, {v: i for i, v in enumerate(terms)}
    sim = (x[: len(idx)] @ x[len(idx) :].T).tocsr()
    pop = sum(dict(a.select("c", "total").iter_rows()).values())
    bg = dict(a.filter(pl.col("src") == "").group_by("dst").agg(pl.col("hits").sum()).iter_rows())
    bg.update(
        dict(
            a.filter(pl.col("dst").str.starts_with("eco:"))
            .group_by("dst")
            .agg(pl.col("hits").sum())
            .iter_rows()
        )
    )
    meta = []
    for r in a.iter_rows(named=True):
        key, d, s = r["c"], r["dst"], r["src"]
        n = r["hits"]
        if n < 2:
            continue
        name, desc, kw, ex = docs[key]

        def matches(text, terms=targets[d]):
            return sum(t in text for t in terms)

        z = float(sim[idx[key], col[d]])
        core = matches(name + desc + kw)
        quote = matches(ex)
        rate = n / r["total"]
        lift = rate / (bg[d] / pop)
        rank = (1 + min(3, core) * 2 + min(quote, 3) + 10 * z) * np.log1p(n) * np.sqrt(rate) * np.log1p(lift)
        meta.append(
            dict(
                **r,
                rank=rank,
                rate=rate,
                strength=n / r["den"],
                lift=lift,
                sim=z,
                label=names.get(d, d),
                core=core,
                quote=quote,
                head=matches(name),
                detail=matches(desc),
                anchor=matches(kw),
                length=len(names.get(d, d)),
                kind=4 if d in names else (3 if s else 2),
            )
        )
    return (
        pl.DataFrame(meta)
        .join(c.select(pl.col("phenomenon_id").alias("c"), "name"), on="c")
        .sort(["rank", "c", "src", "dst"], descending=[True, False, False, False])
    )


# Separate literal participation from borrowed words and catchphrases.
ACTIVITY = {
    "游戏操作": "走位|战绩|实况|操作|组队|上分|策略|玩法|打野|技能|打法|比赛|通关|赛季|等级|阵容|挑战|躲金币|关卡|地图|玩家|闯关|捏脸|对战|速通|高难|拉力赛",
    "美妆造型": "造型|化妆|妆|脸型|眼线|腮红|口红|五官",
    "服饰搭配": "服装|造型|穿搭|配饰|颜色搭配|搭配效果",
    "角色装扮": "仿妆|服装|假发|漫展|角色扮演|出片|扮演|cosplay",
    "周边收藏": "收集|展示|拆盒|开箱|收藏|周边|盲盒|玩偶|抢购|摆件|手办|徽章|挂件|谷子|玩具|专辑",
    "卡牌收藏": "卡牌|拆卡|卡包|集卡|收藏卡|晒卡|角色卡|卡游",
    "盲盒抽取": "开箱|玩具|抽盒|拆盒|开盲盒|盲袋|抢购|联名",
    "手工制作": "制作|手工|手作|定制|编织|装饰|摆件|动手|拼装|自制|游戏道具|折纸|图纸|模型|创意|改装",
    "餐食制作": "厨房|食材|配方|饼|蛋挞|做饭|做法|摆盘|甜品|制作过程|菜品|食谱|烹饪|蔬菜|食物|裱花|配料|蛋糕|巧克力|凉皮",
    "饮食体验": "美食|打卡|食物|吃法|吃饭|试吃|零食|小吃|蛋糕|味道|品尝|菜品|口感|入口|口味|食材|烧烤|烹饪|吃播|探店|甜品|复刻",
    "饮品消费": "配方|配料|饮料|饮品|混合|牛奶|打发|冲泡|奶茶|试喝|口感|口味|甜品|咖啡液|冷萃",
    "乐器演奏": "器乐|演奏|乐器|乐谱|旋律|翻奏|指弹|钢琴|弹唱|演绎|制谱|吉他",
    "城市游览": "徒步|出游|行程|行走|打卡|游玩|风景|旅游|旅行|街巷|城市|景区|景点|路线|实景|游客",
    "摄影拍摄": "拍摄|镜头|运镜|相机|拍照|取景|成片|视角|摄影|转场",
    "绘画创作": "绘制|创作|作画|绘画|重画|绘图|画画|手绘|临摹|速写|画师|重绘|绘打卡|改绘|描绘|画法",
    "健身锻炼": "健身|锻炼|跑步|跟练|训练|运动|里程|下蹲|平衡",
    "赛事观赛": "助威|观赛|球迷|足球|主场|客场|赛场|现场看",
    "院线观看": "观影|影院|电影院|看完|看过|二刷|电影票|后遗症",
    "线下展会": "展会|线下|漫展|展览|出展|同人展",
    "餐饮到店": "店铺|小店|门店|探店|逛吃|烧烤|美食|小吃|摊位|街头|餐厅",
}


def domain_features(a, c, e):
    desc = {p: n + " " + d for p, n, d in c.select("phenomenon_id", "name", "description").iter_rows()}
    types = dict(e.select("economic_id", "domain").iter_rows())
    vectors = []
    for r in a.iter_rows(named=True):
        pid, s, d = (r[k] for k in KEY)
        doc = desc[pid]
        role = s or d
        domain = types.get(d)
        overlap = bool(re.search(ACTIVITY.get(role, "a^"), doc))
        year = re.search(r"20\d{2}", r["label"])
        reference = compact(r["label"])
        sequel = bool(re.search(re.escape(reference) + r"\d", compact(doc)))
        vectors.append(
            [
                overlap,
                bool(re.search(ACTIVITY.get(d, "a^"), doc)),
                sequel,
                bool(year),
                bool(domain and (r["head"] or r["detail"] or r["anchor"])),
                r["aligned"] / r["hits"],
                r["spoof"] / r["hits"],
                bool(
                    re.search(
                        "比喻|戏称|拟声|台词|绰号|称呼|唱词|歌词|借用|配音|改词|口号|对话|借指|比作|叫做|喊出|戏仿|配乐|节拍|听成|空耳|笑话|调侃|接话|称作|替换|话术|调侃|外号|虚拟|动画短片|模仿口吻",
                        doc,
                    )
                ),
                bool(
                    re.search(
                        "材料|购买|制作|用品|出行|打卡|开箱|收藏|手作|穿搭|旅游|妆|配方|食材|装饰|试吃|饮料|饮品|游览|复刻|试喝|翻奏|健身|烘焙|凉皮|实物|机位|角色扮演|训练|试用|演奏|拆卡|厨房|搭配|跟练|配饰|消费|现场|原料",
                        doc,
                    )
                ),
                bool(domain in ("movies", "games") and (r["core"] + r["quote"] == 0)),
                bool(domain in ("services", "tourism") and role in ("城市游览", "市内交通", "住宿接待")),
                bool(domain == "products" and role in ("盲盒抽取", "卡牌收藏", "饮品消费", "周边收藏")),
            ]
        )
    return np.asarray(vectors, float)


def economic_context(a, e):
    # Use names in the raw source and historical product attributes separately from the catalogue.
    objects = set(a["dst"])
    native = defaultdict(set)
    for k, parents, raw in e.select("economic_id", "parent_ids", "source_entity_ids").iter_rows():
        for obj in objects.intersection([k, *parents]):
            for rid in raw:
                native[rid].add(obj)
    context = defaultdict(set)
    with EconomicStore().connect(include_auxiliary=True) as db:
        tables = " UNION ALL ".join("SELECT entity_id,name FROM " + d for d in sorted(e["domain"].unique()))
        tables += """ UNION ALL SELECT entity_id,json_extract_string(attributes,'$.provider.title')
                     FROM products_kleardata_metadata"""
        for rid, n in db.execute(
            f"SELECT DISTINCT entity_id,name FROM ({tables}) WHERE name IS NOT NULL"
        ).fetchall():
            for obj in native.get(rid, ()):
                context[obj].add(compact(n))
    return {k: " ".join(sorted(values)) for k, values in context.items()}


KEY = ["c", "src", "dst"]
FAMILY = re.compile(
    "拿铁|咖啡|冰美式|蛋糕|蛋挞|小马宝莉|地铁跑酷|原神|哪吒|飞驰人生|苏超|流浪地球|冰墩墩|王者荣耀|三明治|仿妆|盲盒|鸡蛋|芝士|牛奶|颜料|咕卡|穿搭|奶茶|翻奏|运镜|健身操|翻跳|特种兵旅|迷你厨房|动画片|火影忍者|第五人格|黑神话|蛋仔派对|巧克力|牛肉|谷子|漫展|西瓜|土豆|厨房|葡萄|干饭|美食|摄影|泡沫|罗小黑"
)


def matrix(a, c, e):
    context = dict(c.select("phenomenon_id", "description").iter_rows())
    types = {k: domain for k, domain in e.select("economic_id", "domain").iter_rows()}
    lookup = {(r["c"], r["dst"]): r for r in a.filter(pl.col("src") == "").iter_rows(named=True)}
    raw = economic_context(a, e)
    data = []
    for r in a.iter_rows(named=True):
        pid, s, d = [r[k] for k in KEY]
        info = context[pid]
        src = lookup[pid, s] if s else r
        n = r["hits"]
        fields = [
            r[k]
            for k in (
                "kind",
                "sim",
                "length",
                "head",
                "anchor",
                "detail",
                "quote",
                "core",
                "strength",
                "rate",
                "lift",
                "rank",
                "months",
                "hits",
                "total",
                "den",
            )
        ]
        fields += [r[k] / n for k in ("direct", "both", "explicit", "action", "ad", "reply", "game", "multi")]
        fields += [src[k] for k in ("core", "quote", "rate", "rank", "sim", "lift")]
        fields += [
            bool(re.search(p, info))
            for p in [
                "改词|歌词|谐音|空耳|戏称|称为|比作|口号|对白|台词|语气|配音|调侃|嘲讽|反讽|反串|拟声|广告|调侃|戏仿|代称|接话|笑点|句式|唱词|喊话|填词|配乐|换成|改写|混剪|绰号|外号|念白|吐槽|暗指",
                "晒|展示|分享|制作|复刻|教程|跟练|完成|记录|体验|打卡|试吃|同款|穿搭|自制|演奏|使用|玩家|购买|尝试|还原|比赛|模仿|开箱|实际|旅行|练习|观影|上手|挑战",
                "游戏|对局|挑战|上分|速通|技巧|击杀|打法|通关|操作|玩家|战绩|关卡|队友|排位|开局|技能|打野|组队",
                "材料|工具|教程|方法|做法|贴纸|创作|绘制|试穿|配色|色号|穿搭|发型|服装|牛奶|口味|美食|制作|饮料|食材|饮品|零食|妆|眼影|拆|造型|拉花|口感|甜品|打发|菜谱|配方|装饰|烘焙|美妆|手工|复刻|开箱|还原|旅行|景点|游览|游玩|摄影|拍照|打卡|景区",
            ]
        ]
        fields += [
            types.get(d) == t for t in ["products", "games", "movies", "tourism", "events", "services"]
        ]
        if s:
            dest = lookup[pid, d] if d in TERMS else r
            fields.extend([dest["core"], dest["quote"], dest["sim"], dest["rate"], n / dest["hits"]])
        else:
            fields.extend([0] * 5)
        fields.append(not s or d not in TERMS or d in NEXT.get(s, "").split())
        titles = raw.get(d, "")
        fields.extend([compact(r["label"]) in titles, any(t in titles for t in TERMS.get(s, ()))])
        fields += [(s or d) == v for v in TERMS]
        data.append(fields)
    return np.log1p(np.asarray(data, dtype=float))


def cutoff(kind):
    return 0.72 - 0.07 * (kind == 3) + 0.01 * (kind == 4)


def fit(a, c, e, labels):
    x = np.column_stack([matrix(a, c, e), domain_features(a, c, e)])
    labelled = a.with_row_index("row").join(labels, on=KEY).sort("row")
    if labelled.height != labels.height:
        raise ValueError(labels.join(a, on=KEY, how="anti"))
    y = labelled["y"].to_numpy()
    rows = labelled["row"].to_numpy()
    family = [m[0] if (m := FAMILY.search(n)) else n for n in labelled["name"]]
    pred, simple = np.zeros((len(y), 4)), np.zeros(len(y))

    def forest():
        return RandomForestClassifier(n_estimators=320, min_samples_leaf=1, random_state=73, n_jobs=4)

    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))

    def combine(p, linear, kind):
        membership = 1 - p[:, 0]
        return np.where(kind == 4, membership, 0.7 * membership + 0.3 * linear)

    for tr, te in GroupKFold(5).split(rows, y, family):
        pred[te] = forest().fit(x[rows[tr]], y[tr]).predict_proba(x[rows[te]])
        lr = logistic()
        simple[te] = lr.fit(x[rows[tr]], y[tr] > 0).predict_proba(x[rows[te]])[:, 1]
    model = forest().fit(x[rows], y)
    prob = model.predict_proba(x)
    combined = combine(pred, simple, labelled["kind"].to_numpy())
    score = combine(prob, logistic().fit(x[rows], y > 0).predict_proba(x)[:, 1], a["kind"].to_numpy())
    # The out-of-fold predictions calibrate scores, never overwrite predictions with labels.
    report = {}
    cal = IsotonicRegression(out_of_bounds="clip", y_max=0.995).fit(combined, y > 0)

    for name, scores in [("LR", simple), ("RF", 1 - pred[:, 0]), ("combined", combined)]:
        for k in [0, 2, 3, 4]:
            which = (labelled["kind"].to_numpy() == k) if k else np.ones(len(y), bool)
            metrics = precision_recall_fscore_support(
                y[which] > 0,
                scores[which] >= cutoff(labelled["kind"].to_numpy()[which]),
                average="binary",
                zero_division=0,
            )
            report[name + str(k)] = [
                int(which.sum()),
                int((y[which] > 0).sum()),
                *[round(float(m), 3) for m in metrics[:3]],
            ]
    report["necessary"] = [
        int(((y == 3) & (pred[:, 3] >= 0.8)).sum()),
        int((pred[:, 3] >= 0.8).sum()),
        int((y == 3).sum()),
    ]
    predicted = np.where(pred[:, 3] >= 0.8, 3, 1 + (pred[:, 2] + pred[:, 3] > pred[:, 1]))
    report["dependency_accuracy"] = float((predicted[y > 0] == y[y > 0]).mean())
    check = np.full(a.height, np.nan)
    check[rows] = combined
    return a.with_columns(
        pl.Series("fold_score", check, nan_to_null=True),
        pl.Series("score", score),
        pl.Series("dep", np.where(prob[:, 3] >= 0.8, 3, 1 + (prob[:, 2] + prob[:, 3] > prob[:, 1]))),
        pl.Series("confidence", cal.predict(score)),
    ), report


SCHEMA = {
    "phenomenon_id": pl.String,
    "source_id": pl.String,
    "target_id": pl.String,
    "relation": pl.UInt8,
    "dependency": pl.UInt8,
    "confidence": pl.Float32,
    "strength": pl.Float32,
}


def expressions(folder, catalog, roots):
    # Retain only variants with distinctive demand use, not all aliases.
    aliases = {
        (pid, compact(t))
        for pid, name, kw in catalog.select("phenomenon_id", "name", "keywords").iter_rows()
        if pid in roots
        for t in kw
        if compact(t) != compact(name)
    }
    terms = sorted({t for _, t in aliases})
    parts = []
    for path in sorted(folder.glob("*.parquet")):
        raw = pl.read_parquet(path, columns=["origin", "phenomenon_id", "variants", "title"]).with_row_index(
            "i"
        )
        variants = (
            raw.filter(pl.col("phenomenon_id").is_in(list(roots)))
            .explode("variants")
            .select(
                "i", "origin", pl.col("phenomenon_id").alias("c"), text_expr(pl.col("variants")).alias("term")
            )
        )
        nodes = read_hits(folder, path, raw).filter(pl.col("node").is_in(list(TERMS)) & pl.col("direct"))
        # Some occurrences retain only the shortest matching form.
        full = (
            raw.filter(pl.col("phenomenon_id").is_in(list(roots)))
            .select(
                "i",
                "origin",
                pl.col("phenomenon_id").alias("c"),
                text_expr(pl.col("title")).str.extract_many(terms, overlapping=True).alias("term"),
            )
            .explode("term")
            .drop_nulls()
        )
        variants = pl.concat([variants, full]).unique(["i", "term"])
        parts.append(variants.join(nodes.select("i", "node"), on="i", how="left").drop("i"))
    work = pl.concat(parts)
    sizes = {(k, t): v for k, t, v in work.group_by("c", "term").agg(pl.col("origin").n_unique()).iter_rows()}
    recorded = set()
    for pid, t, d, h in (
        work.drop_nulls().group_by("c", "term", "node").agg(pl.col("origin").n_unique()).iter_rows()
    ):
        n = sizes[pid, t]
        if (
            (pid, t) not in aliases
            or d not in roots[pid]
            or h < 6
            or t.endswith(("就", "之歌"))
            or t in TERMS[d]
        ):
            continue
        r = roots[pid][d]
        if h / n < max(0.08, 1.6 * r["strength"]) or any(term in t for term in TERMS[d]):
            continue
        if (pid, t) not in recorded:
            recorded.add((pid, t))
            yield (pid, "C:" + pid, "K:" + t, 1, None, 1.0, n / r["total"], n, r["total"], None)
        yield (pid, "K:" + t, "D:" + d, 2, r["dep"], r["confidence"], h / n, h, n, None)


def assemble(scores, catalog, folder):
    roots = defaultdict(dict)
    links = []
    kept = scores.filter(pl.col("score") >= cutoff(pl.col("kind")))
    for pid_block in kept.partition_by("c"):
        pid = pid_block["c"][0]
        rows = pid_block.to_dicts()
        direct = {r["dst"]: r for r in rows if r["kind"] == 2}
        if not direct:
            continue
        reached = set(direct)
        transfers = []
        # A common topic alone cannot identify a downstream object. Require a connected source.
        for r in rows:
            s, d = r["src"], r["dst"]
            if r["kind"] != 3 or (r["hits"] == 2 and r["both"] < 2):
                continue
            if d not in NEXT.get(s, "").split() and (
                d not in direct or s not in direct or r["score"] < 0.8 or d == "餐食制作"
            ):
                continue
            transfers.append(r)
        while True:
            more = {r["dst"] for r in transfers if r["src"] in reached} - reached
            if not more:
                break
            reached.update(more)
        # If the entire target is already accounted for by a preceding activity, store it once.
        covered = {
            r["dst"]
            for r in transfers
            if r["src"] in reached
            and r["dst"] in direct
            and r["hits"] == direct[r["dst"]]["hits"]
            and r["den"] > r["hits"]
        }
        for d, r in direct.items():
            roots[pid][d] = r
            if d not in covered:
                links.append(
                    (
                        pid,
                        "C:" + pid,
                        "D:" + d,
                        2,
                        r["dep"],
                        r["confidence"],
                        r["strength"],
                        r["hits"],
                        r["den"],
                        r["fold_score"],
                    )
                )
        for r in transfers + [t for t in rows if t["kind"] == 4]:
            s, d = r["src"], r["dst"]
            if s not in reached:
                continue
            kind = r["kind"]
            if kind == 4:
                # Membership of one broad class cannot identify an individual product, hotel or edition.
                if d.startswith("eco:movies:") and r["core"] + r["quote"] == 0:
                    continue
                if d.startswith("eco:events:s:") and not (
                    r["core"] or r["quote"] or re.search("20[0-9]{2}", r["label"])
                ):
                    continue
                if (
                    d.startswith("eco:services:g:")
                    and s == "市内交通"
                    and any(t["src"] == s and t["dst"].startswith("eco:services:s:") for t in rows)
                ):
                    continue
                if (
                    d.startswith("eco:products:g:")
                    and r["label"] in ("卡牌", "收藏卡牌/卡片")
                    and any(
                        t["src"] == s
                        and t["label"].endswith(("卡片", "卡牌"))
                        and t["head"] > 0
                        and t["label"] not in ("卡牌", "收藏卡牌/卡片")
                        for t in rows
                    )
                ):
                    continue
            dep = min(2, r["dep"]) if ":g:" in d else r["dep"]
            links.append(
                (
                    pid,
                    "D:" + s,
                    ("E:" if kind == 4 else "D:") + d,
                    kind,
                    dep,
                    r["confidence"],
                    r["strength"],
                    r["hits"],
                    r["den"],
                    r["fold_score"],
                )
            )
    links.extend(expressions(folder, catalog, roots))
    cols = {**SCHEMA, "hits": pl.UInt32, "den": pl.UInt32, "fold_score": pl.Float64}
    return pl.DataFrame(links, schema=cols, orient="row").sort("phenomenon_id", "source_id", "target_id")


def reachable_edges(graph):
    reached = set()
    for block in graph.partition_by("phenomenon_id"):
        pid = block["phenomenon_id"][0]
        visited = {"C:" + pid}
        edges = block.select("source_id", "target_id").rows()
        while more := {t for s, t in edges if s in visited} - visited:
            visited.update(more)
        reached.update((pid, s, t) for s, t in edges if s in visited)
    return reached


def audit(graph, c, e):
    known = set(c["phenomenon_id"])
    economic = dict(e.select("economic_id", "domain").iter_rows())
    if graph.is_empty() or len(reachable_edges(graph)) != graph.height:
        raise ValueError("空图、不可达或重复边")
    for pid, s, t, k, dep, confidence, strength in graph.iter_rows():
        if not (
            pid in known
            and 0 < strength <= 1
            and 0 < confidence <= 1
            and ((dep is None and k == 1) or (dep in [1, 2, 3] and k > 1))
            and (s[0] + t[0] in {1: ["CK"], 2: ["CD", "KD"], 3: ["DD"], 4: ["DE"]}[k])
            and (k != 4 or t[2:] in economic)
        ):
            raise ValueError((pid, s, t))
    ends = graph.filter(pl.col("relation") == 4)
    print(
        "边数",
        graph.group_by("relation").len().sort("relation").rows(),
        "现象",
        graph["phenomenon_id"].n_unique(),
        "已连对象的现象",
        ends["phenomenon_id"].n_unique(),
        "对象",
        ends["target_id"].n_unique(),
        "领域",
        Counter(economic[t[2:]] for t in ends["target_id"]),
    )


def export_csv(store, links, path):
    with store.connect() as db:
        names = pl.DataFrame(
            db.execute("""
            SELECT phenomenon_id, source_id, target_id, phenomenon, origin, destination,
                   relationship, dependence, domain, level FROM culture_economic_network
        """).fetchall(),
            schema=[
                "phenomenon_id",
                "source_id",
                "target_id",
                "网络文化现象",
                "起点",
                "终点",
                "关系",
                "依赖",
                "领域",
                "对象层级",
            ],
            orient="row",
        )
    view = links.join(names, on=list(SCHEMA)[:3], validate="1:1").sort(
        "网络文化现象", "relation", "起点", "终点"
    )
    assert view.height == links.height
    stable = reachable_edges(view.filter(pl.col("fold_score") >= cutoff(pl.col("relation"))))
    retained = pl.Series(
        "留出后仍连通",
        [
            ("是" if (pid, src, dst) in stable else "否") if fold is not None else None
            for pid, src, dst, fold in view.select(*list(SCHEMA)[:3], "fold_score").iter_rows()
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    view.select(
        "网络文化现象",
        "起点",
        "终点",
        "关系",
        "依赖",
        pl.col("strength").round(8).alias("关联强度"),
        pl.col("hits").alias("命中来源数"),
        pl.col("den").alias("起点来源数"),
        pl.col("confidence").round(6).alias("关系置信度"),
        pl.when(pl.col("relation") == 1)
        .then(pl.lit("目录归属"))
        .when(pl.col("source_id").str.starts_with("K:"))
        .then(pl.lit("变体细分"))
        .when(pl.col("fold_score").is_not_null())
        .then(pl.lit("训练内"))
        .otherwise(pl.lit("模型外推"))
        .alias("判定来源"),
        retained,
        pl.col("fold_score").round(6).alias("同家族留出原始得分"),
        pl.col("领域").replace(
            {
                "products": "商品",
                "movies": "电影",
                "games": "游戏",
                "services": "服务",
                "tourism": "旅游",
                "events": "赛事活动",
            }
        ),
        pl.col("对象层级").replace({"specific": "具体", "general": "广义"}),
        "phenomenon_id",
        "source_id",
        "target_id",
    ).write_csv(path, include_bom=True)


def build(folder, c, e, store, export=None):
    labels = pl.read_csv(ROOT / "analysis/culture_links_supervision.csv").fill_null("")
    a = prepare(aggregate(folder, e), c, e)
    scores, report = fit(a, c, e, labels)
    print("候选", a.height, "交叉验证", report, flush=True)
    links = assemble(scores, c, folder)
    graph = links.select(*SCHEMA)
    audit(graph, c, e)
    path = store.links_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        graph.write_parquet(staged, compression="zstd")
        staged.replace(path)
    if export:
        export_csv(store, links, export)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="中文查阅表 CSV")
    args = parser.parse_args()
    store = EconomicStore()
    c = pl.read_parquet(BILI / "processed/culture_catalog/*.parquet").sort("name")
    e = pl.read_parquet(store.catalog_path)
    store.state_dir.mkdir(exist_ok=True, parents=True)
    (BILI / ".state").mkdir(exist_ok=True)
    with (
        FileLock(str(store.state_dir / "culture_links.lock")),
        TemporaryDirectory(dir=BILI / ".state") as temp,
    ):
        folder = Path(temp)
        extract(folder)
        scan(folder, e)
        enrich(folder, e)
        build(folder, c, e, store, args.export)
