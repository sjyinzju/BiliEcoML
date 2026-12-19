"""Learn culture-conditioned demand edges from attributed works, without outcome variables."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from filelock import FileLock
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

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
            .join(
                obs.filter(pl.col("channel") != "video").lazy(),
                on=["bvid", "date", "channel"],
            )
            .explode("variants")
            .filter(text_expr(pl.col("title")).str.contains(text_expr(pl.col("variants")), literal=True))
            .group_by(
                "phenomenon_id",
                "origin",
                "bvid",
                "date",
                "channel",
                "category",
                "title",
            )
            .agg(pl.col("variants").sort())
            .collect(engine="streaming")
        )
        cols = [
            "phenomenon_id",
            "origin",
            "bvid",
            "date",
            "channel",
            "category",
            "variants",
            "title",
        ]
        pl.concat(
            [videos.select(*cols, "detail", "tags"), replies.select(cols)],
            how="diagonal",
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
饮食体验 绿豆饼 试吃 探店 好吃 美食 吃播 品尝 小吃 口感 吃法 测评零食 零食 尝尝 吃一次 吃到了 尝鲜 吃饭
饮品消费 豆浆 绿豆浆 豆乳 试饮 豆奶 咖啡 奶茶 拿铁 饮品 好喝 试喝 喝一 瑞幸 星巴克 饮料 果茶 冲泡 冰美式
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
人声录制 翻唱 清唱 录歌 合唱 试唱 弹唱 录音棚 歌曲翻唱 翻唱挑战
配音录制 配音  dubbing 原创配音 配音挑战 中配 日配
手绘动画制作 手书 手绘动画 逐帧动画 手绘帧 逐帧 绘画过程 手描
三维动画制作 mmd blender 三维动画 3d动画 动作配布 模型配布 动作数据 镜头配布
声音合成 人力调教 调教 utau vocaloid 人力音源 ai翻唱 合成歌声 虚拟歌手 鬼畜调教
舞蹈学习 舞蹈教程 分解教学 舞蹈教学 慢速教学 镜面教程 跟跳教学 慢动作分解
舞蹈练习 翻跳 练舞 跟跳 宅舞 舞蹈挑战 直拍练习室 舞蹈练习 舞蹈翻跳 练习室版 学舞 跳舞 跳了 随机舞蹈
音乐学习 乐理 教唱 吉他教学 钢琴教学 弹唱教学 教你弹 弹奏教程 谱子 简谱 五线谱 琴谱
视频剪辑 剪辑 混剪 转场教程 剪映 剪辑教程 剪辑练习 卡点剪辑 amv
音频剪辑 音mad 音频剪辑 音频制作 调音 音声制作 音频工程
影像生成 ai视频 ai生成 ai绘画 文生图 图生视频 ai动画
伴奏使用 伴奏 无人声版 伴奏带 伴奏版
乐谱使用 曲谱 吉他谱 弹唱谱 乐谱 简谱 钢琴谱 五线谱 谱子 琴谱
动作数据使用 动作配布 动作数据 动作捕捉 动捕 镜头配布
模型使用 模型配布 借物表 模型制作 自制模型 模型下载 模型改造
剪辑工具 剪映 剪辑软件 剪辑模板 剪映模板 剪辑工程 达芬奇调色 aftereffects
收纳整理 卡册 收纳盒 卡套 卡砖 整理谷子 展示柜 卡夹 收纳册
便携装饰 挂件 包挂 挂饰 痛包 钥匙扣 挂链 挂在包上
通信配套 手机壳 保护套 手机支架 手机贴膜
数码外设 键盘 鼠标 手柄 耳机 显卡 显示器 机械键盘 外设
"""
TERMS = {d: set(tokens) for d, *tokens in (line.split() for line in SEEDS.strip().splitlines())}
# Directed activity/function hypotheses. Only joint observations generate candidates.
NEXT = {
    "人声录制": "伴奏使用 音频剪辑",
    "手绘动画制作": "绘画创作 画材使用",
    "三维动画制作": "动作数据使用 模型使用",
    "舞蹈练习": "舞蹈学习 角色装扮",
    "音乐学习": "乐谱使用 乐器演奏",
    "视频剪辑": "剪辑工具",
    "声音合成": "音频剪辑",
    "手工制作": "便携装饰 通信配套 装饰材料 塑形材料 拼豆耗材 编织材料 制作工具 游戏图案取材",
    "周边收藏": "收纳整理 便携装饰 卡牌收藏 盲盒抽取",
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


# Product functions are retrieval features. Individual names and SKUs come from the catalogue.
PURPOSE = {
    "卡牌收藏": "卡牌|卡片|卡包|集换|球星卡",
    "盲盒抽取": "盲盒|盲袋|抽盒",
    "周边收藏": "周边|手办|玩偶|徽章|抱枕|动漫|立牌|模型|潮玩|收藏展示|周边陈列|挂件|吧唧|公仔|卡通|棉花娃娃",
    "积木拼搭": "积木|拼插",
    "服饰搭配": "服饰|衣服|日常穿着|卫衣|T恤|半身裙|连衣裙|女装|男装|裤子|休闲鞋|运动鞋",
    "服装道具": "cosplay|假发|道具|演出服",
    "美妆造型": "化妆|粉底|口红|眼影|彩妆|美妆",
    "食材使用": "食材|烹饪备料|巧克力|蔬菜|吐司|面粉|黄油|鸡蛋|奶油|芝士|牛奶",
    "饮品消费": "饮品|饮料|咖啡|奶茶|豆浆|果茶|豆乳|豆奶|茶饮|果汁",
    "饮食体验": "零食|食品|糕点|小吃|饼干|糖果|蛋糕|三明治|巧克力|辣条|坚果|甜品|面包|点心|即食",
    "烹饪器具": "料理机|烤箱|空气炸锅|电饭煲|厨具",
    "数码外设": "键盘|鼠标|手柄|耳机|外设|输入操作",
    "乐器演奏": "琴|乐器|吉他|架子鼓|二胡|古筝|萨克斯|笛子|尤克里里|贝斯",
    "宠物食品": "宠物饲喂|鱼粮|猫粮|狗粮",
    "图书阅读": "教辅|图书|文学|书籍|教材|读物|漫画书",
    "手工制作": "手工|拼豆|贴纸|胶带|黏土|粘土|编织|扭扭棒|奶油胶|diy",
    "画材使用": "画笔|马克笔|画材|颜料|绘画|数位板",
    "摄影器材": "摄像|相机|摄影|三脚架",
    "运动装备": "运动装备|健身器材|跑鞋|运动鞋|球鞋|登山鞋",
    "收纳整理": "收纳|卡册|卡套|展示盒|展示架",
    "便携装饰": "挂件|钥匙扣|包挂|背包|挂饰|挂链|痛包",
    "通信配套": "手机壳|手机保护套|手机配件",
}
# Expand economic uses from activity sections and recurring expressions in independent works.
SECTION = {
    "翻唱": "人声录制",
    "配音": "配音录制",
    "同人·手书": "手绘动画制作",
    "MMD·3D": "三维动画制作",
    "鬼畜调教": "声音合成",
    "人力VOCALOID": "声音合成",
    "VOCALOID·UTAU": "声音合成",
    "AI音乐": "声音合成",
    "舞蹈教程": "舞蹈学习",
    "街舞": "舞蹈练习",
    "宅舞": "舞蹈练习",
    "舞蹈综合": "舞蹈练习",
    "颜值·网红舞": "舞蹈练习",
    "音乐教学": "音乐学习",
    "MAD·AMV": "视频剪辑",
    "音MAD": "音频剪辑",
    "AI影像": "影像生成",
    "演奏": "乐器演奏",
    "绘画": "绘画创作",
    "手工": "手工制作",
    "美食测评": "饮食体验",
    "美食制作": "餐食制作",
    "穿搭": "服饰搭配",
    "美妆护肤": "美妆造型",
    "健身": "健身锻炼",
    "仿妆cos": "角色装扮",
}


def discover(folder):
    # Mine complete action phrases at word boundaries. Require independent cultures, sources and months.
    pattern = r"(?:^|[【\s｜|/·，。！：、#（《\[])((?:[\p{Han}]{2,4}|[a-zA-Z0-9]{2,10})(?:教学|教程|训练|练习|改装|临摹|仿妆|开箱|跟练))(?:$|[】\s｜|/·，。！：、#）》\]])"
    batches = []
    for path in sorted(folder.glob("*.parquet")):
        batch = (
            pl.read_parquet(
                path,
                columns=["title", "phenomenon_id", "origin", "category", "channel"],
            )
            .filter(pl.col("channel") == "video")
            .with_columns(pl.col("title").str.extract(pattern).str.to_lowercase().alias("term"))
            .drop_nulls("term")
            .with_columns(pl.lit(path.stem).alias("m"))
            .drop("title", "channel")
        )
        batches.append(batch)
    rows = pl.concat(batches).filter(
        ~pl.col("term").str.contains("^(保姆级|手把手|附安装|日常|真实|沉浸式|购物|切煤)")
    )
    return (
        rows.group_by("term")
        .agg(
            pl.col("origin").n_unique().alias("n"),
            pl.col("phenomenon_id").n_unique().alias("p"),
            pl.col("m").n_unique().alias("m"),
            pl.col("category").mode().sort().first().alias("sector"),
        )
        .filter((pl.col("n") >= 25) & (pl.col("p") >= 5) & (pl.col("m") >= 4))
        .sort(["n", "term"], descending=[True, False])
    )


DISCOVERED = set()


def expand_terms(folder):
    # Score character phrases by distinct phenomenon support and section specificity.
    sample = []
    for path in sorted(folder.glob("*.parquet")):
        rows = pl.read_parquet(path, columns=["title", "phenomenon_id", "category", "channel", "origin"])
        sample.append(
            rows.filter((pl.col("channel") == "video") & pl.col("category").is_in(list(SECTION)))
            .sort("origin", "phenomenon_id", "title")
            .unique(["origin", "phenomenon_id"], maintain_order=True)
            .group_by("phenomenon_id", "category", maintain_order=True)
            .head(10)
            .select(
                "phenomenon_id",
                pl.col("category").replace(SECTION).alias("role"),
                text_expr(pl.col("title")).alias("text"),
            )
        )
    sample = pl.concat(sample)
    docs = (
        sample.group_by("role", "phenomenon_id")
        .agg(pl.col("text").str.join(" "))
        .sort("role", "phenomenon_id")
    )
    vec = CountVectorizer(analyzer="char", ngram_range=(2, 4), min_df=12, binary=True)
    x = vec.fit_transform(docs["text"])
    names = vec.get_feature_names_out()
    freq = np.asarray(x.sum(axis=0)).ravel()
    occupied = set().union(*TERMS.values())
    for d in sorted(set(docs["role"])):
        counts = np.asarray(x[(docs["role"] == d).to_numpy()].sum(axis=0)).ravel()
        score = counts / (freq + 12)
        learned = set()
        for j in np.argsort(-score, kind="stable"):
            if score[j] < 0.62 or len(learned) >= 24:
                break
            word = str(names[j])
            if word in occupied or not re.fullmatch("[一-鿿]{2,4}", word):
                continue
            # Reject fragments of repeated copy and terms tied to a single shared title.
            if (
                len(
                    {
                        s[:12]
                        for s in sample.filter(
                            (pl.col("role") == d) & pl.col("text").str.contains(word, literal=True)
                        )["text"]
                    }
                )
                < 16
            ):
                continue
            if not any(w in word for w in TERMS[d] | learned):
                learned.add(word)
        TERMS[d].update(learned)
        occupied.update(learned)


def merchandise(e):
    ids = {
        r: k
        for k, rows in e.filter(pl.col("domain") == "products")
        .select("economic_id", "source_entity_ids")
        .iter_rows()
        for r in rows
    }
    with EconomicStore().connect(include_auxiliary=True) as db:
        rows = db.execute("""
            SELECT DISTINCT p.entity_id,p.brand,p.ip_name,json_extract_string(m.attributes,'$.provider.title')
            FROM products p JOIN products_kleardata_metadata m USING (source,frequency,entity_id,date)
            WHERE m.layer='product' ORDER BY ALL""").fetchall()
    return [(ids[r], b or "", ip or "", compact(t)) for r, b, ip, t in rows if t and r in ids]


class IdentityIndex:
    """Retrieve a single identity only when it beats competing catalogue records."""

    def __init__(self, e):
        from ahocorasick_rs import BytesAhoCorasick, MatchKind

        meta = {
            k: (cat or "", *kw, *fn, *needs)
            for k, cat, kw, fn, needs in e.filter(pl.col("domain") == "products")
            .select("economic_id", "category", "keywords", "functions", "demand_types")
            .iter_rows()
        }
        history = merchandise(e)
        self.units = {
            k: self.tokens(compact(n))
            for k, n in e.filter(pl.col("source_entity_ids").list.join("|").str.contains("-product-"))
            .select("economic_id", "name")
            .iter_rows()
        }
        freq = Counter(t for ts in self.units.values() for t in ts)
        self.weight = {t: np.log((len(self.units) + 1) / (1 + n)) for t, n in freq.items()}
        self.keys, ids = np.unique([r[0] for r in history], return_inverse=True)
        self.ids = ids
        texts = [" ".join((title, compact(b), compact(ip), *meta[k])) for k, b, ip, title in history]
        tf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), binary=True, dtype=np.float32)
        x = tf.fit_transform(texts)
        # Score only terms that can occur inside a field, not across boundaries.
        terms = tf.get_feature_names_out()
        anchors = {compact(v) for _, b, ip, _ in history for v in (b, ip) if len(compact(v)) == 2}
        vocab = np.flatnonzero([" " not in t and (len(t) > 2 or t in anchors) for t in terms])
        from sklearn.preprocessing import normalize

        self.items = normalize(x[:, vocab]).T.tocsr()
        self.matcher = BytesAhoCorasick([t.encode() for t in terms[vocab]], matchkind=MatchKind.Standard)
        self.idf = tf.idf_[vocab]

    @staticmethod
    def tokens(text):
        return set(re.findall(r"(?=([一-鿿]{2}))|([a-z]+|\d+[a-z]*)", text))

    def search(self, raw):
        from scipy.sparse import csr_matrix

        from processing.culture_corpus import match_utf8_documents

        texts = raw.select(
            pl.concat_str([text_expr(pl.col(d)) for d in ("title", "tags", "detail")], separator="|")
        ).to_series()
        _, doc, hits = match_utf8_documents(texts, self.matcher, overlapping=True)
        q = csr_matrix(
            (np.ones(len(doc), dtype=np.float32), (doc, hits[:, 0])), shape=(len(raw), len(self.idf))
        )
        q.data[:] = self.idf[q.indices]
        norm = np.sqrt(np.maximum(600, np.asarray(q.multiply(q).sum(axis=1)).ravel()))
        matched = []
        for off in range(0, len(raw), 10000):
            mat = q[off : off + 10000]
            co = (mat @ self.items).tocoo()
            take = co.data >= 0.1 * norm[co.row + off]
            ii = co.row[take] + off
            matched.append(
                pl.DataFrame(
                    {
                        "i": ii.astype("uint32"),
                        "j": self.ids[co.col[take]],
                        "similarity": co.data[take] / norm[ii],
                    }
                )
            )
        rows = (
            pl.concat(matched)
            .group_by("i", "j")
            .agg(pl.col("similarity").max())
            .sort(["i", "similarity", "j"], descending=[False, True, False])
        )
        best = rows.with_columns(
            pl.col("similarity").shift(-1).over("i").fill_null(0.1).alias("runner")
        ).unique("i", maintain_order=True)
        rows = best.with_columns(pl.Series("node", self.keys[best["j"].to_numpy()])).drop("j")

        # IDF-weighted lexical coverage separates item identity from an IP or a long English brand alone.
        def agreement(k, t):
            units = self.units[k]
            shared = units & self.tokens(compact(t))
            if len(shared) < 6:
                return 0.0
            return sum(self.weight[u] for u in sorted(shared)) / sum(self.weight[u] for u in sorted(units))

        rows = rows.filter(
            (pl.col("similarity") >= 0.16) & (pl.col("similarity") - pl.col("runner") > 0.005)
        ).join(raw.select("title").with_row_index("i"), on="i")
        scores = pl.Series(
            "agreement",
            [agreement(k, t) for k, t in rows.select("node", "title").iter_rows()],
            dtype=pl.Float64,
        )
        return (
            rows.with_columns(scores)
            .filter(pl.col("agreement") >= 0.20)
            .select(
                "i", "node", pl.lit(True).alias("direct"), pl.lit(1, dtype=pl.UInt32).alias("n"), "agreement"
            )
        )


def economic_terms(e):
    for row in e.iter_rows(named=True):
        name, domain, level = (row[k] for k in ("name", "domain", "level"))
        alias = {
            compact(name),
            *ALIASES.get(name, "").split(),
            *OBJECT_TERMS.get(name, "").split(),
        }
        cat = row["category"] or ""
        cues = " ".join([name, cat, *row["functions"], *row["demand_types"], *row["keywords"]])
        sources = set()
        if domain == "products":
            sources = {d for d, pat in PURPOSE.items() if re.search(pat, cues, re.IGNORECASE)}
            if not sources:
                sources = {d for d in PURPOSE if set(TERMS[d]) & {compact(word) for word in row["keywords"]}}
            if re.search("手办|周边|卡牌|盲盒|玩偶|专辑|公仔", cues):
                sources.update(d for d in DISCOVERED if d.endswith("开箱") and d[:-2] in cues)
            if level == "specific" and any("-product-" in rid for rid in row["source_entity_ids"]):
                alias.clear()
            elif level == "specific" and any("-brand-" in rid for rid in row["source_entity_ids"]):
                alias = {compact(name + cat)}
        elif domain == "services":
            sources = {
                d
                for pattern, d in [
                    ("住宿|饭店", "住宿接待"),
                    ("交通|客运", "市内交通"),
                    ("餐饮|餐费", "餐饮到店"),
                    ("博物馆|展览", "景区参观"),
                ]
                if re.search(pattern, name)
            }
        elif domain == "games":
            if name not in ALIASES and not re.search("[一-鿿]", name) and len(compact(name)) < 5:
                continue
            sources = {"游戏操作"}
        elif domain == "movies":
            sources = {"院线观看"}
        elif domain == "tourism" and level == "specific":
            sources = {"城市游览", "景区参观"}
        elif domain == "events":
            for pattern, d in [
                ("展|漫|同人|嘉年华", "线下展会"),
                ("赛|足球|篮球|球联", "赛事观赛"),
                ("音乐|演唱|演出", "现场演出"),
            ]:
                if re.search(pattern, cat + name):
                    sources.add(d)
            alias.add(compact(re.sub("^20[0-9]{2}年?", "", name)))
        if domain == "products" and level == "specific" and cat == name and "/" in name:
            alias.update(
                compact(t)
                for t in name.split("/")
                if len(t) >= 2
                and t
                not in (
                    "宠物",
                    "礼物",
                    "商业设备",
                    "动漫",
                    "食品",
                    "配件",
                    "其他",
                    "模型",
                    "饰品",
                    "服装",
                    "服饰",
                    "工具",
                )
            )
        if sources:
            yield (
                row["economic_id"],
                sources,
                {a for a in alias if len(a) >= 2 and not a.isdigit()},
            )


def scan(folder, economy):
    seeds = set().union(*TERMS.values())
    expand_terms(folder)
    induced = {t: d for d, ts in TERMS.items() for t in ts - seeds}
    for term, sector in discover(folder).select("term", "sector").iter_rows():
        if term in seeds or term in TERMS or term in induced:
            continue
        DISCOVERED.add(term)
        TERMS[term] = {term}
        ACTIVITY[term] = term
        CATEGORIES[term] = re.escape(sector)
    index = IdentityIndex(economy)
    ids = defaultdict(list)
    for d, terms in TERMS.items():
        for t in terms:
            ids[t].append(d)
    for key, _, terms in economic_terms(economy):
        for t in terms:
            ids[t].append(key)
    tags = pl.DataFrame({"term": list(ids), "node": [sorted(set(keys)) for keys in ids.values()]}).explode(
        "node"
    )
    pattern = sorted(ids)
    tags = tags.with_columns(
        pl.col("term").replace_strict(induced, default=None, return_dtype=pl.String).alias("section")
    )
    out = folder / "hits"
    out.mkdir(exist_ok=True)
    for path in sorted(folder.glob("*.parquet")):
        f = pl.read_parquet(path).with_row_index("i")
        title = text_expr(pl.col("title"))
        full = pl.concat_str(
            [title, text_expr(pl.col("tags")), text_expr(pl.col("detail"))],
            separator="|",
        )
        pairs = (
            f.select(
                "i",
                pl.col("category").replace_strict(SECTION, default="").alias("sector"),
                title.alias("title"),
                full.str.extract_many(pattern, overlapping=True).alias("term"),
            )
            .explode("term")
            .drop_nulls()
            .unique(["i", "term"])
            .join(tags, on="term")
            .filter(pl.col("section").is_null() | (pl.col("section") == pl.col("sector")))
            .with_columns(pl.col("title").str.contains(pl.col("term"), literal=True).alias("direct"))
            .filter(~pl.col("node").is_in(list(DISCOVERED)) | pl.col("direct"))
            .group_by("i", "node")
            .agg(pl.col("direct").max(), pl.len().alias("n"))
        )
        products = index.search(f)
        pl.concat([pairs, products], how="diagonal").write_parquet(out / path.name)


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
            .select(
                "i",
                "node",
                pl.lit(True).alias("direct"),
                pl.lit(1, dtype=pl.UInt32).alias("n"),
            )
            .unique()
        )
        hits = pl.concat([hits, local], how="diagonal").filter(
            pl.col("node").replace_strict(years, default=int(path.stem[:4])) == int(path.stem[:4])
        )
        hits.write_parquet(folder / "hits" / path.name)


CATEGORIES = {
    d: pat
    for pat, ds in [
        ("游戏|电竞|电子竞技|桌游|音游", "游戏操作"),
        ("模玩|手工|周边|桌游|粉丝", "盲盒抽取 周边收藏 专辑收藏 卡牌收藏"),
        (
            "手工|模玩|DIY",
            "手工制作 装饰材料 塑形材料 拼豆耗材 编织材料 制作工具 积木拼搭",
        ),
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


def refine_hits(folder, e):
    places = dict(e.filter(pl.col("domain") == "tourism").select("economic_id", "name").iter_rows())
    places = {k: re.escape(v.removesuffix("市")) for k, v in places.items() if len(v) > 1}
    # Only a named game in the same craft title can supply a design. No inferred game play.
    ids = {
        key
        for key, n, rids in e.filter(pl.col("domain") == "games")
        .select("economic_id", "name", "source_entity_ids")
        .iter_rows()
        if n in ALIASES or any(t.startswith("games:cn-") for t in rids)
    }
    for path in sorted(folder.glob("*.parquet")):
        fp = folder / "hits" / path.name
        raw = pl.read_parquet(path, columns=["title", "category"]).with_row_index("i")
        hits = pl.read_parquet(fp).filter(pl.col("node") != "游戏图案取材")
        title = pl.col("title").fill_null("")
        node = pl.col("node")
        place = node.replace_strict(places, default=None)
        virtual = title.str.contains(
            "(?i)光遇|原琴|逆水寒弹琴|模拟钢琴|虚拟钢琴|钢琴块|蛋仔派对|明日之后|游戏内|第五人格钢琴|roblox|原神.{0,5}(弹琴|琴谱|风物之诗琴|演奏)"
        )
        artificial = title.str.contains("(?i)ai.{0,12}(唱|歌手)|sovits|rvc翻唱|虚拟歌手|人力翻唱")
        departure = title.str.contains(place + r"(?:市)?(?:出发|启程|飞往|到|前往|至)").fill_null(False)
        collision = ((place == "白山") & title.str.contains("长白山")) | (
            (place == "大理") & title.str.contains("大理石")
        )
        hits = (
            hits.join(raw, on="i")
            .filter(
                ~(
                    (node.is_in(["乐器演奏", "乐谱使用", "音乐学习"]) & virtual)
                    | ((node == "人声录制") & artificial)
                    | departure
                    | collision.fill_null(False)
                )
            )
            .select(hits.columns)
        )
        direct = hits.filter(pl.col("direct"))
        use = (
            direct.filter(pl.col("node").is_in(ids))
            .select("i")
            .unique()
            .join(direct.filter(pl.col("node") == "手工制作"), on="i")
            .join(raw, on="i")
            .filter(
                pl.col("title").str.contains(
                    "拼豆|钩针|粘土|黏土|咕卡|刺绣|扭扭棒|羊毛毡|滴胶|热缩片|折纸|十字绣|拼贴|软陶"
                )
            )
            .select("i", pl.lit("游戏图案取材").alias("node"), "direct", "n")
        )
        pl.concat([hits, use], how="diagonal").write_parquet(fp)
    return ids


def aggregate(folder, economy):
    TERMS["游戏图案取材"] = {"图纸", "图案", "像素画"}
    design = refine_hits(folder, economy)
    valid = [(a, b) for a, targets in NEXT.items() for b in targets.split()]
    valid += [(d, k) for k, ds, _ in economic_terms(economy) for d in ds]
    valid += [("市内交通", k) for k, _, _ in geography(economy)]
    valid.extend(("游戏图案取材", key) for key in design)
    known = set(valid)
    valid += [(d, t) for d in TERMS for t in TERMS if t != d and (t, d) not in known and (d, t) not in known]
    allowed = pl.DataFrame(valid, schema=["src", "dst"], orient="row").unique()
    parts, totals, evidence = [], [], []

    def examples(rows):
        return rows.sort(
            ["agreement", "both", "explicit", "aligned", "action", "ad", "bvid"],
            descending=[True, True, True, True, True, False, False],
            nulls_last=True,
        ).unique(KEY, maintain_order=True)

    # Match the particular activity outside the expression itself. A different
    # demand elsewhere in the title must not count as independent support.
    words = pl.DataFrame(
        [(t, d) for d, ts in TERMS.items() for t in sorted(ts)], schema=["word", "role"], orient="row"
    )
    tokens = sorted(set(words["word"]))
    places = {
        k: re.escape(n.removesuffix("市"))
        for k, n in economy.filter(pl.col("domain") == "tourism").select("economic_id", "name").iter_rows()
        if len(n) > 1
    }
    place = pl.col("dst").replace_strict(places, default=None)
    for path in sorted(folder.glob("*.parquet")):
        raw = pl.read_parquet(
            path,
            columns=[
                "bvid",
                "phenomenon_id",
                "origin",
                "category",
                "date",
                "title",
                "variants",
                "tags",
                "channel",
            ],
        )
        title = text_expr(pl.col("title"))
        # Use the longest actually present variant when several were attributed.
        variants = raw.select(title.alias("txt"), "variants").with_row_index("i").explode("variants")
        matched = (
            variants.with_columns(text_expr(pl.col("variants")).alias("v"))
            .filter((pl.col("v") != "") & pl.col("txt").str.contains(pl.col("v"), literal=True))
            .sort(["i", pl.col("v").str.len_chars(), "v"], descending=[False, True, False])
            .unique("i", maintain_order=True)
            .select("i", "v")
        )
        raw = raw.with_row_index("i").join(matched, on="i", how="left", maintain_order="left").drop("i")
        variant = pl.col("v")
        masked = title.str.split(variant).list.join("|")
        base = raw.select(
            masked.alias("masked"),
            "bvid",
            pl.col("title").str.slice(0, 100).alias("example"),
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
            variant.is_not_null().alias("explicit"),
            text_expr(pl.col("tags")).str.contains(variant, literal=True).fill_null(False).alias("tagged"),
            masked.str.contains(
                "但是|版本|版$|挑战|改成|试着|用.{1,6}(?:弹|唱|画|做|还原)|还原|自制|仿拍|复刻|模仿|同款|配音|仿妆|翻唱|翻弹|翻跳|翻奏|改编|填词|手书|描改|鬼畜|同人|二创|混剪|剪辑|弹奏|演奏|教学|教程|手工|手作|cos|mmd"
            )
            .fill_null(False)
            .alias("remake"),
            (pl.col("title").fill_null("").str.contains("《|「|『|【") & variant.is_not_null()).alias(
                "bracket"
            ),
            (
                pl.col("title")
                .fill_null("")
                .str.contains("[？！?!]|谁懂|居然|竟然|没想到|哈哈|笑死|真的|太.{1,5}了|怎么|啊啊|有点")
                & variant.is_not_null()
            ).alias("reaction"),
            variant.str.len_chars().fill_null(0).alias("width"),
            title.str.len_chars().alias("size"),
            pl.col("title")
            .fill_null("")
            .str.contains(
                "(?i)【|《|翻[唱跳奏]|手[书绘]|描改|二创|同人|配音|手作|演奏|鬼畜|ai翻|mmd|改编|复刻|教程|仿妆|cosplay|自制"
            )
            .alias("format"),
        ).with_row_index("i")
        totals.append(base.select("c", "origin"))
        hits = read_hits(folder, path, raw)
        root = hits.filter(pl.col("node").is_in(list(TERMS))).rename({"node": "dst"})
        # Join within one utterance, before merging reposts and host interactions.
        joint = (
            root.select("i", pl.col("dst").alias("src"), pl.col("direct").alias("left"))
            .join(hits.rename({"node": "dst"}), on="i")
            .join(allowed, on=["src", "dst"])
            .filter(pl.col("left") | pl.col("direct") | pl.col("dst").str.starts_with("eco:"))
            .with_columns((pl.col("direct") & pl.col("left")).alias("both"))
            .drop("left")
        )
        selected = pl.concat(
            [
                root.with_columns(pl.lit("").alias("src"), pl.col("direct").alias("both")),
                joint,
            ],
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
                pl.col("cat")
                .str.contains(
                    topic.replace_strict(
                        {
                            **{
                                d: "|".join(cat for cat, r in SECTION.items() if r == d)
                                for d in SECTION.values()
                            },
                            **CATEGORIES,
                        },
                        default="a^",
                    )
                )
                .alias("aligned"),
                pl.col("cat")
                .str.contains("鬼畜|配音|影视剪辑|搞笑|翻唱|音乐综合|小剧场|音MAD|影视整活")
                .alias("spoof"),
            )
            .drop("cat")
        )
        literal = (
            base.filter(pl.col("explicit"))
            .select("i", pl.col("masked").str.extract_many(tokens, overlapping=True).alias("word"))
            .explode("word")
            .drop_nulls()
            .join(words, on="word")
            .select("i", "role")
            .unique()
            .with_columns(pl.lit(True).alias("independent"))
        )
        selected = (
            selected.with_columns(topic.alias("role"))
            .join(literal, on=["i", "role"], how="left")
            .with_columns(
                (pl.col("independent").fill_null(False) & pl.col("both")).alias("independent"),
                pl.col("example")
                .str.contains(place + "(?:东|西|南|北|中)?(?:大街|路|街道|大道|胡同)")
                .fill_null(False)
                .alias("road"),
                (pl.col("remake") & pl.col("both")).alias("adapted"),
                (pl.col("tagged") & pl.col("aligned")).alias("topic_tag"),
                (pl.col("explicit") & pl.col("aligned") & pl.col("both")).alias("focused"),
                ((pl.col("width") >= 3) & (pl.col("width") * 3 >= pl.col("size"))).alias("central"),
                (pl.col("explicit") & pl.col("format") & pl.col("aligned")).alias("enacted"),
                (pl.col("explicit") & pl.col("both") & (pl.col("width") >= 4)).alias("named"),
            )
            .drop("width", "size", "role", "masked")
        )
        evidence.append(
            examples(
                selected.filter(~pl.col("reply")).select(
                    *KEY,
                    "agreement",
                    "both",
                    "explicit",
                    "aligned",
                    "action",
                    "ad",
                    "bvid",
                    "example",
                )
            )
        )
        parts.append(
            selected.drop("i", "example", "bvid").with_columns((pl.col("n") > 1).alias("multi")).drop("n")
        )
    keys = ["c", "src", "dst"]
    flags = [
        "road",
        "tagged",
        "remake",
        "bracket",
        "reaction",
        "adapted",
        "topic_tag",
        "independent",
        "format",
        "focused",
        "central",
        "enacted",
        "named",
        "aligned",
        "spoof",
        "both",
        "direct",
        "action",
        "explicit",
        "multi",
        "game",
        "ad",
        "reply",
    ]
    examples(pl.concat(evidence)).select(*KEY, "bvid", "example").write_parquet(
        folder / "hits" / "examples.parquet"
    )
    t = pl.concat(totals).group_by("c").agg(pl.col("origin").n_unique().alias("total"))
    u = (
        pl.concat(parts)
        .group_by(*keys, "origin")
        .agg(pl.col("month").min(), pl.col(flags).max(), pl.col("agreement").max())
    )
    u.filter(pl.col("src") != "").group_by(keys).agg(pl.col("origin")).write_parquet(
        folder / "hits" / "support.parquet", compression="zstd"
    )
    a = u.group_by(keys).agg(
        pl.len().alias("hits"),
        pl.col("month").n_unique().alias("months"),
        pl.col(flags).sum(),
        pl.col("agreement").mean().fill_null(0),
    )
    a = a.join(t, on="c")
    a = a.join(
        a.filter(pl.col("src") == "").select("c", pl.col("dst").alias("src"), pl.col("hits").alias("den")),
        on=["c", "src"],
        how="left",
    ).with_columns(pl.coalesce("den", "total").alias("den"))
    main = a.filter(pl.col("src") == "")
    candidates = a.join(
        main.select("c", "dst", pl.col("hits").alias("target_n")),
        on=["c", "dst"],
        how="left",
    )
    traditional = pl.DataFrame(sorted(known), schema=["src", "dst"], orient="row").with_columns(
        pl.lit(True).alias("known")
    )
    return (
        candidates.join(traditional, on=["src", "dst"], how="left")
        .filter(
            (pl.col("src") == "")
            | pl.col("known")
            | ((pl.col("both") >= 3) & (pl.col("den") > pl.col("target_n")))
        )
        .drop("target_n", "known")
        .sort(keys)
    )


def identity_scores(a, e, folder):
    items = a.filter(pl.col("agreement") > 0)
    if not len(items):
        return a
    names = {
        k: compact(name)
        for k, name in e.filter(pl.col("source_entity_ids").list.join("|").str.contains("-product-"))
        .select("economic_id", "name")
        .iter_rows()
    }
    vec = TfidfVectorizer(analyzer=lambda t: sorted(IdentityIndex.tokens(t)), binary=True, dtype=np.float32)
    matrix = vec.fit_transform(names.values())
    idx = {v: j for j, v in enumerate(names)}
    # Comparison with each item's closest alternative measures how much of
    # the distinctive identity is supported, beyond the common series.
    ids = sorted(set(items["dst"]))
    matches = (matrix[[idx[k] for k in ids]] @ matrix.T).toarray()
    rivals = {}
    for k, row in zip(ids, matches):
        row[idx[k]] = 0
        rivals[k] = int(row.argmax())
    saved = []
    for p in sorted(folder.glob("*.parquet")):
        h = pl.read_parquet(folder / "hits" / p.name)
        pair = (
            h.filter(pl.col("agreement").is_not_null())
            .select("i", pl.col("node").alias("dst"))
            .join(h.select("i", pl.col("node").alias("src")), on="i")
        )
        if pair.height:
            raw = (
                pl.read_parquet(p, columns=["title", "origin", "phenomenon_id"])
                .with_row_index("i")
                .rename({"phenomenon_id": "c"})
            )
            saved.append(pair.join(raw, on="i").join(items.select(KEY), on=KEY, how="semi"))
    proof = pl.concat(saved)
    obs = vec.transform([compact(t) for t in proof["title"]])
    main = matrix[[idx[k] for k in proof["dst"]]]
    alt = matrix[[rivals[k] for k in proof["dst"]]]
    overlap = np.asarray(obs.multiply(main).sum(axis=1)).ravel()
    conflict = np.asarray(obs.multiply(alt).sum(axis=1)).ravel()
    advantage = np.maximum(0, overlap - conflict)
    summary = (
        proof.with_columns(pl.Series("cos", overlap), pl.Series("contrast", advantage))
        .group_by(*KEY, "origin")
        .agg(pl.col("cos", "contrast").max())
        .group_by(KEY)
        .agg(pl.col("cos", "contrast").top_k(2).min())
    )
    return (
        a.join(summary, on=KEY, how="left", maintain_order="left")
        .with_columns((pl.col("cos") + 0.3 * pl.col("contrast")).fill_null(0).alias("agreement"))
        .drop("cos", "contrast")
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


ACTIVITY.update(
    {
        "游戏操作": ACTIVITY["游戏操作"]
        + "|游戏|偷袭|分路|打野|敌人|关卡|进球|逃脱|道具|赛道|闯关|打法|技术操作|联机|皮肤|残局|玩家|整场|对局|战斗|组队|角色技能|实况",
        "手绘动画制作": "手书|手绘|画面|描绘|动画|分镜|二创|重画|逐帧|绘制|换角|模版|画出|角色版",
        "舞蹈练习": "舞|翻跳|动作|跟跳|律动|手势|卡点|练习室|双人|扭腰|摇摆|扭动|摇$",
        "人声录制": "唱|歌曲|翻录|嗓音|歌声|歌手|声线|改词|歌迷|合声|接力|演绎|一人多角",
        "三维动画制作": "模型|3D|三维|mmd|虚拟|角色舞|动作数据|动画",
        "配音录制": "配音|换声|模仿|声线|发音",
        "声音合成": "调教|声音|音源|人力|音色|鬼畜|合成|演唱|改编|调音|变声|音节|歌声|曲调",
        "视频剪辑": "混剪|改剪|剪辑|镜头|节奏|剪成|转场|对比|变装|卡点|片段|剪出|衔接|视频模板",
        "摄影拍摄": ACTIVITY["摄影拍摄"] + "|变装|转场|光影|出片|运镜",
        "绘画创作": ACTIVITY["绘画创作"] + "|图案|临摹|形象|绘制|画风|头像|画出|手书|二创|画成",
        "线下展会": ACTIVITY["线下展会"] + "|角色扮演|cos|翻跳|舞蹈|宅舞|逛展",
        "现场演出": "现场|应援|演唱会|舞台|歌迷|巡演|演出",
        "摄影器材": "相机|机位|手机|运镜|拍摄|镜头",
        "图书阅读": "读书|教辅|学习|教材|辅导书|课本|练习册",
        "交通": "旅行|跨城|行程|城市|景点|搭子|高铁|旅游|打卡|出行|攻略|出游|出发|骑行|游客|观赛|观光|比赛|球迷|徒步|景区|线路",
        "餐饮到店": ACTIVITY["餐饮到店"] + "|逛吃|旅游|打卡|出游|咖啡店|探店|就餐|门店|摊位|路边摊|搭子",
        "赛事观赛": ACTIVITY["赛事观赛"] + "|主场|客场|看球|对阵|城市联赛|夺冠",
        "宠物饲养": "喂养|猫咪|养猫|宠物|饲养|养狗|养鱼",
        "饮品消费": ACTIVITY["饮品消费"] + "|咖啡|拿铁|奶茶|豆浆|调制|饮用",
        "角色装扮": ACTIVITY["角色装扮"] + "|扮演|装扮|仿妆|变装",
        "入场票务": "电影|观影|门票|球迷|入场|漫展|巡演|赛事|出游|演出|影院",
    }
)
for d in ["异地出行", "市内交通", "住宿接待", "景区参观"]:
    ACTIVITY[d] = ACTIVITY["交通"]

ACTIVITY.update(
    {
        "咖啡制作": "咖啡|拿铁|萃取|特调|冰美式|咖啡液",
        "彩妆用品": "美妆|妆|眼影|睫毛|眼线|口红|唇色|粉底",
        "服装道具": "服装|装扮|穿搭|造型|仿妆|角色扮演|cosplay",
        "装饰材料": "装饰|贴纸|咕卡|点缀|配色|奶油胶|拼贴|水钻",
        "编织材料": "编织|毛线|扭扭棒|钩针",
        "塑形材料": "挤压|塑形|粘土|黏土|树脂|捏捏|硅胶|泥塑",
        "拼豆耗材": "拼豆|熨烫",
        "制作工具": "组装|制作|编织|手作|拼装|手工|手搓|拼豆",
        "食材使用": "自制|食谱|烹饪|食物|配方|食材|复刻|烘焙|配料|混合|原料|制作过程|蛋糕|蛋挞|三明治|巧克力|搭配食用",
        "烹饪器具": "锅|烘焙|下厨|厨房|食谱|烹饪|加热|做饭|烤|做法|制作步骤|复刻",
        "画材使用": "画画|画法|绘制|绘画|手绘|画材|笔刷|颜料|上色|画出|重画",
        "运动装备": "跑步|运动|健身|锻炼|训练|登山|徒步",
        "专辑收藏": "专辑|拆专|开专",
        "卡牌收藏": "拆卡|卡牌|卡游|卡包|集卡|卡片|抽卡|卡册|普卡",
        "乐谱使用": "弹奏|演奏|乐谱|编曲|翻奏|谱子|琴谱",
        "伴奏使用": "翻唱|唱歌|演唱|合唱|伴奏",
        "音乐学习": "教程|乐器|琴谱|翻奏|练习|学唱",
        "舞蹈学习": "舞蹈|翻跳|跟跳|编舞|舞步|练舞",
        "剪辑工具": "剪辑|混剪|转场|卡点|变装|特效",
        "收纳整理": "收纳|卡册|小卡|集卡|谷子|卡牌|拆卡|卡片",
        "便携装饰": "挂件|挂饰|挂包|痛包|包挂|玩偶|盲盒|徽章",
        "通信配套": "手机壳|手机配件",
    }
)
KEY = ["c", "src", "dst"]
# Group aliases by shared franchise and recurring activity in evaluation.
FAMILY = re.compile(
    "拿铁|咖啡|冰美式|蛋糕|蛋挞|小马宝莉|地铁跑酷|原神|哪吒|飞驰人生|苏超|流浪地球|冰墩墩|王者荣耀|三明治|仿妆|盲盒|鸡蛋|芝士|牛奶|颜料|咕卡|穿搭|奶茶|翻奏|运镜|健身操|翻跳|特种兵旅|迷你厨房|动画片|火影忍者|第五人格|黑神话|蛋仔派对|巧克力|牛肉|谷子|漫展|西瓜|土豆|厨房|葡萄|干饭|美食|摄影|泡沫|罗小黑"
)
CRAFT = "手工制作 装饰材料 编织材料 塑形材料 制作工具 拼豆耗材 积木拼搭 通信配套"
MUSIC = "人声录制 伴奏使用 乐器演奏 音乐学习 乐谱使用 音频剪辑 声音合成"
PERFORM = "舞蹈练习 舞蹈学习 角色装扮 服装道具 线下展会"
MAKING = (
    "绘画创作 画材使用 手绘动画制作 三维动画制作 模型使用 动作数据使用 影像生成 视频剪辑 剪辑工具 配音录制"
)
FAMILIES = [
    CRAFT,
    MUSIC,
    PERFORM,
    MAKING,
    "美妆造型 彩妆用品 角色装扮",
    "餐食制作 食材使用 烹饪器具 饮食体验 餐饮到店",
    "周边收藏 卡牌收藏 专辑收藏 盲盒抽取 收纳整理 便携装饰",
    "饮品消费 咖啡制作",
    "健身锻炼 运动装备",
    "摄影拍摄 摄影器材",
    "城市游览 异地出行 市内交通 景区参观 住宿接待 餐饮到店",
    "赛事观赛 现场演出 院线观看 入场票务",
]


def mechanisms(a, c, e):
    """Measure distinct evidence for participation, inputs and service area."""
    meta = {
        i: (compact(n + desc), compact(" ".join(ex)))
        for i, n, desc, ex in c.select("phenomenon_id", "name", "description", "examples").iter_rows()
    }
    obj = {
        k: (cat, level, domain)
        for k, cat, level, domain in e.select("economic_id", "category", "level", "domain").iter_rows()
    }
    main = {(r["c"], r["dst"]): r for r in a.filter(pl.col("src") == "").iter_rows(named=True)}
    sound = set(MUSIC.split() + ["配音录制", "音频剪辑"])
    live = set(PERFORM.split() + ["现场演出"])
    animation = set(MAKING.split() + ["剪辑工具"])
    supply = {
        "烹饪器具",
        "装饰材料",
        "拼豆耗材",
        "数码外设",
        "绘画创作",
        "摄影器材",
        "彩妆用品",
        "运动装备",
        "食材使用",
        "画材使用",
        "编织材料",
        "服装道具",
        "制作工具",
        "乐谱使用",
        "模型使用",
        "伴奏使用",
        "动作数据使用",
        "剪辑工具",
        "塑形材料",
        "咖啡制作",
    }
    vectors = []
    ambiguous = Counter((domain, compact(n)) for domain, n in e.select("domain", "name").iter_rows())
    for r in a.iter_rows(named=True):
        pid, s, d = [r[k] for k in KEY]
        text, samples = meta[pid]
        cat, level, domain = obj.get(d, ("", "", ""))
        role = s or d
        ref = compact(r["label"])

        def activity(t, pid=pid, text=text, samples=samples):
            if not t:
                return 0
            v = main[pid, t]
            hit = v["hits"]
            cues = ACTIVITY.get(t, "a^")
            stated = bool(re.search(cues, text))
            literal = bool(re.search(cues, samples))
            sector = v["aligned"] / hit
            # Specialist contexts and multiple examples can support a subpopulation.
            dense = v["rate"] > 0.012 and v["lift"] > 3 and hit >= 5
            repeated = hit >= 8 and sector > 0.35 and v["months"] >= 2
            if t == "游戏操作":
                return (
                    3
                    if re.search(
                        "游戏|躲金币|捏脸|闯关|通关|分路|偷袭|玩家|组队|打法|打野|逃脱|对局|关卡|跑酷|速通|排位|拉力赛|搭子|实战|开黑|战术",
                        text,
                    )
                    and (v["rate"] > 0.012 or literal)
                    else 0
                )
            if t in TRAVEL and t != "餐饮到店":
                return (
                    3
                    if re.search(
                        "旅行|旅游|景点|出行|行程|景区|出游|城市漫步|旅行者|徒步|游览|取景地|观光|街巷|游客|搭子|旅游地",
                        text,
                    )
                    else int(stated)
                )
            if t in sound:
                stated |= bool(
                    re.search(
                        "曲目|演奏|唱|翻奏|歌声|乐器|编曲|歌曲|曲调|旋律|音源|声线|调教|二创",
                        text,
                    )
                )
            if t in animation:
                stated |= bool(re.search("剪辑|动画|手书|换角|同人|转场|角色舞|二创|卡点", text))
            if t in live:
                stated |= bool(re.search("扮演|出展|宅舞|舞蹈|翻跳|跟跳|舞步|舞台|练舞|编舞", text))
            if t in (
                "咖啡制作",
                "饮品消费",
                "饮食体验",
                "餐食制作",
                "食材使用",
                "烹饪器具",
                "餐饮到店",
            ):
                stated |= bool(
                    re.search(
                        "用餐|配方|烹饪|小吃|厨房|试喝|饮品|试吃|食材|口味|食谱|吃播|烘焙|制作美食|打卡美食|吃法|零食|美食|甜点|食物|菜品|品尝|吃饭|甜品",
                        text,
                    )
                )
                if re.search("反讽|口头禅|谐音|台词|空耳", text):
                    stated = False
            if t in ("美妆造型", "彩妆用品"):
                stated |= bool(re.search("妆|唇色|眼线|化妆", text))
            if t in (
                "周边收藏",
                "手工制作",
                "卡牌收藏",
                "盲盒抽取",
                "收纳整理",
                "便携装饰",
            ):
                stated |= bool(
                    re.search(
                        "卡牌|挂饰|盲盒|模型|玩偶|改造|贴纸|小卡|徽章|手作|收藏|装饰|周边|自制|集卡|手办|手工|公仔",
                        text,
                    )
                )
            return 2 * int(stated) + int(literal or v["core"] > 0 or dense or repeated)

        source = activity(role)
        target = activity(d) if not domain else 0
        ok = problem = False
        focus = main[pid, role]
        direct = r["both"] / r["hits"]
        ratio = r["strength"]
        if role == "游戏图案取材":
            source = 3
            ok = True
        elif domain == "products":
            ok = bool(re.search(PURPOSE.get(role, "a^"), cat, re.IGNORECASE))
            problem = (
                not ok
                and cat != "商品"
                and ref not in text
                and not re.search(PURPOSE.get(role, "a^"), r["label"], re.IGNORECASE)
            )
            if role in ("盲盒抽取", "周边收藏") and re.search(
                "水果|榴莲|食物|海鲜|零食|食品|旅游|机票|开蚌|歌曲|歌词", text
            ):
                problem = True
            if re.search("(不带|不用|无|免)" + re.escape(ref), text):
                problem = True
            if (
                role in ("周边收藏", "卡牌收藏", "盲盒抽取")
                and len(ref) <= 6
                and ref not in compact(cat)
                and not ok
                and cat not in ("商品", "卡牌")
            ):
                problem = True
            if (
                role in ("饮品消费", "食材使用", "饮食体验")
                and len(ref) > 3
                and any(t in ref and len(t) >= 3 for t in TERMS[role])
            ):
                ok = True
        elif domain == "tourism":
            ok = (role == "城市游览" and cat in ("城市", "全域旅游", "省级地区", "北京全市旅游")) or (
                role == "景区参观" and "景区" in cat
            )
            problem = cat == "北京市分区旅游" or bool(
                re.fullmatch(
                    "东方|和平|朝阳|长安|鼓楼|家乡|全国|共和|新城|英雄|南山|东风|大同区",
                    r["label"],
                )
            )
        elif domain == "services":
            ok = role in TRAVEL
        elif domain == "movies":
            ok = r["core"] > 0 or (r["quote"] > 0 and len(ref) >= 3)
            problem = not ok or bool(re.search(re.escape(ref) + r"\d", text))
        elif domain == "games":
            ok = (r["core"] > 0 or r["quote"] > 0 or ratio >= 0.055 or r["hits"] >= 15) and (
                direct >= 0.15 or r["direct"] > 0
            )
            problem = bool(
                re.search(
                    "梗概|戏称|谐音|绰号|拟声|空耳|改词|替换|口号|改编歌曲|语气|喊出|模仿发音",
                    text,
                )
            ) and not re.search("玩法|玩家|对局|出手|玩家|技能|操作", text)
        elif domain == "events":
            ok = bool(re.search("展|联赛|音乐节|演唱会|赛事|杯赛|嘉年华|漫展|展会", r["label"]))
            problem = not ok or bool(re.search("戏称|玩笑|调侃|谐音", text) and not r["core"])
        supported = source >= 2 and not problem
        known = d in NEXT.get(s, "").split()
        parts = re.split("[/·（） ]", cat)
        category_evidence = any(len(t) >= 2 and compact(t) in text for t in parts)
        generic = bool(
            re.search(
                "^(原味|早餐|好吃的|必备|风味|礼物|手工|休闲|特色|联赛|音乐|周边|其他|次元|世界|比赛|中国|电竞|粉丝|手游|同人|漫展活动)$",
                ref,
            )
        )
        direct_fit = bool(domain and re.search(PURPOSE.get(role, "a^"), ref, re.IGNORECASE))
        contextual = domain == "products" and level == "general" and cat != r["label"] and cat != "商品"
        vectors.append(
            [
                int(domain != "" and ambiguous[domain, ref] > 1),
                generic,
                level == "specific" and cat == r["label"],
                len(parts),
                category_evidence,
                direct_fit,
                bool(re.search("卡牌|卡片|手办|盲盒|周边|挂件|动漫|玩偶|徽章", cat)),
                bool(re.search("乐器|钢琴|吉他|音乐|演唱会|展会", cat)),
                bool(re.search("食品|奶粉|饮料|零食|坚果|甜点|糕点|面包|咖啡|巧克力", cat)),
                contextual and not category_evidence,
                contextual and not ok,
                ref in samples,
                ref in text and ref in samples,
                ref in text and len(ref) >= 3,
                ref in text and direct > 0.1,
                bool(domain and not problem and ok and (direct_fit or category_evidence or ref in text)),
                source,
                target,
                source + target,
                source * target,
                d in supply,
                role in supply,
                ok,
                problem,
                supported,
                supported and (ok or known),
                bool(domain and supported),
                int(ok) * (source + 1),
                int(not problem) * (source + 1),
                focus["aligned"] / max(1, focus["total"]),
                direct * ratio,
                focus["months"] / (focus["hits"] + 1),
                int(supported) * direct,
                source * focus["rate"],
                bool(
                    re.search(
                        "展示|收藏|试吃|跟练|行程|仿妆|搭配|制作|游玩|球迷|观赛|玩偶|周边|饮品|同款|教程|旅行|打卡|集卡|饮料|挑战|练习|探店",
                        text,
                    )
                ),
            ]
        )
    return np.asarray(vectors, dtype=float)


def context_features(a, c):
    # Multiple creative practices can transfer a work, even outside its original section.
    media = {
        "声音合成 人声录制 伴奏使用 乐器演奏 音乐学习 乐谱使用 音频剪辑": r"唱|填词|改词|歌曲|歌词|舞曲|曲目|编曲|曲风|调教|音乐|音源|曲调|节拍|声线|旋律|演奏|翻奏|弹奏|原曲|伴奏|副歌|歌名|歌手|乐队|乐曲|配乐|琴|音mad|小曲|音频|舞蹈|舞步|翻跳|宅舞",
        "三维动画制作 手绘动画制作 模型使用 动作数据使用 绘画创作 剪辑工具 视频剪辑 画材使用 影像生成 动画练习": r"角色|动画|二创|同人|meme|手书|剪辑|卡点|绘|画|转场|变装|换装|舞|翻跳|形象|建模|调教|换角|模版|模板|复刻|分镜|混剪|音mad|拟人|换脸|拟兽|翻拍|重演|编排",
        "配音录制 声音合成 音频剪辑": r"声线|有声|对话|台词|口音|声调|原声|音色|音频|角色|变声|音效|拟声|配音|模仿|声优|声带|换声|调教|改编|鬼畜",
        "舞蹈练习 舞蹈学习 动作数据使用 角色装扮 三维动画制作": r"舞|翻跳|编舞|跟跳|动作|节拍|律动|摇摆|摇$|跟练|扭动|手势",
        "乐器演奏 人声录制 舞蹈练习 现场演出": r"演唱会|巡演|歌手|歌迷|舞台|偶像|应援|现场|女团|男团|演出|乐队",
        "周边收藏 盲盒抽取 手工制作 便携装饰 卡牌收藏 角色装扮 绘画创作 模型使用": r"角色|形象|吉祥物|公仔|玩偶|表情包|周边|收藏|改造|卡牌|开箱|同人|手办|二创|挂件|拟人|装扮|动漫|动画|游戏人物|ip形象|手作",
        "游戏操作 数码外设": r"游戏|玩家|战术|关卡|对局|通关|击杀|开黑|打法|队友|实战|挑战关卡|战场|闯关|排位|打野|上分|出招|操作|组队|战斗",
    }
    cats = {d: pat for d, pat in CATEGORIES.items()}
    for cat, t in SECTION.items():
        cats[t] = cats.get(t, "a^") + "|" + re.escape(cat)
    cats.update(
        {
            "模型使用": "MMD|3D|动画",
            "动作数据使用": "MMD|3D|舞蹈",
            "伴奏使用": "翻唱|音乐|演奏",
            "剪辑工具": "剪辑|AMV|动画|手书",
            "乐谱使用": "音乐|演奏",
            "影像生成": "AI|动画|绘画",
        }
    )
    topics = {}
    for pid, name, description, regions in c.select(
        "phenomenon_id", "name", "description", "regions"
    ).iter_rows():
        text = (name + description).lower()
        domains = set()
        for roles, pat in media.items():
            if re.search(pat, text):
                domains.update(roles.split())
        high = {d for d, v in cats.items() if re.search(v, " ".join(regions[:3]))}
        low = {d for d, v in cats.items() if re.search(v, " ".join(regions))}
        topics[pid] = (domains, high, low)
    root = {(r["c"], r["dst"]): r for r in a.filter(pl.col("src") == "").iter_rows(named=True)}
    creative = set(" ".join(media.keys()).split()) - {
        "游戏操作",
        "数码外设",
        "周边收藏",
        "盲盒抽取",
        "便携装饰",
        "手工制作",
        "卡牌收藏",
        "角色装扮",
        "现场演出",
    }
    strong = defaultdict(set)
    for (pid, d), r in root.items():
        if d in creative and r["aligned"] >= 3 and r["aligned"] >= 0.2 * r["hits"] and r["both"] >= 2:
            strong[pid].add(d)
    features = []
    for r in a.iter_rows(named=True):
        pid, s, d = [r[t] for t in KEY]
        role = s or d
        target = role if r["kind"] == 4 else d
        domains, high, low = topics[pid]
        start = root[pid, role]
        active = strong[pid]
        fields = [
            len(active),
            len(active & domains),
            len(active & high),
            len(domains),
            bool(domains),
            role in domains and target in domains,
            role in creative and target in creative,
            role in active or target in active,
            bool(active & set(MUSIC.split())),
            bool(active & set(MAKING.split())),
            r["aligned"] >= 2 and r["both"] >= 2,
            r["both"] >= 2 and r["explicit"] >= 2,
            r["months"] >= 2 and r["aligned"] >= 2,
            min(r["aligned"], r["both"], r["explicit"]) / r["hits"],
        ]
        for node, item in [(role, start), (target, root[pid, target])]:
            n = item["hits"]
            evidence = node in domains or node in high
            fields.extend(
                [
                    node in creative,
                    node in domains,
                    node in low,
                    node in high,
                    node in active,
                    node in creative and evidence,
                    evidence and item["both"] >= 2,
                    evidence and item["aligned"] >= 2,
                    evidence and n >= 3,
                    item["aligned"] / n if evidence else 0,
                    item["both"] / n if evidence else 0,
                    n if evidence else 0,
                    item["explicit"] / n if node in creative else 0,
                ]
            )
        features.append(fields)
    return np.log1p(np.asarray(features, dtype=float))


def participation(a, c):
    # A slogan can occur in many unrelated activities. Compare specialist use to the
    # whole phenomenon, and distinguish enacted formats from generic expressions.
    general = "吐槽|口头禅|感叹|语气|夸赞|反问|回复|接话|回应|评价|调侃|讽刺|形容|句式|反讽|代指|语境|评论区|玩笑|感慨|夸张|嘲讽|质问|自嘲|谐音|空耳|称呼"
    remake = "改编|剪辑|演绎|仿拍|还原|模仿|二创|换脸|填词|同人|绘制|重现|改写|混音|配音|翻唱|翻跳|手书|表演|动画|复刻|改成|翻奏|换装|演唱|演奏|扮演|再创作"
    tangible = "打卡|活动|现场|出行|游览|参观|搭配|周边|手工|体验|制作|美食|开箱|实物|商品|联名|收藏|手作|探店|赛事|约拍|穿搭|运动|旅行|收集|购买|组装|组队|对局|通关"
    docs = {}
    for pid, n, desc, reg, ex in c.select(
        "phenomenon_id", "name", "description", "regions", "examples"
    ).iter_rows():
        t = (n + desc).lower()
        docs[pid] = [len(re.findall(p, t)) for p in (general, remake, tangible)] + [
            len(n),
            bool(re.search("《|》|翻跳|翻唱|改编|翻奏|之歌|手书|音乐", n)),
            bool(
                re.search(
                    "舞|音乐|翻唱|演奏|动画|手书|绘画|鬼畜|MMD|配音",
                    reg[0] if reg else "",
                )
            ),
            len(re.findall(remake, " ".join(ex))),
        ]
    main = a.filter(pl.col("kind") == 2)
    roles = set(main["dst"])
    cn = defaultdict(Counter)
    for pid, d, n, direct, aligned, independent, explicit, action in main.select(
        "c", "dst", "hits", "both", "aligned", "independent", "explicit", "action"
    ).iter_rows():
        cn[pid].update(
            {
                "n": n,
                "d": direct,
                "a": aligned,
                "i": independent,
                "x": explicit,
                "u": action,
                "creative": n * (d in CREATIVE),
                "r": 1,
            }
        )
    features = []
    for r in a.iter_rows(named=True):
        pid, s, d = [r[k] for k in KEY]
        role = s or d
        lang, enact, real, *rest = docs[pid]
        art = role in CREATIVE
        b = cn[pid]
        n = r["hits"]
        row = [
            lang,
            enact,
            real,
            *rest,
            lang and not (enact or real),
            art and lang,
            art and enact,
            not art and real,
            b["creative"] / b["n"],
            b["r"],
            b["n"] / r["total"],
            n / b["n"],
            n / b["r"],
            d in roles and d in CREATIVE,
            art or d in CREATIVE,
            r["kind"] == 4 and real,
            bool(lang and not real and not art),
            role
            in {
                "配音录制",
                "手绘动画制作",
                "三维动画制作",
                "绘画创作",
                "角色装扮",
                "舞蹈练习",
                "声音合成",
            },
            role
            in {
                "游戏操作",
                "视频剪辑",
                "摄影拍摄",
                "服饰搭配",
                "饮食体验",
                "城市游览",
                "手工制作",
            },
        ]
        for short, field in zip(
            "daixu",
            ["both", "aligned", "independent", "explicit", "action"],
            strict=True,
        ):
            base = (b[short] + 1) / (b["n"] + 1)
            row.extend([base, r[field] / (n * base)])
        features.append(row)
    return np.log1p(np.asarray(features, dtype=float))


def neighborhood(a, c, train_ids):
    """Project supervision from other families, never look up the query's code."""
    codes = pl.read_csv(ROOT / "analysis/culture_links_forms.csv").fill_null("")
    docs = c.select("phenomenon_id", "name", "description", "regions").rows()
    idx = {pid: i for i, (pid, *_) in enumerate(docs)}
    families = np.asarray([family(name) for _, name, _, _ in docs])
    texts = [name + " " + desc + " " + " ".join(reg[:4]) for _, name, desc, reg in docs]
    x = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), sublinear_tf=True, dtype=np.float32
    ).fit_transform(texts)
    sim = (x @ x.T).toarray()
    sim[families[:, None] == families] = 0
    # A role used for recreation is also represented by the distribution
    # of independent uses across channels, beyond its dictionary terms.
    roots = a.filter(pl.col("kind") == 2)
    usage = (
        roots.select(
            "rate",
            "lift",
            "strength",
            "aligned",
            "both",
            "adapted",
            "action",
            "independent",
            "reaction",
            "tagged",
            "remake",
            "enacted",
            "explicit",
        )
        .to_numpy()
        .astype(np.float32)
    )
    usage[:, 3:] /= roots["hits"].to_numpy()[:, None]
    usage[:, 1] = np.log1p(usage[:, 1])
    from sklearn.preprocessing import normalize

    profiles = normalize(usage / np.maximum(usage.std(axis=0), 0.001))
    lookup = {(p, r): i for i, (p, r) in enumerate(roots.select("c", "dst").rows())}
    slots = ("practice", "theme", "reaction", "mismatch")
    form = {v: i for i, v in enumerate(sorted(codes["form"].unique()))}
    labels = defaultdict(list)
    for pid, m, *groups in codes.select("phenomenon_id", "form", *slots).rows():
        if pid not in train_ids:
            continue
        labels[""].append((idx[pid], form[m], 0))
        for j, roles in enumerate(groups):
            for role in roles.split():
                if (pid, role) in lookup:
                    labels[role].append((idx[pid], j, lookup[pid, role]))
    forms = np.zeros((len(c), len(form)), dtype=np.float32)
    activity = np.zeros((len(roots), 4), dtype=np.float32)
    for role, pool in labels.items():
        ids, y, positions = np.array(pool).T
        if role:
            rows = np.array([i for (p, r), i in lookup.items() if r == role])
            target = np.array([idx[p] for p, r in lookup if r == role])
        else:
            target = rows = np.arange(len(c))
        values = sim[np.ix_(target, ids)]
        if role:
            values *= 0.25 + profiles[rows] @ profiles[positions].T
        k = min(16, len(ids))
        near = np.argpartition(-values, k - 1, axis=1)[:, :k]
        weights = np.take_along_axis(values, near, axis=1) ** 2
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
        dest = activity if role else forms
        dest[rows] = (weights[:, :, None] * np.eye(dest.shape[1], dtype=np.float32)[y[near]]).sum(axis=1)
    first = [lookup[p, s or d] for p, s, d in a.select(KEY).iter_rows()]
    return np.column_stack((forms[[idx[p] for p in a["c"]]], activity[first]))


def title_features(a, c, e):
    # Test if the named object is used in the same action as the cultural expression.
    variants = {
        pid: sorted({compact(x) for x in [name, *words] if len(compact(x)) >= 2}, key=lambda v: (-len(v), v))
        for pid, name, words in c.select("phenomenon_id", "name", "keywords").iter_rows()
    }
    objects = {
        key: (domain, cat or "", any(t.startswith("games:cn-") for t in ids), level)
        for key, domain, cat, ids, level in e.select(
            "economic_id", "domain", "category", "source_entity_ids", "level"
        ).iter_rows()
    }
    actions = re.compile(
        "还原|创作|同款|模仿|改编|改造|制作|仿妆|自制|手作|联名|复刻|定制|限定|主题|挑战|表演|演奏|翻弹|弹唱|同人|合唱|翻跳|扮演|教程|cos|cover|diy|整活|但是|版"
    )
    reacts = re.compile("哈哈|我的天|真的|居然|救命|怎么|感觉|太.{1,4}了|有点|竟然|难绷|笑死|好看")
    combine = re.compile("日常|合集|直播回放|生活记录|记录生活|周记|碎片|开箱分享|购物分享|vlog|日记|流水账")
    rows = []
    for pid, s, d, label, title in a.select(*KEY, "label", "example").iter_rows():
        domain, cat, cn, level = objects.get(d, ("", "", False, ""))
        role = s or d
        txt = compact(title or "")
        key = next((v for v in variants[pid] if v in txt), "")
        target = compact(label)
        physical = domain == "products"
        generic = domain == "games" and not (cn or label in ALIASES or len(target) >= 7)
        event = domain == "events" and bool(
            re.search("展|嘉年华|音乐节|音乐会|演唱会|巡演|巡回|赛事|联赛|演出|舞台|音乐剧|见面会", label)
        )
        cat_hit = any(len(t) > 1 and compact(t) in txt for t in cat.split("/"))
        obj_hit = bool(target and target in txt)
        joint = bool(key and (obj_hit or cat_hit))
        cues = bool(actions.search(txt))
        topic = bool(key and (key in txt[: len(key) + 2] or key in txt[-len(key) - 2 :]))
        marked = bool(
            key and any(key in compact(x) for x in re.findall("[《「【](.*?)[》」】]", title or ""))
        )
        match = bool(re.search(ACTIVITY.get(role, "a^"), txt)) if txt else False
        rows.append(
            [
                bool(txt),
                len(txt),
                len(key),
                topic,
                marked,
                cues,
                joint,
                obj_hit,
                cat_hit,
                match,
                bool(reacts.search(txt)),
                bool(combine.search(txt)),
                joint and cues,
                joint and marked,
                match and topic,
                bool(key and key != target and obj_hit and target in txt.replace(key, "")),
                cn,
                generic,
                event,
                physical and level == "general" and cat != label,
                physical and label == cat,
                domain == "games" and obj_hit,
                domain == "events" and not event,
                domain == "tourism" and match,
                bool(
                    re.search(
                        "地铁逃生|地铁跑酷|模拟器|图书馆|游戏内|手游|实况|我的世界|原神|饼干人|mmd", txt
                    )
                )
                and domain in {"products", "services", "tourism"},
                physical
                and bool(
                    re.search("开箱|购买|下单|定制|联名|发售|实物|拆卡|抽盒|周边|手办|买到|实测|同款", txt)
                ),
            ]
        )
    return np.log1p(np.asarray(rows, dtype=float))


def matrix(a, c, e):
    docs = {}
    for pid, n, desc, t, kw in c.select(
        "phenomenon_id", "name", "description", "type", "keywords"
    ).iter_rows():
        text = compact(n + desc)
        intended = {d for d, pat in ACTIVITY.items() if re.search(pat, text)}
        broad = set()
        for family in FAMILIES:
            group = set(family.split())
            if group & intended:
                broad.update(group)
        docs[pid] = (
            text,
            intended,
            broad,
            t == "潮流",
            [compact(x) for x in kw if len(compact(x)) >= 2],
        )
    objs = {
        k: (domain, cat, name, level, func, ds)
        for k, domain, cat, name, level, func, ds in e.select(
            "economic_id",
            "domain",
            "category",
            "name",
            "level",
            "functions",
            "demand_types",
        ).iter_rows()
    }
    roots = {(r["c"], r["dst"]): r for r in a.filter(pl.col("src") == "").iter_rows(named=True)}
    endpoints = defaultdict(float)
    for pid, s, d, h in a.filter(pl.col("kind") == 4).select(*KEY, "hits").iter_rows():
        endpoints[pid, s] = max(endpoints[pid, s], h)
    rows = []
    for r in a.iter_rows(named=True):
        pid, s, d = (r[k] for k in KEY)
        text, intent, broad, trend, kw = docs[pid]
        top = s or d
        start = roots[pid, top]
        end = roots.get((pid, d), r)
        domain, cat, name, level, functions, demands = objs.get(d, ("", "", d, "", [], []))
        ref = compact(name)
        h = r["hits"]
        taught = any(t in ref and len(t) >= 3 for t in kw)
        known = d in NEXT.get(s, "").split()
        family = any(s in group.split() and d in group.split() for group in FAMILIES) if s else False

        def evidence(row):
            n = row["hits"]
            return [
                row[z]
                for z in (
                    "rate",
                    "lift",
                    "sim",
                    "core",
                    "quote",
                    "head",
                    "detail",
                    "months",
                    "hits",
                    "rank",
                )
            ] + [
                row[v] / n
                for v in (
                    "action",
                    "ad",
                    "reply",
                    "aligned",
                    "both",
                    "direct",
                    "multi",
                    "explicit",
                    "game",
                    "spoof",
                )
            ]

        indicators = [
            top in intent,
            d in intent,
            top in broad,
            d in broad,
            trend,
            known,
            family,
            top in intent and (d in intent or known or bool(domain)),
            s in intent and d in intent,
            d in SECTION.values(),
            top in SECTION.values(),
            bool(
                re.search(
                    "戏称|调侃|借指|称呼|比喻|空耳|台词|口头禅|谐音|绰号|拟声|昵称|称为|外号|反讽|笑点|代称|配词|音译",
                    text,
                )
            ),
            bool(
                re.search(
                    "练习|舞蹈|仿妆|出行|挑战|手作|复刻|制作|尝试|收藏|打卡|旅游|试吃|开箱|配方|对局|装饰|表演|食材|博物馆|组队|购买|抽取|制作|运动|实物|跟练|对战|技能",
                    text,
                )
            ),
            bool(
                re.search(
                    "街头|旅游|景区|城市|出行|游览|徒步|旅行|球场|游玩|出游|打卡|逛吃|搭子",
                    text,
                )
            ),
            bool(
                re.search(
                    "翻唱|翻跳|音乐|歌曲|舞蹈|演奏|舞步|节奏|声线|旋律|合唱|舞曲|舞台|演唱|歌手|舞姿|编舞|歌声",
                    text,
                )
            ),
            bool(
                re.search(
                    "游戏|关卡|操作|通关|对战|战斗|打野|分路|玩家|队友|技能|玩法|地图|速通|对局|枪法|实战|埋伏|角色台词",
                    text,
                )
            ),
            bool(
                re.search(
                    "表演|扮演|二创|角色|绘制|手绘|画面|形象|动作|变装|舞|动画|剪辑",
                    text,
                )
            ),
            bool(
                re.search(
                    "美食|食材|食谱|吃法|吃播|饮料|配方|制作过程|烹饪|烘焙|配料|口味|品尝|甜品|食物|试喝|试吃",
                    text,
                )
            ),
            level == "general",
            taught,
            bool(re.search(re.escape(ref) + r"\d", text)),
            bool(functions),
            bool(demands),
            bool(re.search("20[0-9]{2}", name)),
            bool(domain and any(token in compact(cat + name) for token in TERMS[top])),
            bool(domain and ref in text),
        ]
        fields = [
            r["independent"] / h,
            start["independent"] / start["hits"],
            r["kind"],
            r["total"],
            r["den"],
            r["strength"],
            h / end["hits"],
            r["length"],
            endpoints[pid, top] / start["hits"],
            h / max(1, endpoints[pid, top]) if domain else 0,
            r["both"] * r["aligned"] / h,
            r["action"] * r["explicit"] / h,
        ]
        fields += evidence(r) + evidence(start) + evidence(end) + indicators
        fields += [domain == x for x in ("movies", "games", "tourism", "services", "events", "products")]
        rows.append(fields)
    return np.column_stack(
        [
            np.log1p(np.asarray(rows, dtype=float)),
            mechanisms(a, c, e),
            context_features(a, c),
            participation(a, c),
            a.select("agreement").to_numpy(),
            title_features(a, c, e),
        ]
    )


CREATIVE = set(MUSIC.split() + MAKING.split() + ["配音录制", "剪辑工具", "舞蹈练习", "舞蹈学习", "影像生成"])


def cutoff(kind):
    return 0.32 + 0.09 * (kind == 3) - 0.04 * (kind == 4)


def family(name):
    m = FAMILY.search(name)
    return m[0] if m else name


def fit(a, c, e, labels, *, context=True):
    x = matrix(a, c, e).astype(np.float32)
    tagged = a.with_row_index("ix").join(labels, on=KEY).sort("ix")
    if tagged.height != labels.height:
        raise ValueError(labels.join(a, on=KEY, how="anti"))
    rows = tagged["ix"].to_numpy()
    y = tagged["y"].to_numpy()
    binary = y > 0
    dependency = tagged["dependency"].fill_null(0).to_numpy()
    graded = dependency > 0
    sample = tagged["sample"].to_numpy()
    random_sample = sample == "随机"
    groups = [family(n) for n in tagged["name"]]

    def forest(n_estimators):
        return ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=4,
            random_state=73,
        )

    def predict(train, which):
        train_ids = set(tagged["c"].gather(train))
        data = np.column_stack([x, neighborhood(a, c, train_ids)]) if context else x
        weights = np.select(
            [sample[train] == "历史", sample[train] == "单品", sample[train] == "困难"],
            [0.5, 4.0, 1.5],
            default=1.0,
        )
        with threadpool_limits(limits=4):
            clf = HistGradientBoostingClassifier(
                max_iter=150, max_leaf_nodes=11, l2_regularization=3, random_state=0
            ).fit(data[rows[train]], binary[train], sample_weight=weights)
            val = clf.predict_proba(data[which])[:, 1]
        other = forest(240).fit(data[rows[train]], binary[train], sample_weight=weights)
        val = (val + other.predict_proba(data[which])[:, 1]) / 2
        pos = train[graded[train]]
        deps = forest(360).fit(data[rows[pos]], dependency[pos]).predict_proba(data[which])
        return val, deps

    p, dep = np.zeros(len(y)), np.zeros((len(y), 3))
    for tr, te in GroupKFold(5).split(rows, y, groups):
        p[te], dep[te] = predict(tr, rows[te])

    def grade(d):
        return 1 + np.argmax(d, axis=1)

    def metrics(mask):
        predicted = p[mask] >= cutoff(tagged["kind"].to_numpy()[mask])
        target = binary[mask]
        return [
            len(target),
            int(target.sum()),
            *[
                round(float(m), 4)
                for m in precision_recall_fscore_support(
                    target, predicted, average="binary", zero_division=0
                )[:3]
            ],
            round(float(np.mean(target == predicted)), 4),
        ]

    report = {k: metrics(tagged["kind"].to_numpy() == k) for k in [2, 3, 4]}
    report["total"] = metrics(y >= 0)
    for kind in (2, 3, 4):
        mask = graded & (tagged["kind"].to_numpy() == kind)
        counts = np.zeros((3, 3), dtype=int)
        np.add.at(counts, (dependency[mask] - 1, grade(dep)[mask] - 1), 1)
        print("依赖等级真值行、预测列", kind, counts.tolist())
    report["dependency"] = round(float((grade(dep)[graded] == dependency[graded]).mean()), 4)
    # The random draw reflects the candidate distribution. Earlier labels
    # overweight large, obvious links, so calibrate on the random draw.
    report["random"] = metrics(random_sample)
    report["endpoints"] = metrics(sample == "终点")
    report["items"] = metrics(sample == "单品")
    report["hard"] = metrics(sample == "困难")
    print("候选及分组评估", len(a), report, flush=True)
    score, d = predict(np.arange(len(y)), np.arange(len(a)))
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(
        p[random_sample], binary[random_sample]
    )
    fold_score = np.full(a.height, np.nan)
    fold_score[rows] = p
    return a.with_columns(
        pl.Series("score", score),
        pl.Series("dep", grade(d)),
        pl.Series("confidence", cal.predict(score)),
        pl.Series("fold_score", fold_score, nan_to_null=True),
    )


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
        if len(compact(t)) >= 2 and compact(t) != compact(name)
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
                "i",
                "origin",
                pl.col("phenomenon_id").alias("c"),
                text_expr(pl.col("variants")).alias("term"),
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
            or h < 10
            or t.endswith(("就", "之歌"))
            or t in TERMS[d]
        ):
            continue
        r = roots[pid][d]
        if h / n < max(0.08, 1.6 * r["strength"]) or any(term in t for term in TERMS[d]):
            continue
        if (pid, t) not in recorded:
            recorded.add((pid, t))
            yield (
                pid,
                "C:" + pid,
                "K:" + t,
                1,
                None,
                1.0,
                n / r["total"],
                n,
                r["total"],
                None,
            )
        yield (pid, "K:" + t, "D:" + d, 2, r["dep"], r["confidence"], h / n, h, n, None)


def select_edges(scores, catalog, economy):
    # Keep relation prediction distinct from structural constraints and directed reachability.
    meta = {
        k: (domain, level, name, cat)
        for k, domain, level, name, cat in economy.select(
            "economic_id", "domain", "level", "name", "category"
        ).iter_rows()
    }
    # Category observations with the same name can belong to different platforms or hierarchies.
    category_rows = {
        key
        for key, ids in economy.filter(pl.col("domain") == "products")
        .select("economic_id", "source_entity_ids")
        .iter_rows()
        if any("-category" in t for t in ids)
    }
    evidence = {
        p: compact(n + d) for p, n, d in catalog.select("phenomenon_id", "name", "description").iter_rows()
    }
    roots = defaultdict(dict)
    links = []
    for block in scores.filter(
        (pl.col("kind") == 2) | (pl.col("score") >= min(cutoff(3), cutoff(4)))
    ).partition_by("c"):
        pid = block["c"][0]
        text = evidence[pid]
        candidates = block.to_dicts()
        direct = {}
        supporting = set()
        transfers = []
        ends = {}
        for r in candidates:
            s, d, h = r["src"], r["dst"], r["hits"]
            if not s:
                if d == "游戏图案取材":
                    continue
                if d in ("盲盒抽取", "周边收藏", "盲盒开箱") and re.search(
                    "榴莲|机票|海鲜|水果|开蚌|零食|食物|歌词|翻唱", text
                ):
                    continue
                if d in ("食材使用", "餐食制作", "饮食体验") and re.search(
                    "ai吃播|模拟吃播|虚拟吃播|奶油胶|硅胶捏捏|仿真食物", text
                ):
                    continue
                direct[d] = r
                continue
            if r["kind"] == 3:
                if r["score"] < cutoff(3):
                    continue
                prescribed = d in NEXT.get(s, "").split()
                if d == "游戏图案取材" and s != "手工制作":
                    continue
                if d in ("食材使用", "餐食制作") and s in (
                    "周边收藏",
                    "手工制作",
                    "塑形材料",
                    "装饰材料",
                ):
                    continue
                if {s, d} == {"人声录制", "声音合成"}:
                    continue
                if not prescribed and s in (
                    "伴奏使用",
                    "乐谱使用",
                    "模型使用",
                    "动作数据使用",
                    "食材使用",
                    "制作工具",
                    "摄影器材",
                    "烹饪器具",
                    "画材使用",
                    "游戏图案取材",
                ):
                    continue
                transfers.append(r)
                continue
            if r["score"] < cutoff(4):
                continue
            domain, level, label, cat = meta[d]
            ref = compact(label)
            title = compact(r["example"] or "")
            if domain == "products":
                if r["agreement"] > 0:
                    if r["agreement"] < 0.53:
                        continue
                elif (
                    level == "general"
                    and cat != label
                    and not (
                        (r["core"] or r["quote"] or r["both"] >= 2)
                        and (
                            r["score"] >= 0.5 or any(len(t) >= 2 and t in ref + text for t in cat.split("/"))
                        )
                    )
                ):
                    continue
                if re.search("(无|不用|免)" + re.escape(ref), text):
                    continue
                if s == "乐器演奏" and not (r["agreement"] or re.search(PURPOSE[s] + "|效果器", cat + label)):
                    continue
            elif (
                domain == "movies"
                and re.search(re.escape(ref) + r"\d", text)
                or (
                    domain == "events"
                    and level == "general"
                    and not (
                        re.search("音乐节|展|音乐会|演唱会|赛事|嘉年华|联赛|巡演|音乐剧|演出|见面会", label)
                        or (len(ref) >= 3 and (r["core"] or ref in title))
                    )
                )
            ):
                continue
            elif domain == "games":
                if level == "general":
                    continue
                if (
                    not re.search("[一-鿿]", label)
                    and label not in ALIASES
                    and ref not in text
                    and not (len(ref) >= 6 and ref in title)
                ):
                    continue
            elif domain == "tourism" and h - r["road"] < 2:
                continue
            # One textual association does not identify multiple homonymous objects.
            key = (s, domain, d if d in category_rows else ref)
            priority = (
                int(cat == label),
                int(any(len(word) >= 2 and word in text for word in cat.split("/"))),
                int(level == "specific"),
                r["score"],
                r["hits"],
                d,
            )
            if key not in ends or priority > ends[key][0]:
                ends[key] = (priority, r)
        for r in transfers + [t for _, t in ends.values()]:
            if (
                r["both"] >= 2
                or r["aligned"] >= 2
                or r["core"]
                or r["quote"]
                or (r["direct"] >= 1 and r["explicit"] >= 2 and r["score"] >= 0.40)
            ):
                supporting.add(r["src"])
        direct = {d: r for d, r in direct.items() if r["score"] >= cutoff(2) or d in supporting}
        reached = set(direct)
        while more := {r["dst"] for r in transfers if r["src"] in reached} - reached:
            reached.update(more)
        if not reached:
            continue
        covered = {
            r["dst"]
            for r in transfers
            if r["src"] in reached
            and r["dst"] in direct
            and r["hits"] == direct[r["dst"]]["hits"]
            and r["den"] > r["hits"]
        }
        roots[pid] = direct
        economic = [r for _, r in ends.values() if r["src"] in reached]
        for r in list(direct.values()) + transfers + economic:
            s, d, kind = r["src"], r["dst"], r["kind"]
            if (s and s not in reached) or (not s and d in covered):
                continue
            if (
                kind == 4
                and s == "市内交通"
                and ":g:" in d
                and any(t["src"] == s and ":s:" in t["dst"] for t in economic)
            ):
                continue
            dep = r["dep"]
            if kind == 4 and meta[d][1] == "general":
                dep = min(2, dep)
            links.append(
                (
                    pid,
                    "D:" + s if s else "C:" + pid,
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
    return links, roots


def assemble(scores, catalog, economy, folder):
    links, roots = select_edges(scores, catalog, economy)
    links.extend(expressions(folder, catalog, roots))
    cols = {**SCHEMA, "hits": pl.UInt32, "den": pl.UInt32, "fold_score": pl.Float64}
    return confirm_paths(pl.DataFrame(links, schema=cols, orient="row"), folder).sort(
        "phenomenon_id", "source_id", "target_id"
    )


def edge_keys(graph):
    return graph.select(
        pl.col("phenomenon_id").alias("c"),
        pl.when(pl.col("source_id").str.starts_with("C:"))
        .then(pl.lit(""))
        .otherwise(pl.col("source_id").str.slice(2))
        .alias("src"),
        pl.col("target_id").str.slice(2).alias("dst"),
    )


def supported_origins(graph, folder):
    # Travel only along links supported by the same original work. A joint row
    # already contains its starting activity, so direct roots need no extra join.
    proof = pl.read_parquet(folder / "hits" / "support.parquet").join(edge_keys(graph), on=KEY, how="semi")
    by_culture = defaultdict(dict)
    for pid, s, d, origins in proof.iter_rows():
        by_culture[pid][s, d] = set(origins)
    for block in graph.partition_by("phenomenon_id"):
        pid = block["phenomenon_id"][0]
        edges = by_culture[pid]
        reachable = defaultdict(set)
        roots = set(edge_keys(block.filter(pl.col("relation") == 2))["dst"])
        for (s, d), origins in edges.items():
            if s in roots:
                reachable[s].update(origins)
        # Keep the union over viable paths, counting an origin only once.
        changed = True
        while changed:
            changed = False
            for (s, d), origins in edges.items():
                if d.startswith("eco:"):
                    continue
                shared = reachable[s] & origins
                if len(shared) < 2:
                    continue
                new = shared - reachable[d]
                if new:
                    reachable[d].update(new)
                    changed = True
        for (s, d), origins in edges.items():
            yield pid, s, d, origins & reachable[s]


def confirm_paths(graph, folder):
    records = [
        (pid, "D:" + s, ("E:" if d.startswith("eco:") else "D:") + d, len(shared))
        for pid, s, d, shared in supported_origins(graph, folder)
    ]
    counts = pl.DataFrame(records, schema=[*list(SCHEMA)[:3], "joint"], orient="row")
    return graph.join(counts, on=list(SCHEMA)[:3], how="left").filter(
        (pl.col("relation") < 3) | (pl.col("joint") >= 2)
    )


PAIR_SAMPLES = ("同名复测", "终点验收", "终点盲测")


def evaluate(graph, scores, hold):
    main = graph.filter((pl.col("relation") != 1) & ~pl.col("source_id").str.starts_with("K:"))
    accepted = edge_keys(main).with_columns(main["core_path"])
    rows = (
        hold.join(
            scores.select(*KEY, "kind", "score", "fold_score"),
            on=KEY,
            how="left",
            validate="1:1",
        )
        .join(accepted.with_columns(pl.lit(True).alias("accepted")), on=KEY, how="left")
        .with_columns(pl.col("accepted").fill_null(False), pl.col("core_path").fill_null(False))
    )
    if rows["fold_score"].null_count() != len(hold) or rows["kind"].null_count():
        raise ValueError("评估样本与训练重叠或候选缺失")
    by_name = hold["sample"][0] in (*PAIR_SAMPLES, "新增盲测", "随机盲测", "单品盲测")
    if by_name:
        # The sample unit is the named endpoint, reachable through any activity.
        pair = ["c", "label"]
        endpoints = scores.filter((pl.col("kind") == 4) & (pl.col("src") != "游戏图案取材"))
        sample = hold.join(endpoints.select(*KEY, "label"), on=KEY)
        same = endpoints.join(sample, on=pair, how="semi")
        if same["fold_score"].null_count() != len(same) or sample.unique(pair).height != len(hold):
            raise ValueError("复测存在训练内同名终点或重复抽样")
        predicted = (
            same.join(accepted, on=KEY, how="left")
            .group_by(pair)
            .agg(
                pl.col("score").max(),
                pl.col("core_path").is_not_null().any().alias("accepted"),
                pl.col("core_path").fill_null(False).any(),
            )
        )
        rows = sample.join(predicted, on=pair, validate="1:1").with_columns(pl.lit(4).alias("kind"))
    for i in [4] if by_name else [0, 2, 3, 4]:
        part = rows.filter(pl.col("kind") == i) if i else rows
        if part.is_empty():
            continue
        y = part["y"].to_numpy()
        for tag, pred in [
            ("分类", part["score"].to_numpy() >= cutoff(part["kind"].to_numpy())),
            ("入表", part["accepted"].to_numpy()),
            ("高置信路径", part["core_path"].to_numpy()),
        ]:
            print(
                i,
                tag,
                len(part),
                y.sum(),
                pred.sum(),
                (y * pred).sum(),
                np.round(
                    [
                        *precision_recall_fscore_support(y, pred, average="binary", zero_division=0)[:3],
                        np.mean(y == pred),
                    ],
                    4,
                ),
            )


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


def export_csv(store, links, path, folder):
    with store.connect() as db:
        names = pl.DataFrame(
            db.execute("""
            SELECT phenomenon_id, source_id, target_id, phenomenon, origin, destination,
                   relationship, dependence, domain, level, category, entity_type, source_key FROM culture_economic_network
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
                "经济类别",
                "记录类型",
                "来源标识",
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
    keys = edge_keys(view)
    samples = keys.join(
        pl.read_parquet(folder / "hits" / "examples.parquet"),
        on=KEY,
        how="left",
        maintain_order="left",
    )
    view = view.with_columns(samples["bvid"], samples["example"])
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
        pl.col("joint").alias("同源可达来源数"),
        pl.col("bvid").alias("示例稿件"),
        pl.col("example").str.replace_all(r"[\r\n]+", " ").str.replace(r"^([=+@-])", "'$1").alias("示例标题"),
        pl.col("confidence").round(6).alias("关系置信度"),
        pl.when(pl.col("relation") == 1)
        .then(pl.lit("目录归属"))
        .when(pl.col("source_id").str.starts_with("K:"))
        .then(pl.lit("变体细分"))
        .when(pl.col("fold_score").is_not_null())
        .then(pl.lit("训练内"))
        .otherwise(pl.lit("模型外推"))
        .alias("判定来源"),
        pl.when(pl.col("core_path")).then(pl.lit("是")).otherwise(pl.lit("否")).alias("高置信路径"),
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
        "经济类别",
        "记录类型",
        "来源标识",
        "phenomenon_id",
        "source_id",
        "target_id",
    ).write_csv(path, include_bom=True)


def build(folder, c, e, store, export=None, *, context=True):
    labels = pl.read_csv(ROOT / "analysis/culture_links_supervision.csv").fill_null("")
    a = prepare(aggregate(folder, e), c, e)
    a = a.join(
        pl.read_parquet(folder / "hits" / "examples.parquet").select(*KEY, "example"),
        on=KEY,
        how="left",
        maintain_order="left",
    )
    scores = fit(identity_scores(a, e, folder), c, e, labels, context=context)
    links = assemble(scores, c, e, folder)
    # Score the reliable subset on complete paths, without substituting a different set of labels.
    high = confirm_paths(
        links.select(*SCHEMA).filter(
            (pl.col("confidence") >= 0.85)
            & (pl.col("relation") > 1)
            & ~pl.col("source_id").str.starts_with("K:")
        ),
        folder,
    )
    links = links.join(
        high.select(*list(SCHEMA)[:3], pl.lit(True).alias("core_path")),
        on=list(SCHEMA)[:3],
        how="left",
    ).with_columns(pl.col("core_path").fill_null(False))
    tests = pl.read_csv(ROOT / "analysis/culture_links_evaluation.csv").fill_null("")
    if labels.join(tests, on=KEY, how="semi").height:
        raise ValueError("训练与评估样本重复")
    for name, samples in [("候选边", ("最终", "独立复测")), ("同名终点", PAIR_SAMPLES)]:
        pool = tests.filter(pl.col("sample").is_in(samples))
        for key, part in pool.partition_by("sample", as_dict=True).items():
            print("留出评估", key)
            evaluate(links, scores, part)
        print("合并留出评估", name)
        evaluate(links, scores, pool)
    for name in ("单品盲测", "新增盲测", "随机盲测", "传递盲测"):
        sample = tests.filter(pl.col("sample") == name)
        if sample.height:
            print("留出评估", name)
            evaluate(links, scores, sample)
    # These strata were sampled after prediction, so only precision is estimable.
    reviewed = tests.filter(pl.col("sample").is_in(["一般抽查", "高置信抽查", "稀少领域抽查"]))
    admitted = reviewed.join(edge_keys(links), on=KEY, how="semi")
    print("入表抽查", admitted.group_by("sample").agg(pl.len(), pl.col("y").sum()).sort("sample").rows())
    # The diagnostic draw also contains names that had no demand candidate.
    outside = tests.filter(pl.col("src") == "__outside__").join(
        e.select(pl.col("economic_id").alias("dst"), pl.col("name").alias("label")), on="dst", validate="m:1"
    )
    terminals = scores.filter((pl.col("kind") == 4) & (pl.col("src") != "游戏图案取材"))
    for tag, subset in outside.partition_by("sample", as_dict=True).items():
        print(
            tag,
            "样本、正例、被召回",
            len(subset),
            subset["y"].sum(),
            subset.join(terminals, on=["c", "label"], how="semi").height,
        )
    graph = links.select(*SCHEMA)
    audit(graph, c, e)
    if not context:
        return
    path = store.links_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        graph.write_parquet(staged, compression="zstd")
        staged.replace(path)
    if export:
        export_csv(store, links, export, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="中文查阅表 CSV")
    parser.add_argument("--without-context", action="store_true", help="去掉语境监督，只评价，不改正式表")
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
        build(folder, c, e, store, args.export, context=not args.without_context)
