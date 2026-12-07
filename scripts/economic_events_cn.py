"""Mainland match attendance matched to the Chinese league's fixture IDs."""

import csv
from collections import defaultdict
from datetime import date
from io import StringIO
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unicodedata import normalize

import httpx


FBREF_ARCHIVE = (
    "https://github.com/JaseZiv/worldfootballR_data/releases/download/match_results/CHN_match_results.rds"
)
LEAGUE_CODES = ("CSL", "CL1", "CL2", "C21")
VENUES = {
    "工人体育场": "北京", "梭鱼湾": "大连", "金州体育场": "大连", "普湾体育场": "大连",
    "上海体育场": "上海", "浦东足球场": "上海", "虹口足球场": "上海", "上汽浦东": "上海",
    "五粮液文化体育中心": "成都", "凤凰山": "成都", "双流体育中心": "成都", "龙泉驿": "成都",
    "泰达足球场": "天津", "泰达体育场": "天津", "滨海体育场": "天津", "海河教育园": "天津",
    "天河体育场": "广州", "越秀山": "广州",
    "宝安": "深圳", "龙岗大运": "深圳", "大运中心": "深圳",
    "奥体中心体育场": None, "济南奥体": "济南", "鲁能大球场": "济南",
    "黄龙体育中心": "杭州", "湖州奥体": "湖州", "拱墅区": "杭州", "临平体育中心": "杭州",
    "五华奥体": "梅州", "五华惠堂": "梅州", "惠堂体育场": "梅州", "肇庆新区": "肇庆",
    "赣州全民健身中心": "赣州", "光谷国际": "武汉", "汉口文体": "武汉", "塔子湖": "武汉",
    "东西湖": "武汉", "沧州体育场": "沧州", "裕彤国际": "石家庄", "西海岸大学城": "青岛",
    "青春足球场": "青岛", "国信体育": "青岛", "即墨创智": "青岛", "淄博市体育中心": "淄博",
    "如皋奥体": "南通", "江阴市体育中心": "无锡", "昆山体育中心": "苏州",
    "昆山奥体": "苏州", "苏州市体育中心": "苏州", "香河国家足球训练基地": "廊坊",
    "云南玉昆高原": "玉溪", "高原体育运动中心": "玉溪", "长春体育场": "长春",
    "南岭体育场": "长春",  "丰台体育中心": "北京",
    "石景山体育场": "北京", "高新体育中心": None, "笕桥": "杭州", "江宁足球": "南京",
    "龙兴足球场": "重庆", "铜梁龙体育场": "重庆", "涪陵体育场": "重庆",
    "铁西体育场": "沈阳", "五里河": "沈阳", "奥林匹克体育中心体育场": None,
    "贺龙体育场": "长沙", "贺龙体育中心": "长沙", "袁家岗": "重庆", "南湖体育场": None,
    "三水人民体育场": "佛山", "佛山三水": "佛山", "平果市体育场": "百色", "平果体育场": "百色",
    "龙泉中学": None, "渭南市体育中心": "渭南", "渭南体育中心": "渭南",
    "金山体育场": "上海", "源深体育": "上海", "上海金山": "上海", "佛山世纪莲": "佛山",
    "仲恺体育馆": "惠州", "瑞昌市体育公园": "九江", "定南足球训练基地": "赣州",
}
ADDITIONAL_CITIES = (
    "百色", "赣州", "廊坊", "沧州", "梅州", "桂林", "铜陵", "宿州", "丽水", "宜春", "六盘水", "银川",
    "毕节", "曲靖", "铜仁", "菏泽", "徐州", "大同", "玉溪", "泉州", "日照", "无锡", "揭阳",
    "晋江", "西双版纳", "儋州", "惠州", "湘潭", "岳阳", "黔南", "漳州", "上饶", "无锡", "廊坊",
)
CLUB_ALIASES = {
    "beijingfc": "beijingguoan", "beijingguoan": "beijingguoan",
    "chengdurongcheng": "rongcheng", "wuhanthreetowns": "wuhan3towns",
    "shanghaishenhua": "shanghaishen", "shanghaigreenlandshenhua": "shanghaishen",

    "shanghaisipg": "shanghaiport", "shenzhenxinpengcheng": "shenzhenpeng",
    "sichuanjiuniu": "shenzhenpeng", "shenzhenpengcity": "shenzhenpeng",
    "dalianprofessional": "dalianpro", "dalianyifang": "dalianpro",
    "guangzhouevergrande": "guangzhou", "guangzhouevergrandetaobao": "guangzhou",
    "guangzhoucity": "guangzhoucity", "guangzhourf": "guangzhoucity",
    "hebeichinafortune": "hebei", "henanjianye": "henan", "henansongshanlongmen": "henan",
    "jiangsunanjing": "jiangsu", "jiangsusuning": "jiangsu", "jiangsu": "jiangsu",
    "shandongluneng": "shandongtaishan", "shandongtaishan": "shandongtaishan",
    "qingdaohainiu": "qingdaoha",
    "qingdaohuanghai": "qingdao", "shijiazhuangeverbright": "cangzhoumighty",
    "cangzhoumightylions": "cangzhoumighty", "tianjinteda": "tianjinjinmen",
    "tianjinjinmentiger": "tianjinjinmen", "tianjinjinmentigers": "tianjinjinmen",
    "wuhanzall": "wuhanyangtze", "wuhanyangtzeriver": "wuhanyangtze",
    "hangzhougreentown": "zhejiang", "zhejiangprofessional": "zhejiang",
    "zhejianggreentown": "zhejiang", "qingdaowestcoast": "qingdaowestcoast",
}


def venue_city(venue):
    from scripts.economic_services import CITY_CODES

    combined = sorted(set(CITY_CODES) | set(ADDITIONAL_CITIES), key=lambda n: (-len(n), n))
    city = next((city for city in combined if venue.startswith(city)), None)
    return city or next((city for marker, city in VENUES.items() if city and marker in venue), None)


def fixtures(store, client, competitions=LEAGUE_CODES):
    from scripts.economic_events import CFL, get

    for competition in competitions:
        try:
            seasons = get(client, CFL + "tournaments", params={"competition_code": competition}).json()["data"]["dataList"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            print(f"中足联赛历 {competition}：{exc}", flush=True)
            continue
        for season in seasons:
            year = season["name"]
            if not year.isdecimal() or not store.start.year <= int(year) <= store.end.year:
                continue
            if store.years and int(year) not in store.years:
                continue
            params = {
                "tournament_calendar_id": season["id"], "competition_code": competition,
                "contestant_id": "", "week": "", "stage_id": "", "curPage": 1, "pageSize": 999,
            }
            try:
                data = get(client, CFL + "matches/page", params=params).json()["data"]
                games = data["dataList"]
                if len(games) != int(data.get("count", len(games))):
                    raise ValueError("赛历分页数量不一致")
                played = [m for m in games if m.get("match_status") == "Played" and m.get("local_date")]
                yield competition, season, played
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                print(f"中足联赛历 {competition} {year}：{exc}", flush=True)


def cf_event(match, **observation):
    from scripts.economic_events import event_row

    day = date.fromisoformat(match["local_date"])
    name = f"{match['competition_name']} {match['home_contestant_name']}－{match['away_contestant_name']}"
    return event_row(f"cfl-{match['id']}", name, "足球赛事",
                     venue_city(match.get("venue_long_name") or ""), day, day, **observation)


def rscript_path():
    path = shutil.which("Rscript")
    if path:
        return path
    install = Path(os.environ.get("ProgramFiles", "")) / "R"
    candidates = sorted(install.glob("R-*/bin/Rscript.exe"), reverse=True) if os.name == "nt" else []
    if not candidates:
        raise FileNotFoundError("读取 worldfootballR RDS 需要本机 Rscript")
    return str(candidates[0])


def load_results(store, client):
    response = client.get(FBREF_ARCHIVE)
    response.raise_for_status()
    store.state_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="football-", dir=store.state_dir) as directory:
        asset = Path(directory) / "matches.rds"
        asset.write_bytes(response.content)
        command = (
            'a <- readRDS("matches.rds"); '
            'a <- subset(a, Country == "CHN" & Tier == "1st" & !is.na(Attendance) & '
            '!is.na(HomeGoals) & !is.na(AwayGoals) & Season_End_Year >= 2020); '
            'write.csv(a[, c("Season_End_Year", "Wk", "Date", "Home", "HomeGoals", '
            '"Away", "AwayGoals", "Attendance", "Venue")], "matches.csv", row.names=FALSE, fileEncoding="UTF-8", na="")'
        )
        subprocess.run([rscript_path(), "--vanilla", "-e", command], cwd=directory, check=True, capture_output=True)
        contents = (Path(directory) / "matches.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(StringIO(contents)))


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", normalize("NFKC", name).lower()).removesuffix("footballclub").removesuffix("fc")


def club(name):
    key = normalize_name(name)
    return CLUB_ALIASES.get(key, key)


def match_attendance(store, client, games_by_season):
    from scripts.economic_events import CATEGORY

    source = "cfl_fbref_attendance"
    file_rows = load_results(store, client)
    for competition, season, games in games_by_season:
        year = int(season["name"])
        key = f"match-v2:{competition}:{year}"
        if competition != "CSL" or store.is_done(CATEGORY, source, key):
            continue
        archive = [r for r in file_rows if int(r["Season_End_Year"]) == year]
        if not archive:
            continue
        by_score = defaultdict(list)
        for game in games:
            values = (game["local_date"], str(game.get("ft_home_score")), str(game.get("ft_away_score")))
            by_score[values].append(game)
        rows = {}
        for row in archive:
            signature = row["Date"], row["HomeGoals"], row["AwayGoals"]
            candidates = by_score[signature]
            home, away = club(row["Home"]), club(row["Away"])
            exact = [m for m in candidates if (
                home == club(m.get("home_contestant_name_en") or "")
                and away == club(m.get("away_contestant_name_en") or "")
            )]
            if not exact and row["Venue"]:
                venue = normalize_name(row["Venue"])
                exact = [m for m in candidates if venue == normalize_name(m.get("venue_long_name_en") or "")
                         and (home == club(m.get("home_contestant_name_en") or "")
                              or away == club(m.get("away_contestant_name_en") or ""))]
            if not exact and row["Wk"].isdecimal():
                exact = [m for m in candidates if str(m.get("week")) == row["Wk"]
                         and (home == club(m.get("home_contestant_name_en") or "")
                              or away == club(m.get("away_contestant_name_en") or ""))]
            if len(exact) == 1 and row["Attendance"].isdecimal():
                game = exact[0]
                attended = int(row["Attendance"])
                if game["id"] in rows and rows[game["id"]]["attendance"] != attended:
                    raise ValueError(f"{year} 同场比赛实际观众记录冲突 {game['id']}")
                rows[game["id"]] = cf_event(game, attendance=attended)
        count = store.write(CATEGORY, source, "irregular", rows.values())
        if count:
            store.mark_done(CATEGORY, source, [key])
        print(f"{source} {year} 库存 {len(archive)} 场，匹配 {len(rows)} 场，写入 {count} 场", flush=True)


def enrich(store, client, sources):
    from scripts.economic_events import CATEGORY

    schedule = not sources or "cfl_schedule" in sources
    attendance = not sources or "cfl_fbref_attendance" in sources
    if not (schedule or attendance):
        return
    competitions = LEAGUE_CODES if schedule else ("CSL",)
    seasons = list(fixtures(store, client, competitions))
    if schedule:
        source = "cfl_schedule"
        for competition, season, games in seasons:
            key = f"venue-v2:{competition}:{season['name']}"
            if store.is_done(CATEGORY, source, key):
                continue
            rows = [cf_event(m) for m in games if store.start <= date.fromisoformat(m["local_date"]) <= store.end]
            count = store.write(CATEGORY, source, "irregular", rows)
            if count:
                store.mark_done(CATEGORY, source, [key])
            print(f"{source} {key} 写回 {count} 场，其中 {sum(r['city'] is not None for r in rows)} 场有举办地", flush=True)
    if attendance:
        try:
            match_attendance(store, client, seasons)
        except (httpx.HTTPError, FileNotFoundError, subprocess.CalledProcessError, ValueError) as exc:
            print(f"中超历史入场人数：{exc}", flush=True)
