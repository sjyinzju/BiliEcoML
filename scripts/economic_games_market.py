"""China App Store estimates from numeric report extracts and a daily Qimai archive."""

from bisect import bisect_right
from collections import defaultdict
from csv import DictReader
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from io import StringIO

import httpx
import yaml

from scripts.database import ROOT


QIMAI_SOURCE = "qimai_cn_iphone"
DIANDIAN_SOURCE = "diandian_cn_appstore"
QINGCI_SOURCE = "qingci_cn_game_filings"
QIMAI_ARCHIVE = "https://derkein.github.io/gacha-tracker-/data/qimai_daily/"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
DAY = timedelta(days=1)
SCALE = {"CNY_1K": 1_000, "CNY_10K": 10_000, "CNY_100M": 100_000_000,
         "USD": 1, "USD_10K": 10_000, "COUNT": 1, "COUNT_1K": 1_000, "COUNT_10K": 10_000}


class YuanRates:
    def __init__(self, client, first, last):
        response = client.get(FRED, params={
            "id": "DEXCHUS", "cosd": str(first - 10 * DAY), "coed": str(last),
        })
        response.raise_for_status()
        rates = [(date.fromisoformat(row["observation_date"]), Decimal(row["DEXCHUS"]))
                 for row in DictReader(StringIO(response.text)) if row["DEXCHUS"] not in {"", "."}]
        self.dates, self.rates = zip(*rates)
        months = defaultdict(list)
        for day, rate in rates:
            months[day.replace(day=1)].append(rate)
        self.month_rates = {month: sum(values) / len(values) for month, values in months.items()}

    def yuan(self, amount, observed, frequency):
        if frequency in {"daily", "weekly"}:
            length = 1 if frequency == "daily" else 7
            rates = [self.rates[bisect_right(self.dates, observed + offset * DAY) - 1]
                     for offset in range(length)]
            rate = sum(rates) / length
        else:
            rate = self.month_rates[observed]
        return float((Decimal(str(amount)) * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def game_row(key, game, observed, metric, label):
    return {"entity_id": f"games:{key}", "name": game["name"], "date": observed,
            "release_date": game.get("release_date"),
            "category": f'{game["category"]}／{label}', **metric}


def market_config():
    return yaml.safe_load((ROOT / "configs/economic_games_market.yaml").read_text(encoding="utf-8"))


def collect_qimai(store, client):
    config = market_config()
    games = config["games"]
    rates = YuanRates(client, store.start, store.end)
    collect_market_reports(store, games, config["qimai_reports"], QIMAI_SOURCE,
                           "七麦中国区iPhone券商月报估算", rates)

    for key, game in games.items():
        archive = game.get("archive")
        if archive is None or (store.objects and f"games:{key}" not in store.objects):
            continue
        try:
            document = client.get(f"{QIMAI_ARCHIVE}{archive}.json")
            document.raise_for_status()
            data = document.json()
            checkpoint = f'daily:{document.url}:{data["updated"]}'
            if store.is_done("games", QIMAI_SOURCE, checkpoint):
                continue
            if (data["game"], data["country"], data["device"], data["currency"], data["source"]) != (
                archive, "cn", "iphone", "USD", "qimai pred/revenue",
            ):
                raise ValueError("归档区域、设备、币种或指标口径变更")
            first, last = date.fromisoformat(data["first"]), date.fromisoformat(data["last"])
            if (last - first).days + 1 != len(data["daily"]):
                raise ValueError("归档日期与日度数组长度不匹配")
            rows = []
            for offset, amount in enumerate(data["daily"]):
                observed = first + offset * DAY
                if store.start <= observed <= store.end and amount is not None and amount > 0:
                    revenue = rates.yuan(amount, observed, "daily")
                    rows.append(game_row(key, game, observed, {"revenue": revenue}, "七麦中国区iPhone日收入估算"))
            count = store.write("games", QIMAI_SOURCE, "daily", rows)
            store.mark_done("games", QIMAI_SOURCE, [checkpoint])
            print(f'{QIMAI_SOURCE} {game["name"]} {first}–{last} {data["updated"]} 入库 {count} 条', flush=True)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            print(f'{QIMAI_SOURCE} {game["name"]}：{error}', flush=True)


def collect_diandian(store, client):
    config = market_config()
    collect_market_reports(store, config["games"], config["diandian_reports"],
                           DIANDIAN_SOURCE, "点点中国大陆App Store估算")


def collect_qingci(store, client):
    config = market_config()
    collect_market_reports(store, config["games"], config["qingci_filings"],
                           QINGCI_SOURCE, "青瓷游戏中国大陆经营披露")


def collect_market_reports(store, games, reports, source, label, rates=None):
    periods = defaultdict(list)
    for report in reports:
        frequency = report.get("frequency", "monthly")
        observed = report.get("period_start") or date.fromisoformat(report["month"] + "-01")
        period_end = report.get("period_end", observed)
        if frequency == "weekly" and (observed.weekday() != 0 or period_end - observed != 6 * DAY):
            raise ValueError(f"周报统计期应为完整自然周 {report['url']}")
        if store.start <= observed <= period_end <= store.end:
            periods[frequency, observed].append(report)
    for (frequency, observed), pages in periods.items():
        checkpoints = [f'report:{frequency}:{observed}:{report["version"]}:{report["url"]}#page={report["page"]}'
                       for report in pages]
        if all(store.is_done("games", source, checkpoint) for checkpoint in checkpoints):
            continue
        by_game = defaultdict(dict)
        for report in pages:
            for field, unit, values in report["metrics"]:
                for key, amount in values.items():
                    value = Decimal(str(amount)) * SCALE[unit]
                    if unit in {"USD", "USD_10K"}:
                        value = rates.yuan(value, observed, frequency)
                    by_game[key][field] = int(value) if field == "downloads" else float(value)
        scope = "七麦中国区iPhone周收入及下载估算" if frequency == "weekly" and source == QIMAI_SOURCE else label
        rows = [game_row(key, games[key], observed, metrics, scope)
                for key, metrics in by_game.items()]
        count = store.write("games", source, frequency, rows)
        store.mark_done("games", source, checkpoints)
        print(f"{source} {frequency} {observed} 入库 {count} 条", flush=True)
