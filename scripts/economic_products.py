"""Observed mainland retail sales for published product classes."""

import httpx

from scripts.economic_services import published_retail, retail_reports


CATEGORY = "products"
SOURCE = "nbs_goods_retail"
PRODUCTS = {
    "粮油、食品类": "grain-oil-food", "饮料类": "beverages", "烟酒类": "tobacco-alcohol",
    "服装、鞋帽、针纺织品类": "clothing-footwear-textiles", "化妆品类": "cosmetics",
    "金银珠宝类": "jewelry", "日用品类": "daily-goods", "体育、娱乐用品类": "sports-entertainment",
    "家用电器和音像器材类": "home-appliances-av", "中西药品类": "medicines",
    "文化办公用品类": "culture-office", "家具类": "furniture", "通讯器材类": "communications",
    "石油及制品类": "petroleum", "汽车类": "vehicles", "建筑及装潢材料类": "construction-decoration",
    "书报杂志类": "books-newspapers-magazines", "电子出版物及音像制品类": "electronic-publications-av",
    "机电产品及设备类": "mechanical-electrical-equipment", "五金、电料类": "hardware-electrical",
    "煤炭及制品类": "coal", "种子、饲料类": "seeds-feed", "棉麻类": "cotton-hemp",
}


def collect(store, sources):
    available = {
        source for source, config in store.tables[CATEGORY]["sources"].items() if config["enabled"]
    }
    requested = sources or {SOURCE}
    if unknown := requested - available:
        raise ValueError(f"未知或未启用的商品数据源：{', '.join(sorted(unknown))}")
    if SOURCE in requested:
        collect_nbs(store)
    if paid := requested - {SOURCE}:
        from scripts.economic_kleardata import collect as collect_kleardata

        collect_kleardata(store, paid)


def collect_nbs(store):
    with httpx.Client(timeout=16, follow_redirects=True) as client:
        reports = retail_reports(store, client)
        total = 0
        for observed, url in sorted(reports.items()):
            key = observed.isoformat()
            if store.is_done(CATEGORY, SOURCE, key):
                continue
            try:
                response = client.get(url)
                response.raise_for_status()
                batches = {}
                for label, frequency, day, value in published_retail(response.text, observed.year, observed.month):
                    label = label.lstrip("#＃")
                    product = PRODUCTS.get(label)
                    if product:
                        batches.setdefault(frequency, []).append({
                            "entity_id": f"products:nbs-retail-{product}", "name": label,
                            "category": "大陆限额以上单位商品零售", "date": day,
                            "sales_amount": float(value * 100_000_000),
                        })
                if batches:
                    total += sum(store.write(CATEGORY, SOURCE, frequency, rows) for frequency, rows in batches.items())
                    store.mark_done(CATEGORY, SOURCE, [key])
            except (httpx.HTTPError, ValueError) as exc:
                print(f"{SOURCE} {observed}：{exc}", flush=True)
        print(f"{SOURCE} 写入 {total:,} 条", flush=True)
