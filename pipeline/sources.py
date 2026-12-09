"""Single source of truth for every raw input. Edit here only.

URL templates: {ym}=YYYYMM, {fy}=fiscal year (Apr–Mar), {y}=calendar year, {ymd}=YYYYMMDD.
Attribution (required by the publishers): 各一般送配電事業者「エリア需給実績」等、
日本卸電力取引所（JEPX）。JEPX: 出所明示のうえ利用可、トップページ以外へのリンク不可。
"""

# Daily series start (first month fetched).  The typical-day window is chosen
# automatically: the latest 12 calendar months complete for all 9 areas.
DAILY_START = "2025-11"

AREAS = {
    # code: (name_ja, name_en, frequency_Hz)
    "01": ("北海道", "Hokkaido", 50), "02": ("東北", "Tohoku", 50), "03": ("東京", "Tokyo", 50),
    "04": ("中部", "Chubu", 60), "05": ("北陸", "Hokuriku", 60), "06": ("関西", "Kansai", 60),
    "07": ("中国", "Chugoku", 60), "08": ("四国", "Shikoku", 60), "09": ("九州", "Kyushu", 60),
    "10": ("沖縄", "Okinawa", 60),
}

# T1: エリア需給実績 (fuel-level, 30-min MW). Monthly CSV, most TSOs update intra-day.
AREA_BALANCE = {
    "01": "https://www.hepco.co.jp/network/con_service/public_document/supply_demand_results/csv/eria_jukyu_{ym}_01.csv",
    "02": "https://setsuden.nw.tohoku-epco.co.jp/common/demand/eria_jukyu_{ym}_02.csv",
    "03": "https://www.tepco.co.jp/forecast/html/images/eria_jukyu_{ym}_03.csv",
    "04": "zip:https://powergrid.chuden.co.jp/denki_yoho_content_data/eria_jukyu_{fy}.zip",
    "05": "https://www.rikuden.co.jp/nw/denki-yoho/csv/eria_jukyu_{ym}_05.csv",
    "06": "https://www.kansai-td.co.jp/interchange/denkiyoho/area-performance/eria_jukyu_{ym}_06.csv",
    "07": "https://www.energia.co.jp/nw/jukyuu/sys/eria_jukyu_{ym}_07.csv",
    "08": "https://www.yonden.co.jp/nw/supply_demand/csv/eria_jukyu_{ym}_08.csv",
    "09": "https://www.kyuden.co.jp/td_area_jukyu/csv/eria_jukyu_{ym}_09.csv",
    "10": None,  # Okinawa: HTTP 403 to automated clients; manual files in raw/area_balance/10/
}

# T2: Chubu daily 系統の需給に関する情報 (demand, total generation, wind+solar; kWh per 30 min).
#     Validated vs T1 (Oct 2026): demand identical; VRE diff mean 2.7 MW;
#     (demand − generation) vs interconnector: r = 0.998, bias +78.5 MW, |err| P95 170 MW.
CHUBU_KEITO = "https://powergrid.chuden.co.jp/denki_yoho_content_data/download_csv/{ym}_keito.zip"

# T3: Tohoku hourly demand (万kW), calendar-year file. Demand only.
TOHOKU_JUYO = "https://setsuden.nw.tohoku-epco.co.jp/common/demand/juyo_{y}_tohoku.csv"

# JEPX (public download form; fiscal-year files, 48 slots/day, 円/kWh 税抜)
JEPX = {
    "spot":     {"dir": "spot_summary", "file": "spot_summary_{fy}.csv", "page": "spot"},
    "intraday": {"dir": "intraday", "file": "intraday_{fy}.csv", "page": "intraday"},
}
JEPX_URL = "https://www.jepx.jp/_download.php"
JEPX_REFERER = "https://www.jepx.jp/electricpower/market-data/{page}/"

# Plant registry (display layer only)
UNIT_REGISTRY = {
    "02": "https://setsuden.nw.tohoku-epco.co.jp/common/demand/bghatsu_02_{ymd}.csv",
    "04": "https://powergrid.chuden.co.jp/ippan/bghatsu_04_{ymd}.csv",
    "06": "https://www.kansai-td.co.jp/interchange/denkiyoho/each-unit/bghatsu_06_{ymd}.csv",
    "07": "https://www.energia.co.jp/nw/jukyuu/sys/bghatsu_07_{ymd}.csv",
    "09": "https://www.kyuden.co.jp/td_area_jukyu/csv/bghatsu_09_{ymd}.csv",
}
UNIT_REGISTRY_DATE = "20261207"

STATIC = {
    "plants/gppd_jpn.csv": ("https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database/global_power_plant_database.csv",
                            "WRI Global Power Plant Database v1.3 (CC BY 4.0), filtered country==JPN"),
    "plants/wikidata_jp_powerplants.csv": ("https://query.wikidata.org/sparql",
                                           "Wikidata SPARQL (CC0): instances of power station (Q159719) in Japan with P625"),
    "geo/japan.geojson": ("https://raw.githubusercontent.com/dataofjapan/land/master/japan.geojson",
                          "dataofjapan/land prefecture polygons"),
}
