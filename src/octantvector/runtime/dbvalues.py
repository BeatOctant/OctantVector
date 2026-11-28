"""DB の値をそのまま返す口（契約1 の charts と count）。推薦はしない: 表示のためのもので、呼ぶ側は並べ替えや推薦の
判断に使わない。

charts(db, hashes)   渡した hash ごとの、DB にあるマップの作者のアカウントと譜面ごとの値
count(db, filters)   db の絞り込みに合うマップと譜面の数
"""
import math

import numpy as np

from ..common import charts as chartids
from ..common.filters import DB as DB_SOURCE, catalog, merge
from .filters import population

# 譜面ごとに返す数の列: (charts.parquet の列, 戻り値の名前)。DB にない列の項目は省く
CHART_NUMBERS = (("nps", "nps"), ("nps_peak", "npsPeak"), ("njs", "njs"), ("njs_play", "njsPlay"), ("jd", "jd"),
                 ("reaction_s", "reactionS"))
MAPPERS = "db.mapper"
MODS = "db.mods"


def _charts_of_maps(db):
    """マップの行ごとの譜面の行（charts.parquet の順）。DB ごとに一度だけ作る。"""
    cache = db.__dict__.get("_charts_of_maps")
    if cache is None:
        cache = [[] for _ in db.hashes]
        for row, m in enumerate(db.chart_map_array()):
            if m >= 0:
                cache[m].append(row)
        db.__dict__["_charts_of_maps"] = cache
    return cache


def _number(x):
    x = float(x)
    return x if math.isfinite(x) else None  # JSON は NaN と inf を書けない。値がないのと同じく null にする


def _chart(db, row):
    _, characteristic, difficulty = chartids.split(db.chart_keys[row])
    out = {"characteristic": characteristic, "difficulty": difficulty, "playStyle": db.play_styles[row]}
    for column, name in CHART_NUMBERS:
        if column in db.chart_metrics:
            out[name] = _number(db.chart_metrics[column][row])
    # mods と mapper_ids は絞り込みでだけ読む列なので、マニフェストが宣言して open_db が読んだときだけある
    if MODS in db.filter_values:
        mods = db.filter_values[MODS][row]
        out["mods"] = None if mods is None else list(mods)
    return out


def charts(db, hashes):
    """契約1 の charts。hash は大文字・小文字を問わない。DB の maps.parquet にない hash は unknown に入れ、旧版
    （superseded）を現行版の値で代用しない（遊んだのはその版なので）。同じ hash を 2 度渡せば 2 度返す。"""
    by_map = _charts_of_maps(db)
    mappers = db.filter_values.get(MAPPERS)
    maps, unknown = [], []
    for h in hashes:
        h = h.lower()
        m = db.pos.get(h)
        if m is None:
            unknown.append(h)
            continue
        item = {"hash": h}
        if mappers is not None:
            item["mappers"] = list(mappers[m] or ())
        item["charts"] = [_chart(db, row) for row in by_map[m]]
        maps.append(item)
    return {"dbVersion": db.version, "maps": maps, "unknown": unknown}


def count(db, filters):
    """契約1 の count。`filters` は params.filters と同じ形で、その DB の db の絞り込みだけを使う。player の id、一覧に
    ない id、形の合わない値、起点がないので働かない sameAsSeed は止めずに ignoredFilters に入れる。"""
    listed = [f for f in catalog(db.manifest) if f["source"] == DB_SOURCE]
    used, ignored, _ = merge(listed, filters, None)
    unseeded = [k for k, v in used.items() if isinstance(v, dict) and "sameAsSeed" in v]
    for k in unseeded:
        del used[k]
    keep, _ = population(db, None, used, None, None)
    chart_map = db.chart_map_array()
    return {"dbVersion": db.version, "maps": int(np.unique(chart_map[keep]).size), "charts": int(keep.sum()),
            "ignoredFilters": sorted(ignored + unseeded)}
