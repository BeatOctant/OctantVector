"""絞り込みで母集団を決める（契約1 の「絞り込み」）。項目は common/filters.py の登録簿（REGISTRY）にあり、ここは
項目の keep に渡す ctx を作って、使う値ごとのマスクをかけ合わせるだけ。

population(db, hist, used, p, today, seed_row, game_sets) は、使う値（common.filters.merge の結果）から、母集団に入る譜面の行のマスクと、
実力の範囲（player.outOfRange が exclude のときの skill.ceilings。なければ {}）を返す。
"""
import numpy as np

from ..common.filters import DB, REGISTRY, neutral
from . import skill as skill_mod


class Context:
    """項目の keep が使うもの: DB、履歴、params、今日、譜面の数と、マップの値を譜面に広げる道具。"""

    def __init__(self, db, hist, p, today, seed_row=None, game_sets=None):
        self.db, self.hist, self.p, self.today = db, hist, p, today
        self.seed_row = seed_row  # 起点の譜面の行（なければ None）。values の "seed" の値が使う
        self.game_sets = game_sets or {}  # 要求の `gameSets`（{id: [hash]}）。game の項目が使う
        self.chart_map = db.chart_map_array()
        self.on_map = self.chart_map >= 0
        self.chart_count = len(self.chart_map)
        self.caps = {}

    def by_map(self, mask_of_maps):
        """マップの行のマスクを譜面の行のマスクにする（マップのない譜面は外す）。"""
        out = np.zeros(self.chart_count, bool)
        out[self.on_map] = mask_of_maps[self.chart_map[self.on_map]]
        return out

    def members(self, hashes):
        """hash の集まりをマップの行のマスクにする（DB にない hash は飛ばす）。"""
        m = np.zeros(len(self.db.hashes), bool)
        m[[self.db.pos[h] for h in hashes if h in self.db.pos]] = True
        return m

    def map_values(self, values):
        """{hash: 値} をマップの行の配列にしたもの（ないところは NaN）。"""
        out = np.full(len(self.db.hashes), np.nan)
        for h, v in values.items():
            n = self.db.pos.get(h)
            if n is not None:
                out[n] = v
        return out

    def ceilings(self):
        return skill_mod.ceilings(self.db, self.hist, self.p)


def population(db, hist, used, p, today, seed_row=None, game_sets=None):
    ctx = Context(db, hist, p, today, seed_row, game_sets)
    charts = ctx.on_map.copy()
    for fid, value in used.items():
        item = REGISTRY.get(fid)
        if item is None or value == neutral(item.type):
            continue
        if item.source == DB and fid not in db.filter_values:
            continue  # この DB が出していない項目（一覧にないので merge が無視している）
        charts &= item.keep(ctx, value)
    return charts, ctx.caps
