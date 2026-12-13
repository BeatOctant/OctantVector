"""絞り込み（契約1 の「絞り込み」、契約2 の「絞り込みの項目」）: 推薦の母集団を決める項目と、その値の確かめ方。

推薦は 2 段: 絞り込みで母集団を決め、手札の方法がその中から選ぶ。項目は 1 つずつ Filter の下位クラスにし、`register` で
登録簿（REGISTRY）に入れる（エンコーダの登録と同じ形。2026-11-15）。一覧、値の確かめ、DB の宣言の確かめ、推薦側の計算
（runtime/filters.py の population）はどれも登録簿から引くので、項目を足すときはクラスを 1 つ書いて登録するだけでよい。
プラグインにはまだ開いていない（OctantSpecs open.md V14）。

項目は 3 つの元に分かれ、id の頭に元が付く:
  player.*  プレイヤーとの関係。OctantVector が履歴と実力から毎回計算する（PlayerSet などの keep）
  game.*    ゲーム側の事実（持っているマップなど）。OctantVector には分からないので、集合は呼ぶ側が要求の `gameSets` で
            渡す（GameSet）。渡されなければ絞らず、ignoredFilters に入る（recommend）
  db.*      マップと譜面の属性。配布 DB の列（DbColumn）。DB のマニフェストの `filters` が出す項目を挙げる。意味、列、型、
            単位は契約2 の表で決まり、同じ id はどの DB でも同じ意味
値の形は `type` で決まる:
  set     "exclude"（外す）・"include"（気にしない）・"only"（それだけ）のうち、項目の `modes` にあるもの
  range   {"min", "max"}（数、どちらも任意、両端を含む）。{} は絞らない。min か max があれば値のない行は外す
  values  比べ方（VALUE_OPS のうち項目の `ops` にあるもの）をキーにしたオブジェクト。比べ方の値は文字列の list か "seed"
          （起点の譜面の値。マップの項目なら起点のマップの値）。比べ方を 2 つ以上書けば、すべてを満たす行だけを残す。
            any   どれかを持つ行。値のない行は外す。{"any": []} は何も残さない
            all   すべてを持つ行（ほかの値があってもよい）。{"all": []} は絞らない
            none  どれも持たない行。値のない行は残す。{"none": []} は絞らない
          "seed" の比べ方は、起点に値がなければ絞らない。起点のない要求では値ごと使わない（recommend と count が ignoredFilters に入れる）
絞らない値は `type` で決まる（set は include、ほかは {}）。どの項目も既定は絞らない。
DB を作る側（generation）と推薦側（runtime）が同じ登録簿を使うので、ここに置く。推薦側の計算（keep）は、runtime から
渡される ctx（runtime/filters.py の Context）だけを使い、runtime を import しない。
"""
import math
import numbers

import numpy as np

PLAYER = "player"
GAME = "game"
DB = "db"
UNITS = ("seconds", "days")
SET_MODES = ("exclude", "include", "only")
# values の比べ方。意味を変えずに名前を足して増やす（契約1 のマイナー版）
VALUE_OPS = ("any", "all", "none")
# values の比べ方の値で、起点の値を指すもの
SEED = "seed"

# 登録した項目 {id: Filter}。一覧の並びは登録の順（player の項目、続いて db の項目）
REGISTRY = {}


def register(cls):
    """項目のクラスに付ける。id は元（source）を頭に付け、重ねられない。"""
    item = cls()
    if not isinstance(item.id, str) or item.id.split(".", 1)[0] != item.source or "." not in item.id:
        raise ValueError(f"filter id {item.id!r} does not start with its source {item.source!r}")
    if item.id in REGISTRY:
        raise ValueError(f"filter {item.id} is registered twice")
    if item.type == "set" and not item.modes:
        raise ValueError(f"filter {item.id} is a set without modes")
    if item.unit is not None and item.unit not in UNITS:
        raise ValueError(f"filter {item.id} has an unknown unit {item.unit!r}")
    REGISTRY[item.id] = item
    return cls


def player_items():
    return [f for f in REGISTRY.values() if f.source == PLAYER]


def game_items():
    return [f for f in REGISTRY.values() if f.source == GAME]


def db_items():
    return {f.id: f for f in REGISTRY.values() if f.source == DB}


def neutral(kind):
    """絞らない値。"""
    return "include" if kind == "set" else {}


def _set_mask(mode, member):
    if mode == "exclude":
        return ~member
    if mode == "only":
        return member
    return np.ones(len(member), bool)


def _range_mask(value, x):
    """`x`（float。値のない行は NaN）のうち範囲に入る行。min か max があれば NaN は入らない。"""
    keep = np.ones(len(x), bool)
    if "min" in value:
        keep &= x >= value["min"]
    if "max" in value:
        keep &= x <= value["max"]
    return keep  # NaN との比較は偽なので、値のない行は落ちる


def _held(v):
    """`values` の列の 1 行の値の組（文字列か文字列の list か None）。"""
    return frozenset() if v is None else frozenset(v) if isinstance(v, list) else frozenset([v])


def _held_rows(db, fid, column):
    """`values` の列の行ごとの値の組（frozenset）。DB ごとに一度だけ作る（推薦のたびに全行の組を作らない）。"""
    cache = db.__dict__.setdefault("_held_rows", {})
    if fid not in cache:
        cache[fid] = [_held(v) for v in column]
    return cache[fid]


def uses_seed(value):
    """values の値が起点の値（"seed"）を使うか。起点のない要求では、その値は使えない。"""
    return isinstance(value, dict) and any(v == SEED for v in value.values())


def _values_mask(value, column, seed_held=None):
    """`column`（行ごとの値の組。_held_rows）のうち `value`（比べ方 -> 値の list か "seed"）のすべてに合う行。
    `seed_held` は起点の値の組（"seed" を使うときだけ要る）。起点に値がなければ、その比べ方は絞らない。"""
    keep = np.ones(len(column), bool)
    for op, listed in value.items():
        if listed == SEED:
            if not seed_held:
                continue
            wanted = frozenset(seed_held)
        else:
            wanted = frozenset(listed)
        if op == "any":
            keep &= np.array([bool(v & wanted) for v in column], bool)
        elif op == "all":
            if wanted:
                keep &= np.array([wanted <= v for v in column], bool)
        elif op == "none":
            if wanted:
                keep &= np.array([not (v & wanted) for v in column], bool)
    return keep


class Filter:
    """1 つの絞り込み。下位クラスで id・source・type・label（と modes・unit）を決め、keep を書く。"""
    id = None
    source = None
    type = None
    label = None
    modes = None   # set だけ
    unit = None    # range だけ（UNITS のどれか）
    ops = VALUE_OPS  # values だけ: 使える比べ方

    def listing(self):
        """一覧（契約3 の `Filter`）に出す形。db の項目は catalog が min・max・choices を足す。"""
        out = {"id": self.id, "source": self.source, "type": self.type, "label": self.label}
        if self.modes:
            out["modes"] = list(self.modes)
        if self.unit:
            out["unit"] = self.unit
        if self.type == "values":
            out["ops"] = list(self.ops)
        return out

    def keep(self, ctx, value):
        """母集団に残す譜面の行のマスク（bool の配列。ctx.chart_count 行）。`value` は確かめ済みで、絞らない値ではない。"""
        raise NotImplementedError


class PlayerSet(Filter):
    """マップの集合（履歴から計算する）。外すか、それだけにする。マップを外すと、その譜面をすべて外す。"""
    source = PLAYER
    type = "set"
    modes = SET_MODES

    def maps(self, hist):
        """集合に入るマップの hash。"""
        raise NotImplementedError

    def keep(self, ctx, value):
        return ctx.by_map(_set_mask(value, ctx.members(self.maps(ctx.hist))))


@register
class Known(PlayerSet):
    """遊んだマップ（プレイか印。目標は入れない）。"""
    id = "player.known"
    label = {"en": "Played maps", "ja": "遊んだマップ"}

    def maps(self, hist):
        return hist.known()


@register
class Goal(PlayerSet):
    """目標（好意か Upvote があり、まだクリアしていないマップ）。"""
    id = "player.goal"
    label = {"en": "Goals", "ja": "目標"}

    def maps(self, hist):
        return hist.goals()


@register
class Liked(PlayerSet):
    """好意のマップ（OctantVector 法 4.1）。"""
    id = "player.liked"
    label = {"en": "Liked maps", "ja": "好意のマップ"}

    def maps(self, hist):
        return hist.liked()


@register
class Deleted(PlayerSet):
    id = "player.deleted"
    label = {"en": "Deleted maps", "ja": "削除したマップ"}

    def maps(self, hist):
        return hist.deleted()


@register
class Downvoted(PlayerSet):
    """最後の投票が Downvote のマップ。"""
    id = "player.downvoted"
    label = {"en": "Downvoted maps", "ja": "Downvote したマップ"}

    def maps(self, hist):
        return hist.downvoted()


@register
class DaysSincePlayed(Filter):
    """最後に遊んでからの日数（マップごと）。印だけで遊んでいないマップは無限に古い。印も遊びもないマップは値がない。"""
    id = "player.daysSincePlayed"
    source = PLAYER
    type = "range"
    unit = "days"
    label = {"en": "Days since played", "ja": "最後に遊んでからの日数"}

    def keep(self, ctx, value):
        return ctx.by_map(_range_mask(value, ctx.map_values(ctx.hist.days_since_played(ctx.today))))


@register
class OutOfRange(Filter):
    """実力の範囲の外の譜面（skill.ceilings の上限を超えるか下限を下回る）。値のない譜面は外さない。外したときの範囲は
    ctx.caps に残し、挑戦の狙いが広げても範囲の外へ戻さないのに使う。"""
    id = "player.outOfRange"
    source = PLAYER
    type = "set"
    modes = ("exclude", "include")
    label = {"en": "Outside your range", "ja": "実力の範囲の外"}

    def keep(self, ctx, value):
        keep = np.ones(ctx.chart_count, bool)
        if value != "exclude":
            return keep
        ctx.caps = ctx.ceilings()
        styles = ctx.db.play_style_array()
        for style, cap in ctx.caps.items():
            rows = np.flatnonzero(styles == style)
            for f, (low, top) in cap.items():
                v = ctx.db.chart_metrics[f][rows]
                keep[rows[(v < low) | (v > top)]] = False  # 値のない譜面は残す
        return keep


class GameSet(Filter):
    """ゲーム側の事実のマップの集合。集合は呼ぶ側が要求の `gameSets`（{id: [hash]}）で渡し、ctx.game_sets に入る。外すか、
    それだけにする。マップを外すと、その譜面をすべて外す。集合のない要求では recommend がこの項目を使わない。"""
    source = GAME
    type = "set"
    modes = SET_MODES

    def keep(self, ctx, value):
        return ctx.by_map(_set_mask(value, ctx.members(ctx.game_sets.get(self.id, ()))))


@register
class Installed(GameSet):
    """持っているマップ（OctantPath では曲選択に入っているマップ）。"""
    id = "game.installed"
    label = {"en": "Installed maps", "ja": "持っているマップ"}


class DbColumn(Filter):
    """配布 DB の列（契約2 の「絞り込みの項目」の表）。項目の意味と単位は変えない（変えるなら別の id にする）。
    `rows` は maps か charts、`column` はその表の列、`arrow` は列の parquet の型の名前（pyarrow）。値は open_db が読んで
    db.filter_values に置く。"""
    source = DB
    rows = None
    column = None
    arrow = ()
    order = None  # values だけ: 選択肢の並び（OctantPath の札が回る順）。挙げない値は後ろに名前の順。None なら名前の順
    offers_choices = True  # values だけ: マニフェストに選択肢を挙げるか（CHOICES_MAX 以下のとき）

    def keep(self, ctx, value):
        column = ctx.db.filter_values[self.id]
        if self.type == "values":
            column = _held_rows(ctx.db, self.id, column)
        if self.type == "range":
            keep = _range_mask(value, np.array([np.nan if v is None else float(v) for v in column], np.float64))
        elif self.type == "set":
            keep = _set_mask(value, np.array([bool(v) for v in column], bool))  # 値のない行は偽
        else:
            keep = _values_mask(value, column, self._seed_held(ctx, column) if uses_seed(value) else None)
        return ctx.by_map(keep) if self.rows == "maps" else keep

    def _seed_held(self, ctx, column):
        """起点の譜面（マップの項目なら起点のマップ）の値の組。起点がなければ None。"""
        if ctx.seed_row is None:
            return None
        at = ctx.seed_row if self.rows == "charts" else ctx.chart_map[ctx.seed_row]
        return column[at]


@register
class Length(DbColumn):
    id = "db.length"
    type = "range"
    unit = "seconds"
    rows = "maps"
    column = "duration_s"
    arrow = ("double",)
    label = {"en": "Length", "ja": "長さ"}


@register
class Mods(DbColumn):
    """譜面が使う mod（Chroma、Noodle Extensions、Mapping Extensions、Vivify。BeatSaver のカタログの難易度ごとの印、
    dbformat.MODS）。"""
    id = "db.mods"
    type = "values"
    rows = "charts"
    column = "mods"
    arrow = ("list<element: string>", "list<item: string>")
    label = {"en": "Mods", "ja": "mod"}

    @property
    def order(self):
        from .dbformat import MODS
        return [name for _, name in MODS]


@register
class Ranked(DbColumn):
    """譜面をランクにしているリーダーボード（ScoreSaber、BeatLeader。BeatSaver のカタログのマップの印と難易度ごとの星、
    dbformat.RANKED）。どれかなら any、両方なら all。"""
    id = "db.ranked"
    type = "values"
    rows = "charts"
    column = "ranked"
    arrow = ("list<element: string>", "list<item: string>")
    label = {"en": "Ranked", "ja": "ランク"}

    @property
    def order(self):
        from .dbformat import RANKED
        return [name for _, _, name in RANKED]


@register
class Mapper(DbColumn):
    """譜面の作者の BeatSaver のアカウント（"beatsaver:<id>"。投稿者と、カタログにあれば共作者）。人が多く、名前は DB に
    ないので、マニフェストに選択肢を挙げない（契約2）。"""
    id = "db.mapper"
    type = "values"
    rows = "maps"
    column = "mapper_ids"
    arrow = ("list<element: string>", "list<item: string>")
    label = {"en": "Mapper", "ja": "作者"}
    offers_choices = False


CHOICES_MAX = 64  # `values` の項目の選択肢をマニフェストに挙げる上限（越えれば省く: 作者など）


def declarations(tables):
    """DB を作るとき（契約2 の `filters`）: この OctantVector が知る db の項目のうち、`tables`（{"maps": {列: 行ごとの
    値の list}, "charts": {...}}）に列のあるものの宣言 {id: {"min", "max"} か {"choices"}}。min・max は値のある行から、
    choices は値を並べたもの（多すぎれば省く）。どの項目も出す（出す項目を選ぶ形は、要るまで持たない）。"""
    out = {}
    for fid, f in db_items().items():
        column = tables.get(f.rows, {}).get(f.column)
        if column is None:
            continue
        got = {}
        if f.type == "range":
            xs = [float(v) for v in column if _number(v)]
            if xs:
                got = {"min": min(xs), "max": max(xs)}
        elif f.type == "values":
            values = {x for v in column if v is not None for x in (v if isinstance(v, list) else [v])}
            first = [x for x in (f.order or []) if x in values]
            seen = first + sorted(values - set(first))
            if f.offers_choices and len(seen) <= CHOICES_MAX:
                got = {"choices": seen}
        out[fid] = got
    return out


def _number(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def why_bad_value(item, value):
    """`value` を項目 `item`（一覧の 1 つ）の値として使えない理由。使えれば None。"""
    kind = item["type"]
    if kind == "set":
        if value not in item.get("modes", ()):
            return f"{item['id']} takes one of {item.get('modes')}, got {value!r}"
        return None
    if not isinstance(value, dict):
        return f"{item['id']} takes an object, got {value!r}"
    if kind == "range":
        if set(value) - {"min", "max"}:
            return f"{item['id']} takes min and max only"
        if not all(_number(v) for v in value.values()):
            return f"{item['id']} takes numbers for min and max"
        if "min" in value and "max" in value and value["min"] > value["max"]:
            return f"{item['id']} has min above max"
        return None
    if kind == "values":
        ops = item.get("ops", ())
        if set(value) - set(ops):
            return f"{item['id']} takes the ops {list(ops)}, got {sorted(value)}"
        for v in value.values():
            if v != SEED and (not isinstance(v, list) or not all(isinstance(s, str) for s in v)):
                return f"{item['id']} takes a list of strings or {SEED!r} for each op"
        return None
    return f"{item['id']} has an unknown type {kind!r}"


def catalog(manifest):
    """この DB とこの OctantVector で使える項目の一覧（契約3 の `Filter` の形）: player の項目、game の項目、続いて DB のマニフェストの
    `filters` が出す、この OctantVector が知る db の項目（登録の順）。知らない db の id は出さない（新しい
    OctantVector が足した項目を、古い OctantVector が開いたとき）。マニフェストの min・max・choices を付ける。"""
    out = [f.listing() for f in player_items() + game_items()]
    declared = manifest.get("filters") if isinstance(manifest.get("filters"), dict) else {}
    for fid, f in db_items().items():
        if fid not in declared:
            continue
        got = declared[fid] if isinstance(declared[fid], dict) else {}
        item = {**f.listing(), "rows": f.rows}
        for key in ("min", "max"):
            if f.type == "range" and _number(got.get(key)):
                item[key] = got[key]
        if f.type == "values" and isinstance(got.get("choices"), list):
            item["choices"] = [c for c in got["choices"] if isinstance(c, str)]
        out.append(item)
    return out


def check_declarations(declared, columns):
    """DB を作るときと開くとき（契約2）: マニフェストの `filters` の項目ごとの {id: 理由}。`columns` は
    {"maps": {列: parquet の型の名前}, "charts": {...}}。登録にない id も理由になる（作る側は断り、開く側は知らない id を
    飛ばしてから呼ぶ）。"""
    out = {}
    if declared is None:
        return out
    if not isinstance(declared, dict):
        return {"filters": "the manifest filters is not an object"}
    known = db_items()
    for fid, got in declared.items():
        f = known.get(fid)
        if f is None:
            out[fid] = "not in the filter table of contract 2" if not fid.startswith(DB + ".") else \
                "unknown to this OctantVector"
            continue
        if not isinstance(got, dict):
            out[fid] = "not an object"
            continue
        kind = columns.get(f.rows, {}).get(f.column)
        if kind is None:
            out[fid] = f"{f.rows}.parquet has no column {f.column}"
        elif kind not in f.arrow:
            out[fid] = f"{f.rows}.parquet {f.column} is {kind}, not {' or '.join(f.arrow)}"
    return out


def merge(listed, user, hand):
    """利用者の設定（`params.filters`）と手札の値（要求の `handFilters`）から、使う値を決める（契約1 の「手札と手段」）。
    -> (使う {id: 値}, ignoredFilters, overriddenFilters)。
    利用者の値は、一覧にない id か合わない値なら使わずに無視する（止めない）。手札の値は、一覧にない id か合わない値なら
    呼ぶ側の誤りなので ValueError（手札は一覧に出る前に確かめてある）。同じ id は手札の値を使い、有効な利用者の値が手札の
    値と違う id を overriddenFilters に入れる。手札の絞らない値も、利用者の値を置き換える。"""
    items = {f["id"]: f for f in listed}
    used, ignored, overridden = {}, [], []
    if user is not None and not isinstance(user, dict):
        raise ValueError("params.filters is not an object")
    if hand is not None and not isinstance(hand, dict):
        raise ValueError("handFilters is not an object")
    for fid, value in (user or {}).items():
        if fid not in items or why_bad_value(items[fid], value):
            ignored.append(fid)
        else:
            used[fid] = value
    for fid, value in (hand or {}).items():
        if fid not in items:
            raise ValueError(f"handFilters names {fid!r}, which is not in the filter list")
        why = why_bad_value(items[fid], value)
        if why:
            raise ValueError(f"handFilters: {why}")
        if fid in used and used[fid] != value:
            overridden.append(fid)
        used[fid] = value
    return used, sorted(ignored), sorted(overridden)
