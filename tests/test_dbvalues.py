"""charts and count (runtime/dbvalues.py, contract 1 (OctantCompass/OctantHarvest to OctantVector)): the DB's values as
they are, on a small synthetic DB written with common/dbformat.py."""
import pytest

from octantvector.common import dbformat
from octantvector.common.filters import catalog
from octantvector.runtime import charts, count, open_db


def H(i):
    return f"{i:040x}"


OLD = "f" * 40  # an earlier version of map 0


def row(characteristic, difficulty, nps, njs_play=None, mods=(), ranked=()):
    # (characteristic, difficulty, nps, njs, pass, tech, play_style, njs_play, jd, reaction_s, nps_peak, mods, ranked)
    return (characteristic, difficulty, nps, 16.0, None, None, characteristic, njs_play, 18.5, 0.6, 7.25, list(mods),
            list(ranked))


def write(tmp_path, filters, name="db"):
    c = dbformat.empty()
    c["calibration"] = {"id": "cal1"}
    c["superseded"] = {OLD: H(0)}
    c["maps"][H(0)] = ("artist", "mapper", 120.0, "2025-01-01", ["beatsaver:1"])
    c["charts"][H(0)] = [row("Standard", "Hard", 3.5),
                         row("Standard", "Expert", 5.0, 17.0, ["Chroma"], ["ScoreSaber", "BeatLeader"]),
                         row("OneSaber", "Expert", None)]  # no colour notes: no nps
    c["maps"][H(1)] = ("artist", "mapper", 200.0, "2025-01-01", ["beatsaver:1", "beatsaver:2"])
    c["charts"][H(1)] = [row("Standard", "Expert", 6.0, ranked=["BeatLeader"])]
    c["maps"][H(2)] = ("artist", "mapper", 60.0, "2025-01-01", [])
    c["charts"][H(2)] = [row("Standard", "Expert", 4.0, mods=["Chroma", "Vivify"])]
    if filters is not None:
        c["extra"] = {"filters": filters}
    return open_db(dbformat.write_full(tmp_path / name, c, "2026.11.27", "2026-11-27T00:00:00Z"))


DECLARED = {"db.length": {"min": 60.0, "max": 200.0}, "db.mods": {"choices": ["Chroma", "Vivify"]}, "db.mapper": {}}


@pytest.fixture
def db(tmp_path):
    return write(tmp_path, DECLARED)


def test_charts_returns_each_maps_mappers_and_charts_in_the_order_given(db):
    out = charts(db, [H(1), H(0).upper(), "e" * 40, OLD])
    assert out["dbVersion"] == "2026.11.27"
    assert [m["hash"] for m in out["maps"]] == [H(1), H(0)]  # in the order given, in lower case
    assert out["unknown"] == ["e" * 40, OLD]  # an earlier version is not answered with the current one's values
    one, zero = out["maps"]
    assert one["mappers"] == ["beatsaver:1", "beatsaver:2"] and zero["mappers"] == ["beatsaver:1"]
    assert [(c["characteristic"], c["difficulty"]) for c in zero["charts"]] == \
        [("Standard", "Hard"), ("Standard", "Expert"), ("OneSaber", "Expert")]
    expert = zero["charts"][1]
    assert expert == {"characteristic": "Standard", "difficulty": "Expert", "playStyle": "Standard", "nps": 5.0,
                      "npsPeak": 7.25, "njs": 16.0, "njsPlay": 17.0, "jd": 18.5, "reactionS": 0.6, "mods": ["Chroma"]}
    assert zero["charts"][0]["njsPlay"] is None and zero["charts"][2]["nps"] is None  # empty values are null
    assert charts(db, []) == {"dbVersion": "2026.11.27", "maps": [], "unknown": []}


def test_charts_leaves_out_what_the_db_does_not_offer(tmp_path):
    """A DB whose manifest does not declare db.mapper and db.mods: no mappers and no mods (contract 1: a DB without the
    column leaves the item out)."""
    db = write(tmp_path, {"db.length": DECLARED["db.length"]})
    (m,) = charts(db, [H(2)])["maps"]
    assert "mappers" not in m and "mods" not in m["charts"][0] and m["charts"][0]["nps"] == 4.0


def test_the_mapper_filter_lists_no_choices(db):
    item = next(f for f in catalog(db.manifest) if f["id"] == "db.mapper")
    assert item == {"id": "db.mapper", "source": "db", "type": "values", "label": {"en": "Mapper", "ja": "作者"},
                    "ops": ["any", "all", "none"], "rows": "maps"}


def test_count_counts_the_maps_and_charts_the_db_filters_keep(db):
    def counted(filters):
        out = count(db, filters)
        assert out["dbVersion"] == "2026.11.27" and out["ignoredFilters"] == []
        return out["maps"], out["charts"]
    assert counted({}) == counted(None) == (3, 5)
    assert counted({"db.mapper": {"any": ["beatsaver:1"]}}) == (2, 4)  # either of a map's accounts matches
    assert counted({"db.mapper": {"any": ["beatsaver:2"]}}) == (1, 1)
    assert counted({"db.mapper": {"all": ["beatsaver:1", "beatsaver:2"]}}) == (1, 1)  # the map both made
    assert counted({"db.mapper": {"none": ["beatsaver:1"]}}) == (1, 1)
    assert counted({"db.mapper": {"any": ["beatsaver:9"]}}) == (0, 0)
    assert counted({"db.mapper": {"any": ["beatsaver:1"]}, "db.mods": {"any": ["Chroma"]}}) == (1, 1)
    assert counted({"db.length": {"max": 120}}) == (2, 4)


def test_count_keeps_the_charts_ranked_on_either_or_both_leaderboards(tmp_path):
    db = write(tmp_path, {**DECLARED, "db.ranked": {"choices": ["ScoreSaber", "BeatLeader"]}})
    item = next(f for f in catalog(db.manifest) if f["id"] == "db.ranked")
    assert item["choices"] == ["ScoreSaber", "BeatLeader"] and item["rows"] == "charts"
    counted = lambda filters: (count(db, filters)["maps"], count(db, filters)["charts"])  # noqa: E731
    assert counted({"db.ranked": {"any": ["ScoreSaber"]}}) == (1, 1)
    assert counted({"db.ranked": {"any": ["ScoreSaber", "BeatLeader"]}}) == (2, 2)  # ranked on either
    assert counted({"db.ranked": {"all": ["ScoreSaber", "BeatLeader"]}}) == (1, 1)  # ranked on both
    assert counted({"db.ranked": {"none": ["ScoreSaber", "BeatLeader"]}}) == (2, 3)  # the unranked charts
    undeclared = write(tmp_path, DECLARED, "bare")
    assert count(undeclared, {"db.ranked": {"any": ["ScoreSaber"]}})["ignoredFilters"] == ["db.ranked"]


def test_count_ignores_the_player_filters_and_the_values_it_cannot_use(db):
    out = count(db, {"player.known": "exclude", "db.mapper": "beatsaver:1", "db.mods": {"all": "seed"},
                     "db.future": {"any": ["x"]}, "db.length": {"max": 120}})
    assert out["ignoredFilters"] == ["db.future", "db.mapper", "db.mods", "player.known"]
    assert (out["maps"], out["charts"]) == (2, 4)  # the rest is used
    undeclared = write(db.path.parent, {"db.length": DECLARED["db.length"]}, "bare")
    assert count(undeclared, {"db.mapper": {"any": ["beatsaver:1"]}})["ignoredFilters"] == ["db.mapper"]
