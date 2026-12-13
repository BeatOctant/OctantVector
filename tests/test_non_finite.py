"""A DB value that is not finite (NaN, inf) is kept as it is, and leaves no score, order or JSON broken: a vector
whose similarity is not finite has no score in that view, a number that is not finite is written as null."""
import json

import numpy as np

from octantvector.common import dbformat
from octantvector.runtime import charts, open_db, recommend, search

MUSIC, GENRE = "music_x@1", "genre_x@1"
NO_MEASURED = (None,) * 4


def H(i):
    return f"{i:040x}"


def write(tmp_path, nps=None, genre=None):
    c = dbformat.empty()
    c["calibration"] = {"id": "cal1"}
    music, genres = {}, {}
    for i in range(6):
        c["maps"][H(i)] = ("artist", "mapper", 120.0, "2025-01-01", [])
        c["charts"][H(i)] = [("Standard", "Expert", (nps or {}).get(i, 5.0), 16.0, None, None, "Standard",
                              *NO_MEASURED, [], [])]
        a = 0.3 * i
        music[H(i)] = np.array([np.cos(a), np.sin(a)], np.float16)
        genres[H(i)] = np.array((genre or {}).get(i, [0.5, 0.5]), np.float16)
    music[H(2)] = np.array([np.inf, 0.0], np.float16)
    music[H(3)] = np.array([np.nan, 0.0], np.float16)
    c["views"] = {MUSIC: {"meta": {"role": "music", "rows": "maps", "dim": 2}, "vecs": music},
                  GENRE: {"meta": {"role": "genre", "rows": "maps", "dim": 2, "genres": ["bad", "good"]},
                          "vecs": genres}}
    return open_db(dbformat.write_full(tmp_path / "db", c, "2026.11.28", "2026-11-28T00:00:00Z"))


def liked(i):
    return [{"type": "like", "hash": H(i), "at": "2026-10-01T00:00:00Z"},
            {"type": "play", "hash": H(i), "characteristic": "Standard", "difficulty": "ExpertPlus", "result": "clear",
             "at": "2026-10-01T00:00:00Z"}]


def maps_of(out):
    return [int(it["hash"], 16) for it in out["items"]]


def test_a_similarity_that_is_not_finite_gives_no_score(tmp_path):
    db = write(tmp_path)
    out = recommend(db, liked(0), {"count": 6},
                    {"mapsPerSong": 0})
    json.dumps(out, allow_nan=False)
    assert maps_of(out)[:4] == [0, 1, 4, 5]  # the finite ones, nearest first
    res = search(db, H(0), MUSIC, k=5)
    json.dumps(res, allow_nan=False)
    assert [int(r["hash"], 16) for r in res["results"]] == [1, 4, 5]


def test_a_number_that_is_not_finite_is_null(tmp_path):
    db = write(tmp_path, nps={1: float("inf"), 4: float("-inf")})
    out = charts(db, [H(1), H(4), H(5)])
    json.dumps(out, allow_nan=False)
    assert [m["charts"][0]["nps"] for m in out["maps"]] == [None, None, 5.0]


def test_a_genre_word_whose_mean_is_not_finite_is_not_picked(tmp_path):
    vec = {i: [np.nan, 0.15 * i] for i in range(6)}
    db = write(tmp_path, genre=vec)
    hist = liked(4) + liked(5)
    a = recommend(db, hist, {"genreFrom": ["bad", "good"], "count": 3}, {"genreTopShare": 0.5, "mapsPerSong": 0})
    b = recommend(db, hist, {"genreFrom": ["good", "bad"], "count": 3}, {"genreTopShare": 0.5, "mapsPerSong": 0})
    assert maps_of(a) and maps_of(a) == maps_of(b)
