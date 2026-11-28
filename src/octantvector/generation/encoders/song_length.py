"""曲のファイルから測る曲の長さ（秒。マップごと）。DB の maps.parquet の `duration_s` を埋めるためのもので
（dbrelease.MAP_METRICS）、ビューとして DB に入れるものではない。

長さは曲をデコードしたサンプルの数 / サンプルレート（archive.song_seconds。ヘッダーに書かれた長さではない）。BeatSaver の
カタログの `metadata.duration` は自己申告に近く、曲の実際の長さと違うことがある（0 秒のマップもある）。サンプルは
数えるだけでためないので、音声のビューの上限（archive.MAX_SONG_S）より長い曲も測る。ゲームは音声の長さ − 0.2 秒で
レベルを終えるので、等速で遊ぶ時間にほぼ等しい。途中で切れた曲は読めた（鳴る）長さ。デコードできない曲は測れない（エラーとして記録する）。そのマップの
長さはカタログの値を使う（dbrelease.py）。
"""
import numpy as np

from .. import archive
from .base import Encoder, register


@register
class SongLength(Encoder):
    kind = "zip"
    id = "song_length"
    # 2: サンプルをためずに数え、長い曲も測る（1 は音声のビューと同じデコードで、4 時間までだった）。途中で切れた曲も
    # 読めた長さにした（2026-11-20）が、測れていた曲の値は変わらないので版は上げない: 前にエラーだった曲だけ測り直す
    # （update --retry-errors）
    version = "2"
    rows = "maps"
    norm = "none"
    role = "meta"
    inputs = ("audio",)
    names = ("duration_s",)
    dim = 1

    def params(self):
        return {"features": list(self.names), "measure": "decoded samples / sample rate, any length"}

    def embed_zip(self, mz):
        return np.array([archive.song_seconds(mz.song_bytes())], np.float64)
