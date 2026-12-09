r"""類似スコアレポートを検索元ごとに別の Excel に出す（類似確率と同じく 1 検索元 = 1 ファイル。検索元どうしは混ざらない）。

算出画面で検索元の追跡IDを複数選ぶと、1 つの算出結果に検索元ごとの値が入る（それぞれ、その追跡ID 1 つだけを検索元にしたときと同じ値）。
ここで検索元ごとの算出結果（ScoreResult.subset）にして、追跡ID単位（excel.py）/ 画像ペア単位（excel_pairs.py）の Excel を 1 つずつ書く。
ファイル名 = 類似スコアレポート_[画像ペア_]<検索元>_<日時>.xlsx（日時は 1 回の出力で同じ）。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from . import excel_pairs
from .excel import report_filename, write_score_report
from .result import ScoreResult, source_tag


def write_reports(out_dir: Path | str, res: ScoreResult, unit: str = "track", topk_pcts=None, result_path: str = "",
                  progress=lambda s: None, now: datetime | None = None) -> tuple[list[tuple[Path, dict]], list[str]]:
    """検索元ごとに Excel を書く。unit = "track" / "pair"。
    画像ペア単位で、画像ペアが Excel の 1 シートに収まらない検索元は書かずに飛ばす（ほかの検索元は書く）。
    戻り値: ([(ファイル, write_*_report の戻り値)]（検索元の順）, [飛ばした検索元の説明])"""
    out_dir = Path(out_dir)
    now = now or datetime.now()
    tags = [source_tag(s) for s in res.sources]
    out: list[tuple[Path, dict]] = []
    skipped: list[str] = []
    for si, src in enumerate(res.sources):
        tag = source_tag(src, with_video=tags.count(tags[si]) > 1)      # 同じカメラ・追跡IDが別の動画にもあれば動画名も入れる
        path = out_dir / report_filename(now, unit, tag)
        sub = res.subset(si)
        if unit == "pair" and sub.total_image_pairs() > excel_pairs.MAX_LIST_ROWS:
            skipped.append(f"{src.label}（画像ペア {sub.total_image_pairs():,} 組が Excel の 1 シート"
                           f"（{excel_pairs.MAX_LIST_ROWS:,} 行）に収まらない）")
            continue
        progress(f"Excel に出力中…（{si + 1}/{len(res.sources)}: {src.label}）")
        info = (excel_pairs.write_pair_report(path, sub, result_path) if unit == "pair"
                else write_score_report(path, sub, topk_pcts, result_path))
        out.append((path, info))
    return out, skipped
