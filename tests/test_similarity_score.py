"""類似スコア（core/similarity_score）。GPU・モデル重みなしで通る。"""
import json
import shutil
import re
import zipfile

import numpy as np
import openpyxl
import pytest

from compare_face.core.common.imageio import imwrite
from compare_face.core.landmarks import get_aligner
from compare_face.core.report.gallery import QUERY_SETS_DIR_NAME
from compare_face.core.report.merge import assign_groups
from compare_face.core.similarity_prob.spec import TrackKey, parse_group
from compare_face.core.similarity_score.calc import run_score_calc
from compare_face.core.similarity_score.excel import SHEET_DATA, SHEET_LIST, write_score_report
from compare_face.core.similarity_score.result import Block, load_result, save_result
from compare_face.core.similarity_score.scores import (
    METHODS, assign_groups_rolling, compute_block, rank_among_others, rep_vectors, topk_count,
)
from test_query_set import _MeanExtractor


def _unit(rng, n, d=8):
    e = rng.normal(size=(n, d)).astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


# ---- 計算 ----
def test_topk_count():
    assert topk_count(4, 75) == 3 and topk_count(10, 75) == 8 and topk_count(3, 100) == 3
    assert topk_count(1, 75) == 1 and topk_count(5, 0.1) == 1 and topk_count(0, 75) == 0
    assert topk_count(100, 7) == 7 and topk_count(7, 150) == 7          # 100% を超えても全組まで
    assert topk_count(3, 100 / 3) == 1                                  # 0.99999… を 1 に丸めてから切り上げ（2 にしない）


def test_assign_groups_rolling_matches_reid_logic():
    t = [0.0, 1.0, 1.4, 1.6, 3.0, 3.2]
    # 外見識別（D ドライブ）と同じ: 区間を過ぎた次の画像から次のまとまり（1.6 起点 → 3.0 は同じまとまり）
    assert assign_groups_rolling(t, 1.5) == [1, 1, 1, 2, 2, 3]
    # compare_face のレポートの固定の格子（0〜1.5, 1.5〜3.0, 3.0〜）とは違う
    assert assign_groups(t, 1.5) == [1, 1, 1, 2, 3, 3]
    assert assign_groups_rolling([3.2, 0.0, 1.6], 1.5) == [3, 1, 2]       # 入力の順のまま返す
    with pytest.raises(ValueError):
        assign_groups_rolling([0.0], 0)


def test_compute_block_matches_direct_numpy():
    rng = np.random.default_rng(0)
    src, gal = _unit(rng, 3), _unit(rng, 9)
    gal_track = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2], np.int32)
    gal_times = np.array([0, 1, 0, 1, 2, 0, 0.5, 1.0, 5.0], np.float64)
    blk = compute_block(src, [0.0, 0.4, 3.0], gal, gal_track, gal_times, 1.5, exclude_track=0)
    assert blk.targets.tolist() == [1, 2] and blk.n_src == 3 and blk.n_src_rep == 2
    for i, t in enumerate(blk.targets):
        s = (src @ gal[gal_track == t].T).ravel()
        assert blk.n_pairs[i] == len(s) and np.allclose(blk.pair_sims(i), np.sort(s)[::-1])
        assert np.isclose(blk.max[i], s.max()) and np.isclose(blk.mean[i], s.mean()) and np.isclose(blk.median[i], np.median(s))
        for k in (100, 75, 30, 1):
            n = topk_count(len(s), k)
            assert np.isclose(blk.topk(k)[i], np.sort(s)[::-1][:n].mean())
        rs = rep_vectors(src, [0.0, 0.4, 3.0], 1.5)
        rt = rep_vectors(gal[gal_track == t], gal_times[gal_track == t], 1.5)
        assert np.isclose(blk.rep[i], (rs @ rt.T).max())
    assert np.allclose(blk.topk(100), blk.mean) and np.allclose(blk.topk(0.01), blk.max)
    # 検索元の画像そのものは組に入れない
    b2 = compute_block(gal[2:3], [0.0], gal, gal_track, gal_times, 1.5, exclude_image=2)
    assert b2.n_tgt.tolist() == [2, 2, 4] and b2.max[1] < 0.9999
    assert compute_block(src[:0], [], gal, gal_track, gal_times, 1.5).n_src == 0


def test_rank_among_others():
    assert rank_among_others(0.5, np.array([0.1, 0.5, 0.2])) == 1      # 同点は上位
    assert rank_among_others(0.3, np.array([0.4, 0.5, 0.2])) == 3


# ---- 一気通貫（偽のモデル）・保存・Excel ----
def _track(root, cam, video, tid, color, heights, start=0, visible=None):
    d = root / "run" / cam / video / str(tid)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(tid * 100 + start)
    images = []
    for k, h in enumerate(heights):
        ts = f"20260311_12{start + k // 2:02d}{(k % 2) * 30:02d}_000"
        img = np.clip(np.array(color, np.float64) + rng.normal(0, 10, (40, 36, 3)), 0, 255).astype(np.uint8)
        assert imwrite(d / f"{ts}_face.jpg", img)
        images.append({"file_face": f"{ts}_face.jpg", "gate_ok": True, "face_visible": True if visible is None else visible[k],
                       "face_bbox_xyxy": [0, 0, 30, h]})
    (d / f"{tid}.json").write_text(json.dumps({"video_file": f"{video}.mp4", "images": images}), encoding="utf-8")


@pytest.fixture
def gallery(tmp_path):
    red, red2, blue, green = (200, 30, 30), (190, 40, 45), (30, 30, 200), (30, 200, 30)
    _track(tmp_path, "Cam1", "v1", 1, red, [30, 50, 70, 70], start=0)        # 検索元
    _track(tmp_path, "Cam2", "v2", 2, red2, [70, 70, 50], start=10)          # 同一人物
    _track(tmp_path, "Cam1", "v1", 3, red2, [30, 30], start=20)             # 同一人物（20px 超だけ）
    _track(tmp_path, "Cam1", "v1", 4, blue, [70, 70, 70], start=30)
    _track(tmp_path, "Cam2", "v2", 5, green, [50, 50], start=40)
    _track(tmp_path, "Cam2", "v2", 6, blue, [15, 15], start=50)             # どの閾値も超えない
    return tmp_path


def _calc(gallery, tmp_path, **kw):
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2&Cam1|v1.mp4|3&Cam9|x.mp4|99")]
    return run_score_calc(gallery, TrackKey("Cam1", "v1", "1"), groups, models=(_MeanExtractor(), get_aligner("なし")),
                          out_path=tmp_path / "out" / "r.npz", **kw)


def test_run_score_calc_thresholds_and_roles(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    assert path.is_file() and res.missing == ["Cam9/x/99"]
    assert [s.label for s in res.sources] == ["Cam1/v1/1"]
    labels = {i: t.label() for i, t in enumerate(res.tracks)}
    assert {labels[t] for t in res.sources[0].same} == {"Cam2/v2/2", "Cam1/v1/3"}
    assert res.counts == {"20": {"images": 14, "tracks": 5}, "40": {"images": 11, "tracks": 4}, "60": {"images": 7, "tracks": 3}}
    assert res.camera_order() == ["Cam2", "Cam1"]
    for ti, (n_src, targets) in enumerate([(4, {"Cam2/v2/2", "Cam1/v1/3", "Cam1/v1/4", "Cam2/v2/5"}),
                                           (3, {"Cam2/v2/2", "Cam1/v1/4", "Cam2/v2/5"}),
                                           (2, {"Cam2/v2/2", "Cam1/v1/4"})]):
        blk = res.block(0, ti)
        assert blk.n_src == n_src and {labels[int(t)] for t in blk.targets} == targets   # 閾値は検索元にも検索先にも当てる
    blk = res.block(0, 0)
    i2 = [labels[int(t)] for t in blk.targets].index("Cam2/v2/2")
    i4 = [labels[int(t)] for t in blk.targets].index("Cam1/v1/4")
    for m in METHODS:
        v = blk.values(m, 75)
        assert v[i2] > v[i4]          # 同じ色の追跡IDの方が似ている

    # 全員を検索元にする: 同一人物の行の追跡ID（採用画像のあるもの）が時刻順に検索元になる
    res2, _ = _calc(gallery, tmp_path, all_sources=True)
    assert [s.label for s in res2.sources] == ["Cam1/v1/1", "Cam2/v2/2", "Cam1/v1/3"]
    assert {labels[t] for t in res2.sources[1].same} == {"Cam1/v1/1", "Cam1/v1/3"}
    assert res2.block(2, 1).n_src == 0                                  # 30px の画像しか無い追跡IDは 40px 超で比べられない


def test_result_round_trip(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    back = load_result(path)
    assert back.tracks == res.tracks and back.sources == res.sources and back.counts == res.counts
    assert back.thresholds == res.thresholds and back.merge_sec == res.merge_sec
    for key, b in res.blocks.items():
        c = back.blocks[key]
        for f in ("targets", "times", "max", "mean", "median", "rep", "sorted_sims", "offsets"):
            assert np.array_equal(getattr(b, f), getattr(c, f))
    with pytest.raises(ValueError):
        load_result(tmp_path / "none.npz")


def _sheet_xml(path, name):
    with zipfile.ZipFile(path) as z:
        wb = z.read("xl/workbook.xml").decode()
        rels = z.read("xl/_rels/workbook.xml.rels").decode()
        rid = re.search(rf'<sheet [^>]*name="{name}"[^>]*r:id="([^"]+)"', wb).group(1)
        target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"|Target="([^"]+)"[^>]*Id="{rid}"', rels)
        t = (target.group(1) or target.group(2)).lstrip("/")
        return z.read(t if t.startswith("xl/") else "xl/" + t).decode()


def _check_topk_formula(wb, res):
    """上位k%平均の数式（類似度データの「列」「行」から k% の組の数の位置の累積和 ÷ 組の数）を評価すると、どの k でも Python の値と同じ。"""
    ls, ds = wb[SHEET_LIST], wb[SHEET_DATA]
    from openpyxl.utils import column_index_from_string
    rows = {}
    for r in range(2, ls.max_row + 1):
        rows.setdefault((ls.cell(r, 1).value, ls.cell(r, 2).value), []).append(r)
    n_checked = 0
    for si, src in enumerate(res.sources):
        for ti, th in enumerate(res.thresholds):
            blk = res.block(si, ti)
            lab = {res.tracks[int(t)].track_id: i for i, t in enumerate(blk.targets)}
            for r in rows.get((src.label, f"{th:g}px 超"), []):
                n_pairs, start, col = ls.cell(r, 10).value, ls.cell(r, 17).value, ls.cell(r, 18).value
                assert ls.cell(r, 14).value == f"=INDEX('類似度データ'!${col}:${col},$Q{r}+" + ls.cell(r, 14).value.split(f"$Q{r}+", 1)[1]
                assert start - 2 + n_pairs <= ds.max_row - 1                 # 検索先 1 つぶんは列をまたがない
                i = lab[str(ls.cell(r, 5).value)]
                for k in (60, 100, 33.3, 1):
                    n = topk_count(n_pairs, k)
                    v = ds.cell(start + n - 1, column_index_from_string(col)).value
                    assert v / n == pytest.approx(blk.topk(k)[i], abs=1e-6)
                n_checked += 1
    assert n_checked == ls.max_row - 1


def test_excel_formula_mode(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    out = tmp_path / "rep.xlsx"
    info = write_score_report(out, res, 60, str(path))
    assert info["formula"] and info["charts"] == 1 * 2 * 3 * 4
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["条件", "サマリ", "平均値", "中央値", "上位k%平均", "代表ベクトル", "一覧", "図の補助", "類似度データ"]
    assert wb["条件"]["B3"].value == 60 and "TOPK_PCT" in wb.defined_names
    for name in ("平均値", "中央値", "上位k%平均", "代表ベクトル"):
        ws = wb[name]
        assert len(ws._charts) == 2 * 3                                   # カメラ 2 段 × 閾値 3 列
        assert ws["F3"].value.startswith("20px < 画像（総追跡ID数：5）")
        assert ws["J3"].border.left.style == "thick" and ws["J3"].border.left.color.rgb == "FFFF0000"   # 40px の列の赤枠
        assert ws["M5"].border.right.style == "thick" and ws["J5"].border.bottom.style == "thick"
        assert ws["F4"].fill.fgColor.rgb == "FFE4DFEC" and ws["F5"].fill.fgColor.rgb == "FFFCE4D6"      # Cam2 紫・Cam1 橙
    ls = wb[SHEET_LIST]
    assert ls["N2"].value.startswith("=INDEX('類似度データ'!$A:$A,$Q2+")
    assert info["data_values"] == res.total_pairs() and info["data_cols"] == 1
    _check_topk_formula(wb, res)
    # 数式セルに計算済みの値が入っている（保護ビューでも見える）
    xml = _sheet_xml(out, SHEET_LIST)
    m = re.search(r'<c r="N2"[^>]*><f>[^<]*</f><v>([^<]+)</v></c>', xml)
    blk0 = res.block(0, 0)
    i0 = [res.tracks[int(t)].track_id for t in blk0.targets].index(str(ls["E2"].value))
    assert m and float(m.group(1)) == pytest.approx(blk0.topk(60)[i0])
    assert '<v />' not in xml and "<v/>" not in xml
    aux = _sheet_xml(out, "図の補助")
    assert re.search(r't="str"><f>[^<]*TEXT\(K\d+,[^<]*</f><v>他人の最高 ID\d+ \d+:\d\d</v>', aux.replace("&quot;", '"'))
    summ = wb["サマリ"]
    assert summ["A5"].value == "スコア"


def test_excel_data_split_into_columns(gallery, tmp_path):
    """累積和が 1 列に収まらないときは列を分ける（検索先 1 つぶんは列をまたがない）。収まらなければ数式にしない。"""
    res, path = _calc(gallery, tmp_path, all_sources=True)
    out = tmp_path / "cols.xlsx"
    big = max(int(np.max(np.diff(b.offsets))) for b in res.blocks.values() if len(b.offsets) > 1)
    info = write_score_report(out, res, 75, str(path), rows_per_col=res.total_pairs() // 2 + big)   # 2 列以上・上限以内
    assert info["formula"] and info["data_cols"] > 1 and info["data_values"] == res.total_pairs()
    wb = openpyxl.load_workbook(out)
    assert {wb[SHEET_LIST].cell(r, 18).value for r in range(2, wb[SHEET_LIST].max_row + 1)} == \
        {chr(ord("A") + j) for j in range(info["data_cols"])}
    _check_topk_formula(wb, res)
    assert not write_score_report(tmp_path / "s.xlsx", res, 75, rows_per_col=3)["formula"]   # 上限の列数でも収まらない


def test_excel_static_mode(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    out = tmp_path / "static.xlsx"
    info = write_score_report(out, res, 50, str(path), formula=False)
    assert not info["formula"]
    wb = openpyxl.load_workbook(out)
    assert SHEET_DATA not in wb.sheetnames
    ls = wb[SHEET_LIST]
    blk = res.block(0, 0)
    first = {res.tracks[int(t)].track_id: i for i, t in enumerate(blk.targets)}
    assert isinstance(ls["N2"].value, float) and ls["N2"].value == pytest.approx(blk.topk(50)[first[str(ls["E2"].value)]])
    assert wb["上位k%平均"]["B1"].value.startswith("類似スコアの分布図（上位50%平均")


# ---- 検索元が画像 1 枚（比較対象の画像と同じ条件で扱う） ----
def _calc_image(gallery, tmp_path, image, same=""):
    return run_score_calc(gallery, image, [], same_line_keys=parse_group(same) if same else None,
                          models=(_MeanExtractor(), get_aligner("なし")), out_path=tmp_path / "out" / "img.npz")


def test_image_source_uses_gallery_conditions(gallery, tmp_path):
    img = gallery / "run" / "Cam2" / "v2" / "2" / "20260311_121100_000_face.jpg"     # 高さ 50px の画像
    res, _ = _calc_image(gallery, tmp_path, img, "Cam1|v1.mp4|1&Cam2|v2.mp4|2")
    labels = {i: t.label() for i, t in enumerate(res.tracks)}
    src = res.sources[0]
    assert src.kind == "image" and labels[src.track] == "Cam2/v2/2" and src.camera_id == "Cam2"
    assert [labels[t] for t in src.same] == ["Cam1/v1/1"]                            # 自分の追跡IDは同一人物に入れない
    assert [res.block(0, ti).n_src for ti in range(3)] == [1, 1, 0]                   # 比較対象の json の高さ 50px で判定
    for ti in range(2):
        assert "Cam2/v2/2" not in {labels[int(t)] for t in res.block(0, ti).targets}  # 画像の追跡IDは検索先に入れない
    assert res.same_text.startswith("Cam1|v1.mp4|1&")
    # 検索元セット（比較対象フォルダ直下の「検索元」）にコピーした画像も、元の画像に結び付いて同じ結果になる
    copy = gallery / QUERY_SETS_DIR_NAME / "A" / img.name
    copy.parent.mkdir(parents=True)
    shutil.copy2(img, copy)
    res2, _ = _calc_image(gallery, tmp_path, copy, "Cam1|v1.mp4|1")
    assert res2.sources[0].track == src.track and [res2.block(0, ti).n_src for ti in range(3)] == [1, 1, 0]
    for ti in range(2):
        b1, b2 = res.block(0, ti), res2.block(0, ti)
        assert np.array_equal(b1.targets, b2.targets) and np.allclose(b1.max, b2.max)
    # Excel: 検索元の追跡IDの段に縦の点線、条件シートに画像のときの同一人物
    out = tmp_path / "img.xlsx"
    write_score_report(out, res, 75)
    wb = openpyxl.load_workbook(out)
    assert any("同一人物の追跡ID（検索元が画像）" == wb["条件"].cell(r, 1).value for r in range(1, 30))


def test_image_source_rejects_unused_images(gallery, tmp_path):
    _track(gallery, "Cam1", "v1", 7, (90, 90, 90), [70, 70], start=55, visible=[False, True])   # 1 枚目は骨格ルールで外れる
    bad = gallery / "run" / "Cam1" / "v1" / "7" / "20260311_125500_000_face.jpg"
    with pytest.raises(ValueError, match="比較対象で使わない画像"):
        _calc_image(gallery, tmp_path, bad)
    old = gallery / "run" / "Cam1" / "v1" / "7" / "old"
    old.mkdir()
    moved = old / "20260311_125530_000_face.jpg"
    shutil.move(str(gallery / "run" / "Cam1" / "v1" / "7" / moved.name), str(moved))
    with pytest.raises(ValueError, match="old フォルダ"):
        _calc_image(gallery, tmp_path, moved)


def test_preview_and_empty_block(gallery, tmp_path):
    """検索元の画像はあるが、その閾値で検索先が 1 つも無いブロックでも、画面のプレビューと表が落ちない。"""
    res, _ = _calc(gallery, tmp_path)
    blk = res.block(0, 2)
    empty = Block(n_src=blk.n_src, n_src_rep=blk.n_src_rep)
    res.blocks[(0, 2)] = empty
    from compare_face.core.similarity_score.chart import preview_figure, same_rank_rows
    for ti in range(3):
        for m in ("mean", "median", "topk", "rep"):
            preview_figure(res, 0, ti, m, 75)
        rows = same_rank_rows(res, 0, ti, 75)
        assert [r[0] for r in rows] == ["Cam2 ID2", "Cam1 ID3"]                    # Excel のサマリと同じ並び（カメラIDの大きい順）
    assert all(v is None for _, row in same_rank_rows(res, 0, 2, 75) for v in row.values())
    write_score_report(tmp_path / "empty.xlsx", res, 75)


def test_excel_charts_and_formats(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path, all_sources=True)
    out = tmp_path / "fmt.xlsx"
    write_score_report(out, res, 75, str(path))
    with zipfile.ZipFile(out) as z:
        charts = [n for n in z.namelist() if n.startswith("xl/charts/chart")]
        assert charts and all('<autoTitleDeleted val="1" />' in z.read(n).decode() for n in charts)   # 自動タイトルを出さない
        assert not [n for n in z.namelist() if n.startswith("xl/tmp")]
    wb = openpyxl.load_workbook(out)
    rules = [r for rng in wb["サマリ"].conditional_formatting for r in rng.rules]
    assert rules and all(r.type == "expression" and r.formula[0].startswith("AND(ISNUMBER(") for r in rules)   # 「—」には色を付けない
    # 図の補助の「このカメラの他人の最高・平均」は、一覧のその段の他人の値の最大・平均（保存済みの値）
    wv = openpyxl.load_workbook(out, data_only=True)
    ls, aux = wv[SHEET_LIST], wv["図の補助"]
    col = {"平均値": 12, "中央値": 13, "上位75%平均": 14, "上位k%平均": 14, "代表ベクトル": 15}
    n_checked = 0
    for h in range(2, aux.max_row + 1):
        if aux.cell(h, 14).value:
            vals = [ls.cell(r, col[aux.cell(h, 1).value]).value for r in range(2, ls.max_row + 1)
                    if ls.cell(r, 1).value == aux.cell(h, 2).value and ls.cell(r, 2).value == aux.cell(h, 3).value
                    and ls.cell(r, 3).value == aux.cell(h, 4).value and ls.cell(r, 7).value != "○"]
            assert len(vals) == aux.cell(h, 14).value
            assert aux.cell(h, 7).value == pytest.approx(max(vals)) and aux.cell(h, 9).value == pytest.approx(np.mean(vals))
            n_checked += 1
    assert n_checked > 0
    with pytest.raises(ValueError, match="多すぎ"):
        write_score_report(tmp_path / "x.xlsx", res, 75, formula=True, rows_per_col=3)
