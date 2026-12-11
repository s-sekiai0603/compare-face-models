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
from compare_face.core.similarity_score.excel import SHEET_DATA, list_sheet_name, report_filename, write_score_report
from compare_face.core.similarity_score.result import Block, load_result, save_result
from compare_face.core.similarity_score.scores import (
    CHART_METHODS, DEFAULT_TOPK_PCTS, METHODS, THRESHOLDS, TOPK_METHODS, assign_groups_rolling, check_topk_pcts, compute_block,
    method_label, pair_same_stats, rank_among_others, ranks_among_others, rep_vectors, topk_count,
)

TH3 = (20.0, 40.0, 60.0)        # 閾値を複数にしたとき（以前の既定）。閾値の仕組みの確認用
KS = DEFAULT_TOPK_PCTS          # 上位k%平均の k（既定 50 / 75 / 90）
DIST_SHEETS = ["最大値", "平均値", "中央値", "上位50%平均", "上位75%平均", "上位90%平均", "代表ベクトル"]   # 既定の k の分布図のシート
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


def test_three_topk_methods():
    """上位k%平均は k が 3 つ（既定 50 / 75 / 90）。topk1〜3 はそれぞれの k の値。"""
    assert KS == (50.0, 75.0, 90.0) and TOPK_METHODS == ("topk1", "topk2", "topk3")
    assert list(METHODS) == ["max", "mean", "median", "topk1", "topk2", "topk3", "rep"]
    assert CHART_METHODS == ("max", "mean", "median", "topk1", "topk2", "topk3", "rep")
    assert [method_label(m, (60, 75.5, 90)) for m in TOPK_METHODS] == ["上位60%平均", "上位75.5%平均", "上位90%平均"]
    rng = np.random.default_rng(1)
    blk = compute_block(_unit(rng, 3), [0.0, 1.0, 2.0], _unit(rng, 6), np.array([0, 0, 0, 1, 1, 1], np.int32),
                        np.arange(6, dtype=np.float64), 1.5)
    for m, k in zip(TOPK_METHODS, (60, 75, 90)):
        assert np.array_equal(blk.values(m, (60, 75, 90)), blk.topk(k))
    assert np.array_equal(blk.values("mean", KS), blk.mean)
    assert check_topk_pcts([50, 75, 90]) == (50.0, 75.0, 90.0)
    for bad, msg in (([50, 75], "3 つ"), ([50, 75, 75], "違う値"), ([0, 75, 90], "100 以下"), ([50, 75, 101], "100 以下")):
        with pytest.raises(ValueError, match=msg):
            check_topk_pcts(bad)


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
    kw.setdefault("thresholds", TH3)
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
        v = blk.values(m, KS)
        assert v[i2] > v[i4]          # 同じ色の追跡IDの方が似ている
    assert res.topk_pcts == KS
    with pytest.raises(ValueError, match="違う値"):
        _calc(gallery, tmp_path, topk_pcts=(50, 50, 90))

    # 全員を検索元にする: 同一人物の行の追跡ID（採用画像のあるもの）が時刻順に検索元になる
    res2, _ = _calc(gallery, tmp_path, all_sources=True)
    assert [s.label for s in res2.sources] == ["Cam1/v1/1", "Cam2/v2/2", "Cam1/v1/3"]
    assert {labels[t] for t in res2.sources[1].same} == {"Cam1/v1/1", "Cam1/v1/3"}
    assert res2.block(2, 1).n_src == 0                                  # 30px の画像しか無い追跡IDは 40px 以上で比べられない


def test_result_round_trip(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    back = load_result(path)
    assert back.tracks == res.tracks and back.sources == res.sources and back.counts == res.counts
    assert back.thresholds == res.thresholds and back.merge_sec == res.merge_sec
    assert back.topk_pcts == res.topk_pcts == KS and back.version == 3
    # 画像表の相対パス（版 3 から）: 比較対象フォルダからの相対パスで、実在する画像を指す
    assert np.array_equal(back.img_rel, res.img_rel) and len(res.img_rel) == len(res.img_name)
    paths = back.image_paths(range(len(back.img_name)))
    assert all(p.is_file() and p.name == str(n) for p, n in zip(paths, back.img_name))
    for key, b in res.blocks.items():
        c = back.blocks[key]
        for f in ("targets", "times", "max", "mean", "median", "rep", "sorted_sims", "offsets"):
            assert np.array_equal(getattr(b, f), getattr(c, f))
    with pytest.raises(ValueError):
        load_result(tmp_path / "none.npz")


def test_min_aspect_excludes_narrow_faces(gallery, tmp_path):
    """顔の縦横比率: 顔枠の横÷縦が下限未満の画像を、検索元・同一人物・他人のすべてで使わない（既定は使わない）。
    テストの顔枠は幅 30px なので、高さ 70px の画像は 30/70 = 0.43 < 0.48、50px は 0.6。"""
    base, _ = _calc(gallery, tmp_path, thresholds=(40.0,))
    assert base.min_aspect is None and "縦横比率" not in base.adopt_text
    assert base.counts == {"40": {"images": 11, "tracks": 4}}
    res, path = _calc(gallery, tmp_path, thresholds=(40.0,), min_aspect=0.48)
    labels = {i: t.label() for i, t in enumerate(res.tracks)}
    assert res.tracks == base.tracks                                          # 追跡IDの番号は変わらない
    # 40px 以上のうち 70px（横÷縦 0.43）を外す: 検索元 1 は 50px の 1 枚、2 は 50px の 1 枚、4 は無し、5 は 2 枚
    assert res.counts == {"40": {"images": 4, "tracks": 3}}
    blk = res.block(0, 0)
    assert blk.n_src == 1 and {labels[int(t)]: int(n) for t, n in zip(blk.targets, blk.n_tgt)} == {"Cam2/v2/2": 1, "Cam2/v2/5": 2}
    assert "縦横比率" in res.adopt_text and res.need_text() == "40px 以上・縦横比率 0.48 以上" and base.need_text() == "40px 以上"
    # 画像表（画像ペアの画像）にも、縦横比率の下限以上の画像だけが入る
    keep = np.array([30 / h >= 0.48 for h in res.img_height])
    assert keep.all() and len(res.img_height) == 4                            # 画像表も条件を当てた後の画像だけ
    back = load_result(path)
    assert back.min_aspect == 0.48 and back.counts == res.counts
    # ちょうど下限の画像は使う（以上）: 下限 0.6 なら 50px（30/50 = 0.6）を残す
    res2, _ = _calc(gallery, tmp_path, thresholds=(40.0,), min_aspect=0.6)
    assert res2.counts == {"40": {"images": 4, "tracks": 3}}
    for bad in (0, -1, "abc", [0.5], {}):          # 設定ファイルの壊れた値（リストなど）も ValueError
        with pytest.raises(ValueError, match="縦横比率"):
            _calc(gallery, tmp_path, thresholds=(40.0,), min_aspect=bad)
    # 画像がすべて縦横比率で外れる追跡IDは検索元にできない（ほかの検索元は算出する）
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2")]
    models = (_MeanExtractor(), get_aligner("なし"))
    res3, _ = run_score_calc(gallery, [TrackKey("Cam1", "v1", "4"), TrackKey("Cam1", "v1", "1")], groups, models=models,
                             out_path=tmp_path / "a3.npz", min_aspect=0.48)
    assert [s.label for s in res3.sources] == ["Cam1/v1/1"] and res3.skipped_sources == ["Cam1/v1/4"]
    # 縦横比率で外れる画像は検索元の顔画像にもしない（特徴量の計算の前に止める。models を使うと AttributeError になる）
    narrow = gallery / "run" / "Cam2" / "v2" / "2" / "20260311_121000_000_face.jpg"     # 高さ 70px
    with pytest.raises(ValueError, match="縦横比率"):
        run_score_calc(gallery, narrow, [], models=(object(), object()), out_path=tmp_path / "a4.npz", min_aspect=0.48)
    # レポートのサマリに条件の行（使わないときは出さない）
    for r, want in ((res, True), (base, False)):
        out = tmp_path / f"aspect_{want}.xlsx"
        write_score_report(out, r)
        ws = openpyxl.load_workbook(out)["サマリ"]
        heads = [ws.cell(i, 1).value for i in range(1, 40)]
        assert ("顔の縦横比率" in heads) == want


def _write_book(path, persons: dict[int, list[tuple[str, str, object]]]) -> None:
    """検証用人物の一覧（1 シート = 1 人。B21 からの表）を書く。persons = 人物No → [(カメラID, 映像ファイル名, 追跡ID)]。"""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for no, rows in persons.items():
        ws = wb.create_sheet(f"検証結果(№{no})")
        for j, h in enumerate(["№", "人物", "カメラID", "時間", "映像ファイル名", "追跡ID"], 2):
            ws.cell(21, j, h)
        for i, (cam, video, tid) in enumerate(rows, 22):
            for j, v in enumerate([i - 21, f"No{no}" if i == 22 else None, cam, "12:00", video, tid], 2):
                ws.cell(i, j, v)
    wb.save(path)


def test_target_book_restricts_targets(gallery, tmp_path):
    """Excel を対象にする: 検証用人物の一覧の追跡ID + 同一人物に入れた追跡IDだけを検索先にする（既定は全追跡ID）。
    検索先の追跡IDの値は全追跡IDのときと同じ。画像数・追跡ID数・画像表は検索先（と検索元）の画像だけ。"""
    from compare_face.core.similarity_score.person_book import PERSON_BOOK_NAME, person_book_path
    book = person_book_path(gallery)
    # 一覧: №1 = 検索元 1・他人 5・比較対象に無い 99（追跡ID 4 は一覧に無い）。同一人物の行（_calc）は 1・2・3・99
    _write_book(book, {1: [("Cam1", "v1.mp4", 1), ("Cam2", "v2", "5"), ("Cam9", "x.mp4", 99)]})
    base, _ = _calc(gallery, tmp_path, thresholds=(40.0,))
    res, path = _calc(gallery, tmp_path, thresholds=(40.0,), target_book=book)
    labels = {i: t.label() for i, t in enumerate(res.tracks)}
    assert base.target_text == "" and res.tracks == base.tracks
    b0, b1 = base.block(0, 0), res.block(0, 0)
    assert {labels[int(t)] for t in b0.targets} == {"Cam2/v2/2", "Cam1/v1/4", "Cam2/v2/5"}
    assert {labels[int(t)] for t in b1.targets} == {"Cam2/v2/2", "Cam2/v2/5"}           # 一覧に無い 4 は入らない（3 は 40px 未満）
    keep = np.isin(b0.targets, b1.targets)
    for f in ("max", "mean", "median", "rep", "n_tgt", "n_tgt_rep", "times"):          # 検索先の値は全追跡IDのときと同じ
        assert np.array_equal(getattr(b0, f)[keep], getattr(b1, f)), f
    assert b1.n_src == b0.n_src and res.sources[0].same == base.sources[0].same
    assert res.counts == {"40": {"images": 8, "tracks": 3}} and base.counts == {"40": {"images": 11, "tracks": 4}}
    # 全追跡IDで算出してから絞る: 画像表は全追跡IDのまま、画像ペアの列は検索先の画像だけ（類似度は全追跡IDのときと同じ）
    assert len(res.img_height) == len(base.img_height) == 11
    assert {labels[int(t)] for t in res.img_track[b1.pair_img]} == {"Cam2/v2/2", "Cam2/v2/5"}
    assert np.array_equal(b1.pair_mat, b0.pair_mat[:, np.isin(base.img_track[b0.pair_img], b1.targets)])
    t = res.target_text
    # 一覧 3 件（1・5・99）+ 一覧に無い同一人物 2 件（2・3）。このうち 3（40px 未満）と 99（フォルダに無い）は入らない
    assert PERSON_BOOK_NAME in t and "1 人の追跡ID（3 件）" in t and "それ以外の追跡ID（2 件）" in t and "このうち 2 件は" in t
    assert load_result(path).target_text == t
    # 使ったときだけファイルに書く（既定の設定の算出結果は、項目を知らない以前のツールでも読める）
    meta = lambda p: json.loads(str(np.load(p)["meta"]))           # noqa: E731
    assert "target_text" in meta(path) and "min_aspect" not in meta(path)
    models = (_MeanExtractor(), get_aligner("なし"))
    _, p0 = run_score_calc(gallery, TrackKey("Cam1", "v1", "1"), [], models=models, out_path=tmp_path / "t0.npz", thresholds=(40.0,))
    assert not {"target_text", "min_aspect"} & set(meta(p0))
    # 一覧に無い追跡IDも検索元にでき、ほかの検索元の検索先にもなる（役割によって追跡IDの扱いを変えない）
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2")]
    r4, _ = run_score_calc(gallery, [TrackKey("Cam1", "v1", "4"), TrackKey("Cam1", "v1", "1")], groups, models=models,
                           out_path=tmp_path / "t4.npz", thresholds=(40.0,), target_book=book)
    assert r4.block(0, 0).n_src == 3 and {labels[int(x)] for x in r4.block(0, 0).targets} == {"Cam1/v1/1", "Cam2/v2/2", "Cam2/v2/5"}
    assert {labels[int(x)] for x in r4.block(1, 0).targets} == {"Cam1/v1/4", "Cam2/v2/2", "Cam2/v2/5"}
    # 検索元が顔画像のときは、人物A〜E ではなく「同一人物の追跡ID」を検索先に足す（人物A〜E の 4 は入らない）
    img = gallery / "run" / "Cam1" / "v1" / "1" / "20260311_120030_000_face.jpg"      # 追跡ID 1 の 50px の画像
    ri, _ = run_score_calc(gallery, img, [parse_group("Cam1|v1|4")], [TrackKey("Cam2", "v2", "2")], models=models,
                           out_path=tmp_path / "ti.npz", thresholds=(40.0,), target_book=book)
    assert {labels[int(x)] for x in ri.block(0, 0).targets} == {"Cam2/v2/2", "Cam2/v2/5"}
    # 一覧が無い・追跡IDが無い・検索元自身しか無いときは、特徴量の計算の前に止める（models を使うと AttributeError になる）
    boom = (object(), object())
    with pytest.raises(ValueError, match="見つかりません"):
        _calc(gallery, tmp_path, thresholds=(40.0,), target_book=tmp_path / "none.xlsx")
    empty = tmp_path / "empty.xlsx"
    _write_book(empty, {2: []})
    with pytest.raises(ValueError, match="追跡IDがありません"):
        _calc(gallery, tmp_path, thresholds=(40.0,), target_book=empty)
    only = tmp_path / "only.xlsx"
    _write_book(only, {1: [("Cam1", "v1", 1)]})
    with pytest.raises(ValueError, match="検索元自身のほかに"):
        run_score_calc(gallery, TrackKey("Cam1", "v1", "1"), [parse_group("Cam1|v1|1&Cam1|v1|3")], models=boom,
                       out_path=tmp_path / "x.npz", thresholds=(40.0,), target_book=only)
    # レポートのサマリに検索先の行、分布図の注記に検索先の範囲（全追跡IDのときはどちらも出さない）
    for r, want in ((res, True), (base, False)):
        out = tmp_path / f"book_{want}.xlsx"
        write_score_report(out, r)
        wb = openpyxl.load_workbook(out)
        heads = [wb["サマリ"].cell(i, 1).value for i in range(1, 40)]
        assert ("検索先" in heads) == want
        text = " ".join(str(c.value) for ws in wb.worksheets for row in ws.iter_rows() for c in row if isinstance(c.value, str))
        assert ("検索先は Excel の人物の追跡IDだけ" in text) == want


def _sheet_xml(path, name):
    with zipfile.ZipFile(path) as z:
        wb = z.read("xl/workbook.xml").decode()
        rels = z.read("xl/_rels/workbook.xml.rels").decode()
        rid = re.search(rf'<sheet [^>]*name="{name}"[^>]*r:id="([^"]+)"', wb).group(1)
        target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"|Target="([^"]+)"[^>]*Id="{rid}"', rels)
        t = (target.group(1) or target.group(2)).lstrip("/")
        return z.read(t if t.startswith("xl/") else "xl/" + t).decode()


def _stored_borders(path, name) -> dict[str, dict[str, str]]:
    """保存した XML のセルの罫線（セル → {辺: 太さ}）。openpyxl で読むと結合の罫線が書き換わるので、XML を直接読む。"""
    xml = _sheet_xml(path, name)
    with zipfile.ZipFile(path) as z:
        st = z.read("xl/styles.xml").decode()
    xfs = re.findall(r"<xf [^>]*?/>|<xf [^>]*?>.*?</xf>", st.split("<cellXfs")[1].split("</cellXfs>")[0], re.S)
    borders = re.findall(r"<border/>|<border>.*?</border>|<border [^>]*>.*?</border>", st.split("<borders")[1].split("</borders>")[0], re.S)
    out = {}
    for ref, s in re.findall(r'<c r="([A-Z]+\d+)"[^>]*?s="(\d+)"', xml):
        b = borders[int(re.search(r'borderId="(\d+)"', xfs[int(s)]).group(1))]
        out[ref] = dict(re.findall(r'<(left|right|top|bottom) style="(\w+)"', b))
    return out


def _check_topk_formula(wb, res):
    """上位k%平均の数式（類似度データの「列」「行」から k% の組の数の位置の累積和 ÷ 組の数）を評価すると、どの k でも Python の値と同じ。
    一覧の O・P・Q 列 = 上位k%平均の 1〜3 つ目で、それぞれサマリの B3・B4・B5（名前 TOPK_PCT1〜3）を参照する。"""
    ls, ds = wb[list_sheet_name(res)], wb[SHEET_DATA]
    from openpyxl.utils import column_index_from_string
    rows = {}
    for r in range(2, ls.max_row + 1):
        rows.setdefault((ls.cell(r, 1).value, ls.cell(r, 2).value), []).append(r)
    n_checked = 0
    for si, src in enumerate(res.sources):
        for ti, th in enumerate(res.thresholds):
            blk = res.block(si, ti)
            lab = {res.tracks[int(t)].track_id: i for i, t in enumerate(blk.targets)}
            for r in rows.get((src.label, res.th_text(th)), []):
                n_pairs, start, col = ls.cell(r, 10).value, ls.cell(r, 20).value, ls.cell(r, 21).value
                for j, c in enumerate((15, 16, 17), 1):
                    f = ls.cell(r, c).value
                    assert f.startswith(f"=INDEX('類似度データ'!${col}:${col},$T{r}+") and f"TOPK_PCT{j}/100" in f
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
    info = write_score_report(out, res, (60, 75, 90), str(path))
    assert info["formula"] and info["charts"] == 1 * 2 * 3 * 7
    wb = openpyxl.load_workbook(out)
    # 見るシートはサマリ・分布図 6 枚（方法ごと。上位k%平均は k の値の名前）・一覧。図の補助・類似度データは隠す
    dist = ["最大値", "平均値", "中央値", "上位60%平均", "上位75%平均", "上位90%平均", "代表ベクトル"]
    assert list_sheet_name(res) == "Cam1_v1_1"                              # 一覧のシート名 = 検索元（カメラ_動画_追跡ID）
    assert wb.sheetnames == ["サマリ"] + dist + ["Cam1_v1_1", "図の補助", "類似度データ"]
    assert [ws.sheet_state for ws in wb.worksheets] == ["visible"] * 9 + ["hidden", "hidden"]
    assert wb.active.title == "サマリ"
    for j, (k, cell) in enumerate(zip((60, 75, 90), ("$B$3", "$B$4", "$B$5")), 1):      # k のセル 3 つ
        assert wb["サマリ"][cell.replace("$", "")].value == k
        assert wb.defined_names[f"TOPK_PCT{j}"].attr_text == f"'サマリ'!{cell}"
    for name in dist:
        ws = wb[name]
        assert len(ws._charts) == 2 * 3                                   # カメラ 2 段 × 閾値 3 列
        assert ws["F3"].value.startswith("20px 以上の画像（総追跡ID数：5）")
        assert ws["J3"].border.left.style == "thick" and ws["J3"].border.left.color.rgb == "FFFF0000"   # 40px の列の赤枠
        assert ws["M5"].border.right.style == "thick" and ws["J10"].border.bottom.style == "thick"    # 全カメラの 5 段（6〜10 行）まで
        assert ws["C6"].value == "全カメラまとめた上位\n（1〜50 位）"
        assert ws["F3"].border.left.style != "thick"
        assert ws["F4"].fill.fgColor.rgb == "FFE4DFEC" and ws["F5"].fill.fgColor.rgb == "FFFCE4D6"      # Cam2 紫・Cam1 橙
    ls = wb[list_sheet_name(res)]
    assert ls["O2"].value.startswith("=INDEX('類似度データ'!$A:$A,$T2+")
    assert [ls.cell(1, c).value for c in range(11, 15)] == ["最大値", "最小値", "平均値", "中央値"] and ls["R1"].value == "代表ベクトル"
    assert info["data_values"] == res.total_pairs() and info["data_cols"] == 1
    _check_topk_formula(wb, res)
    # 数式セルに計算済みの値が入っている（保護ビューでも見える）。見出しも k の数式
    xml = _sheet_xml(out, list_sheet_name(res))
    blk0 = res.block(0, 0)
    i0 = [res.tracks[int(t)].track_id for t in blk0.targets].index(str(ls["E2"].value))
    for col, k in zip("OPQ", (60, 75, 90)):
        m = re.search(rf'<c r="{col}2"[^>]*><f>[^<]*</f><v>([^<]+)</v></c>', xml)
        assert m and float(m.group(1)) == pytest.approx(blk0.topk(k)[i0])
        assert re.search(rf'<c r="{col}1"[^>]*t="str"><f>[^<]*TOPK_PCT[^<]*</f><v>上位{k}%平均</v></c>', xml.replace("&quot;", '"'))
    assert '<v />' not in xml and "<v/>" not in xml
    aux = _sheet_xml(out, "図の補助")
    assert re.search(r't="str"><f>[^<]*TEXT\(K\d+,[^<]*</f><v>他人の最高 ID\d+ \d+:\d\d</v>', aux.replace("&quot;", '"'))
    summ = wb["サマリ"]
    assert summ["A1"].value == "類似スコアレポート（追跡ID単位）"
    labels = [summ.cell(r, 1).value for r in range(1, 40)]
    for want in ("単位", "比較対象フォルダ", "算出結果ファイル", "モデル", "比較対象の画像数・追跡ID数",
                 "同一人物の追跡IDのスコア・他人の最高との差・順位", "検索元の顔画像", "スコアの出し方", "見方・注意"):
        assert want in labels
    # 要らない行（算出日時・出力日時、顔の採用基準、検索元の一覧、同一人物の追跡ID情報）は出さない
    for gone in ("算出日時 / 出力日時", "顔の採用基準", "同一人物の追跡ID情報", "同一人物の追跡ID（検索元が画像）"):
        assert gone not in labels
    assert labels.count("検索元") == 1 and summ.cell(labels.index("検索元") + 1, 2).value == "Cam1/v1/1"   # 条件の行に 1 回だけ
    # 同一人物の表: B〜D = カメラ・追跡ID・出現時間（秒まで）、E 列から方法ごとに スコア・差・順位。値は一覧の値と同じ
    hr = labels.index("同一人物の追跡ID") + 1                             # 表の見出し（検索元の列は無い）
    assert [summ.cell(hr + 1, c).value for c in range(1, 7)] == ["カメラ", "追跡ID", "出現時間", "スコア", "差", "順位"]
    assert summ.cell(hr + 2, 1).value == "Cam2" and summ.cell(hr + 2, 2).value == 2
    t2 = res.tracks[[t.label() for t in res.tracks].index("Cam2/v2/2")].first_time
    from datetime import datetime
    tcell = summ.cell(hr + 2, 3)
    assert tcell.number_format == "h:mm:ss" and tcell.value.strftime("%H:%M:%S") == datetime.fromtimestamp(t2).strftime("%H:%M:%S")
    # 上位k%平均の列の見出しは k の数式
    heads = [summ.cell(hr, c).value for c in range(4, 4 + 3 * 7, 3)]      # 閾値 3 つなので見出しの後ろに（20px 以上）
    assert heads[:3] == ["最大値（20px 以上）", "平均値（20px 以上）", "中央値（20px 以上）"] and heads[6] == "代表ベクトル（20px 以上）"
    assert all(h.startswith(f'="上位"&TOPK_PCT{j}') for j, h in enumerate(heads[3:6], 1))
    # 検索元の顔画像: 検索元（追跡ID）の 40px 以上の画像（3 枚）をサマリに貼る
    assert len(wb["サマリ"]._images) == res.block(0, 1).n_src == 3


def test_excel_data_split_into_columns(gallery, tmp_path):
    """累積和が 1 列に収まらないときは列を分ける（検索先 1 つぶんは列をまたがない）。収まらなければ数式にしない。"""
    res, path = _calc(gallery, tmp_path, all_sources=True)
    out = tmp_path / "cols.xlsx"
    big = max(int(np.max(np.diff(b.offsets))) for b in res.blocks.values() if len(b.offsets) > 1)
    info = write_score_report(out, res, KS, str(path), rows_per_col=res.total_pairs() // 2 + big)   # 2 列以上・上限以内
    assert info["formula"] and info["data_cols"] > 1 and info["data_values"] == res.total_pairs()
    wb = openpyxl.load_workbook(out)
    ls = wb[list_sheet_name(res)]                                           # 検索元が 3 つ → 「一覧」
    assert ls.title == "一覧"
    assert {ls.cell(r, 21).value for r in range(2, ls.max_row + 1)} == \
        {chr(ord("A") + j) for j in range(info["data_cols"])}
    _check_topk_formula(wb, res)
    assert not write_score_report(tmp_path / "s.xlsx", res, KS, rows_per_col=3)["formula"]   # 上限の列数でも収まらない


def test_excel_static_mode(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    out = tmp_path / "static.xlsx"
    info = write_score_report(out, res, (50, 30, 95), str(path), formula=False)
    assert not info["formula"]
    wb = openpyxl.load_workbook(out)
    assert SHEET_DATA not in wb.sheetnames
    ls = wb[list_sheet_name(res)]
    blk = res.block(0, 0)
    first = {res.tracks[int(t)].track_id: i for i, t in enumerate(blk.targets)}
    for col, k in zip("OPQ", (50, 30, 95)):             # k は入れた順（並べ替えない）
        assert ls[f"{col}1"].value == f"上位{k}%平均"
        assert isinstance(ls[f"{col}2"].value, float) and ls[f"{col}2"].value == pytest.approx(blk.topk(k)[first[str(ls["E2"].value)]])
        assert wb[f"上位{k}%平均"]["B1"].value.startswith(f"類似スコアの分布図（上位{k}%平均")
    assert wb["サマリ"]["C3"].value.startswith("← 組の数")
    assert [wb["サマリ"][c].value for c in ("B3", "B4", "B5")] == [50, 30, 95]


# ---- 検索元が画像 1 枚（比較対象の画像と同じ条件で扱う） ----
def _calc_image(gallery, tmp_path, image, same=""):
    return run_score_calc(gallery, image, [], same_line_keys=parse_group(same) if same else None,
                          models=(_MeanExtractor(), get_aligner("なし")), out_path=tmp_path / "out" / "img.npz", thresholds=TH3)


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
    # 画像ペア単位: 検索元は比較対象のその画像 1 枚（画像表の番号・名前が同じ）
    pv = res.pair_view(0, 0)
    assert set(pv.src_img.tolist()) == {int(res.block(0, 0).src_img[0])} and res.image_label(int(pv.src_img[0])) == img.name
    # 検索元セット（比較対象フォルダ直下の「検索元」）にコピーした画像も、元の画像に結び付いて同じ結果になる
    copy = gallery / QUERY_SETS_DIR_NAME / "A" / img.name
    copy.parent.mkdir(parents=True)
    shutil.copy2(img, copy)
    res2, _ = _calc_image(gallery, tmp_path, copy, "Cam1|v1.mp4|1")
    assert res2.sources[0].track == src.track and [res2.block(0, ti).n_src for ti in range(3)] == [1, 1, 0]
    for ti in range(2):
        b1, b2 = res.block(0, ti), res2.block(0, ti)
        assert np.array_equal(b1.targets, b2.targets) and np.allclose(b1.max, b2.max)
    # Excel: 見方に画像のときの同一人物の決め方。検索元の顔画像は指定した画像 1 枚
    out = tmp_path / "img.xlsx"
    write_score_report(out, res)
    wb = openpyxl.load_workbook(out)
    assert any(str(wb["サマリ"].cell(r, 2).value).startswith("検索元が顔画像のときは") for r in range(1, 60))
    assert len(wb["サマリ"]._images) == 1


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
        for m in CHART_METHODS:
            preview_figure(res, 0, ti, m, KS)
        rows = same_rank_rows(res, 0, ti, KS)
        assert [r[0] for r in rows] == ["Cam2 ID2", "Cam1 ID3"]                    # Excel のサマリと同じ並び（カメラIDの大きい順）
        assert set(rows[0][1]) == set(METHODS)
    assert all(v is None for _, row in same_rank_rows(res, 0, 2, KS) for v in row.values())
    write_score_report(tmp_path / "empty.xlsx", res, KS)


def test_excel_charts_and_formats(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path, all_sources=True)
    out = tmp_path / "fmt.xlsx"
    write_score_report(out, res, None, str(path))          # None = 算出時の k（既定 50 / 75 / 90）
    with zipfile.ZipFile(out) as z:
        charts = [n for n in z.namelist() if n.startswith("xl/charts/chart")]
        assert charts and all('<autoTitleDeleted val="1" />' in z.read(n).decode() for n in charts)   # 自動タイトルを出さない
        assert not [n for n in z.namelist() if n.startswith("xl/tmp")]
    wb = openpyxl.load_workbook(out)
    rules = [r for rng in wb["サマリ"].conditional_formatting for r in rng.rules]
    assert rules and all(r.type == "expression" and r.formula[0].startswith("AND(ISNUMBER(") for r in rules)   # 「—」には色を付けない
    # 図の補助の「このカメラの他人の最高・平均」は、一覧のその段の他人の値の最大・平均（保存済みの値）
    wv = openpyxl.load_workbook(out, data_only=True)
    ls, aux = wv[list_sheet_name(res)], wv["図の補助"]
    col = {"最大値": 11, "平均値": 13, "中央値": 14, "上位50%平均": 15, "上位75%平均": 16, "上位90%平均": 17, "代表ベクトル": 18}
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
    assert {aux.cell(h, 1).value for h in range(2, aux.max_row + 1)} == set(DIST_SHEETS)
    with pytest.raises(ValueError, match="多すぎ"):
        write_score_report(tmp_path / "x.xlsx", res, KS, formula=True, rows_per_col=3)
    with pytest.raises(ValueError, match="違う値"):
        write_score_report(tmp_path / "x.xlsx", res, (75, 75, 90))



# ---- 既定の閾値（40px 以上の 1 通り。類似確率と同じ） ----
def test_default_threshold_is_40px_or_more(gallery, tmp_path):
    _track(gallery, "Cam1", "v1", 8, (200, 30, 30), [40, 39], start=56)     # ちょうど 40px は入る・39px は入らない
    assert THRESHOLDS == (40.0,)
    res, _ = _calc(gallery, tmp_path, thresholds=THRESHOLDS)
    labels = {i: t.label() for i, t in enumerate(res.tracks)}
    assert res.thresholds == (40.0,) and res.version == 3 and res.height_ge and res.th_text(40) == "40px 以上"
    assert "40px 以上の画像だけを使い" in res.adopt_text
    assert res.counts == {"40": {"images": 12, "tracks": 5}}
    blk = res.block(0, 0)
    i8 = [labels[int(t)] for t in blk.targets].index("Cam1/v1/8")
    assert blk.n_tgt[i8] == 1 and blk.n_src == 3
    out = tmp_path / "def.xlsx"
    info = write_score_report(out, res)
    assert info["charts"] == 2 * 7                                         # カメラ 2 段 × 閾値 1 列 × 方法 7
    wb = openpyxl.load_workbook(out)
    for name in DIST_SHEETS:
        ws = wb[name]
        assert len(ws._charts) == 2 and ws["F3"].value.startswith("40px 以上の画像（総追跡ID数：5）")
        assert ws["F3"].border.left.style != "thick"                       # 1 列なら赤枠で囲まない
        assert ws.column_dimensions["I"].width == 38                       # 1 列なら図を横に広げる
    assert wb["平均値"]["B1"].value == "類似スコアの分布図（平均値・顔の高さ 40px 以上）"
    assert wb[list_sheet_name(res)]["B2"].value == "40px 以上"
    # 上位k%平均の表題は k の数式（k を書き換えると変わる）。保存した値は今の k
    for j, k in enumerate(KS, 1):
        xml = _sheet_xml(out, f"上位{k:g}%平均")
        assert re.search(rf'<c r="B1"[^>]*t="str"><f>[^<]*TOPK_PCT{j}[^<]*</f><v>類似スコアの分布図（上位{k:g}%平均・顔の高さ 40px 以上）</v></c>',
                         xml.replace("&quot;", '"'))
    # 分布図の段の同一人物・検索元の時刻は秒まで
    labels = "".join(str(ws.cell(r, 3).value) for ws in [wb["平均値"]] for r in range(4, 6))
    assert re.search(r"ID2（\d+:\d\d:\d\d）", labels) and re.search(r"ID1（\d+:\d\d:\d\d）", labels)


# ---- 画像ペア単位 ----
def test_pair_data_matches_track_scores(gallery, tmp_path):
    """画像ペアの類似度は追跡ID単位のスコアと同じ行列から取る（追跡IDごとの組の数・並べ替えた値・平均が一致する）。"""
    res, _ = _calc(gallery, tmp_path, all_sources=True)
    assert len(res.img_name) == len(res.img_track) == len(res.img_time) == len(res.img_height) == 14   # 20px 以上の採用画像
    for (si, ti), blk in res.blocks.items():
        pv = res.pair_view(si, ti)
        assert len(pv) == blk.n_src * int(blk.n_pairs.sum() // max(blk.n_src, 1)) == int(blk.n_pairs.sum())
        assert np.all(res.img_height[pv.tgt_img] >= res.thresholds[ti]) and np.all(res.img_track[pv.tgt_img] == pv.track)
        src = res.sources[si]
        assert np.all(res.img_track[blk.src_img] == src.track)                       # 検索元の画像 = 検索元の追跡IDの画像
        assert src.track not in set(pv.track.tolist())                                 # 検索元の追跡IDは検索先に入れない
        for i, t in enumerate(blk.targets):
            v = pv.sims[pv.track == t]
            assert np.array_equal(np.sort(v)[::-1], blk.pair_sims(i))
            assert float(np.mean(v, dtype=np.float64)) == pytest.approx(blk.mean[i], abs=1e-12)
        assert np.array_equal(pv.same, np.isin(pv.track, list(src.same)))


def test_pair_ranks_match_brute_force(gallery, tmp_path):
    res, _ = _calc(gallery, tmp_path, all_sources=True)
    for (si, ti) in res.blocks:
        pv = res.pair_view(si, ti)
        oth = pv.sims[~pv.same]
        tracks = sorted(res.same_set(si))
        for t, st in zip(tracks, pair_same_stats(pv, tracks)):
            v = pv.sims[pv.same & (pv.track == t)]
            if not len(v):
                assert st is None
                continue
            ranks = [rank_among_others(float(x), oth) for x in v]
            assert ranks_among_others(v, oth).tolist() == ranks
            assert (st.n, st.best_rank, st.worst_rank, st.n_first) == (len(v), min(ranks), max(ranks), ranks.count(1))
            assert st.max == pytest.approx(float(v.max())) and st.diff == pytest.approx(float(v.max()) - float(oth.max()))
    assert ranks_among_others([0.5, 0.3], np.array([0.1, 0.5, 0.2])).tolist() == [1, 2]   # 同点は上位


def test_pair_round_trip_and_old_version(gallery, tmp_path):
    res, path = _calc(gallery, tmp_path)
    back = load_result(path)
    assert back.version == 3 and back.has_pairs and back.total_image_pairs() == res.total_image_pairs() > 0
    for f in ("img_track", "img_time", "img_name", "img_height", "img_rel"):
        assert np.array_equal(getattr(back, f), getattr(res, f))
    for key, b in res.blocks.items():
        for f in ("src_img", "pair_img", "pair_mat"):
            assert np.array_equal(getattr(back.blocks[key], f), getattr(b, f))
    with np.load(path) as z:
        files = {k: z[k] for k in z.files}

    def save_as(name, drop, edit):
        arrays = {k: v for k, v in files.items() if not drop(k)}
        meta = json.loads(str(arrays["meta"]))
        meta.pop("topk_pcts")
        meta["topk_pct"] = 60.0                        # 版 2 以前は k が 1 つ
        edit(meta)
        arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        np.savez_compressed(tmp_path / name, **arrays)
        return load_result(tmp_path / name)

    # 版 2（k が 1 つ・相対パスなし）: k は既定の 3 つ。画像のパスは比較対象フォルダからファイル名で探す（版 3 と同じ画像）
    v2 = save_as("v2.npz", lambda k: k == "img_rel", lambda m: m.update(version=2))
    assert v2.version == 2 and v2.has_pairs and v2.topk_pcts == KS and len(v2.img_rel) == 0
    ids = list(range(len(v2.img_name)))
    # 同じ動画の別の追跡IDのフォルダに同じ名前の画像があっても、その追跡IDのフォルダの画像を選ぶ
    decoy = gallery / "run" / "Cam1" / "v1" / "4" / str(v2.img_name[0])
    shutil.copy2(back.image_paths([0])[0], decoy)
    assert v2.image_paths(ids) == back.image_paths(ids)
    decoy.unlink()
    write_score_report(tmp_path / "v2.xlsx", v2)
    assert len(openpyxl.load_workbook(tmp_path / "v2.xlsx")["サマリ"]._images) == 3     # 検索元の顔画像も貼れる
    # 以前の版（版の無い meta・画像ペアのデータなし）: 追跡ID単位は出せる（表記は「超」）、画像ペア単位は出せない
    o = save_as("old.npz", lambda k: k.startswith("img_") or k.endswith(("_src_img", "_pair_img", "_pair_mat")),
                lambda m: m.pop("version"))
    assert o.version == 1 and not o.has_pairs and not o.height_ge and o.th_text(40) == "40px 超" and o.total_image_pairs() == 0
    assert o.topk_pcts == KS
    write_score_report(tmp_path / "old.xlsx", o)
    wb = openpyxl.load_workbook(tmp_path / "old.xlsx")
    assert wb["平均値"]["F3"].value.startswith("20px 超の画像")
    assert any(str(wb["サマリ"].cell(r, 2).value).startswith("（以前の版の算出結果") for r in range(1, 60))
    from compare_face.core.similarity_score.excel_pairs import write_pair_report
    with pytest.raises(ValueError, match="画像ペアのデータがありません"):
        write_pair_report(tmp_path / "x.xlsx", o)
    with pytest.raises(ValueError, match="画像ペアのデータがありません"):
        o.pair_view(0, 0)


def test_pair_excel(gallery, tmp_path):
    from compare_face.core.similarity_score.excel_pairs import write_pair_report
    res, path = _calc(gallery, tmp_path, all_sources=True)
    out = tmp_path / report_filename(unit="pair")
    assert out.name.startswith("類似スコアレポート_画像ペア_")
    info = write_pair_report(out, res, str(path))
    n_same = sum(int(res.pair_view(si, ti).same.sum()) for si, ti in res.blocks)
    assert info["list_rows"] == res.total_image_pairs() and info["same_rows"] == n_same
    assert info["charts"] == sum(1 for b in res.blocks.values() if b.n_src) * 2
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["サマリ", "本人の画像ペア", "分布図", "一覧", "図の補助"]          # 検索元が 3 つなので「一覧」
    assert [ws.sheet_state for ws in wb.worksheets] == ["visible"] * 4 + ["hidden"] and wb.active.title == "サマリ"
    summ = wb["サマリ"]
    assert summ["A1"].value == "類似スコアレポート（画像ペア単位）"
    labels = [summ.cell(r, 1).value for r in range(1, 60)]
    assert "画像ペアの数" in labels and "同一人物の追跡IDの画像ペア" in labels and "検索元ごとの画像ペア" in labels
    assert "検索元の顔画像" in labels
    for gone in ("算出日時 / 出力日時", "顔の採用基準", "同一人物の追跡ID情報"):
        assert gone not in labels
    # 同一人物の表: B〜D = カメラ・追跡ID・出現時間、E 列から閾値ごとの値
    hr = labels.index("同一人物の追跡IDの画像ペア") + 1 + 3
    assert summ.cell(hr, 1).value == "同一人物の追跡ID"
    assert [summ.cell(hr + 1, c).value for c in range(1, 5)] == ["カメラ", "追跡ID", "出現時間", "組数"]
    assert summ.cell(hr + 2, 1).value == "検索元: Cam1/v1/1"                      # 検索元が複数なら、検索元ごとに見出しの行
    assert (summ.cell(hr + 3, 1).value, summ.cell(hr + 3, 2).value) == ("Cam2", 2) and summ.cell(hr + 3, 3).number_format == "h:mm:ss"
    hr2 = labels.index("検索元ごとの画像ペア") + 2
    assert summ.cell(hr2, 1).value == "同一人物の追跡ID数" and summ.cell(hr2 + 1, 4).value == "検索元の画像数"
    assert summ.cell(hr2 + 2, 1).value == "Cam1/v1/1: 2" and summ.cell(hr2 + 2, 4).value == res.block(0, 0).n_src
    # 検索元の顔画像: 40px 以上の画像（Cam1/v1/1 は 3 枚・Cam2/v2/2 は 3 枚・Cam1/v1/3 は 30px だけなので無し）
    assert len(summ._images) == 6
    face_row = labels.index("検索元の顔画像") + 3
    assert summ.cell(face_row + 2, 1).value == "Cam1/v1/3" and "40px 以上の画像が無い" in summ.cell(face_row + 2, 2).value
    assert len(wb["分布図"]._charts) == info["charts"]
    ls = wb["一覧"]
    assert ls.max_row == res.total_image_pairs() + 1 and ls["A1"].value == "検索元" and ls["J1"].value == "類似度"
    # 一覧の各行 = 画像ペア 1 組。(検索元, 閾値, 検索元の画像, 追跡ID, 画像) → 類似度 が算出結果と一致する
    want = {}
    for (si, ti) in res.blocks:
        pv = res.pair_view(si, ti)
        for p in range(len(pv)):
            key = (res.sources[si].label, res.th_text(res.thresholds[ti]), res.image_label(int(pv.src_img[p])),
                   res.tracks[int(pv.track[p])].track_id, str(res.img_name[pv.tgt_img[p]]))
            want[key] = (float(pv.sims[p]), bool(pv.same[p]))
    got = {}
    for row in ls.iter_rows(min_row=2, values_only=True):
        got[(row[0], row[1], row[2], str(row[5]), row[6])] = (row[9], row[8] == "○")
    assert got == want
    assert ls["H2"].number_format == "yyyy/mm/dd hh:mm:ss" and ls["J2"].number_format == "0.0000"
    # 本人の画像ペア: 順位は他人の画像ペアの総当たりと同じ
    ss = wb["本人の画像ペア"]
    n = 0
    for row in ss.iter_rows(min_row=2, values_only=True):
        si = [s.label for s in res.sources].index(row[0])
        ti = [res.th_text(t) for t in res.thresholds].index(row[1])
        pv = res.pair_view(si, ti)
        assert row[9] == rank_among_others(row[8], pv.sims[~pv.same])
        n += 1
    assert n == n_same
    # 図の補助の他人の最高・平均は、一覧のその段の他人の画像ペアの最大・平均
    aux = wb["図の補助"]
    rows = list(ls.iter_rows(min_row=2, values_only=True))
    n_checked = 0
    for h in range(2, aux.max_row + 1):
        if aux.cell(h, 14).value:
            vals = [r[9] for r in rows if r[0] == aux.cell(h, 2).value and r[1] == aux.cell(h, 3).value
                    and r[3] == aux.cell(h, 4).value and r[8] != "○"]
            assert len(vals) == aux.cell(h, 14).value
            assert aux.cell(h, 7).value == pytest.approx(max(vals)) and aux.cell(h, 9).value == pytest.approx(np.mean(vals))
            n_checked += 1
    assert n_checked > 0
    # サマリの最良の順位は「本人の画像ペア」の最小と同じ
    with zipfile.ZipFile(out) as z:
        assert all('<autoTitleDeleted val="1" />' in z.read(c).decode() for c in z.namelist() if c.startswith("xl/charts/chart"))


def test_pair_excel_too_many_rows(gallery, tmp_path, monkeypatch):
    from compare_face.core.similarity_score import excel_pairs
    res, _ = _calc(gallery, tmp_path)
    monkeypatch.setattr(excel_pairs, "MAX_LIST_ROWS", res.total_image_pairs() - 1)
    with pytest.raises(ValueError, match="収まりません"):
        excel_pairs.write_pair_report(tmp_path / "big.xlsx", res)


def test_pair_preview(gallery, tmp_path):
    from compare_face.core.similarity_score.chart import pair_preview_figure, pair_same_rows
    res, _ = _calc(gallery, tmp_path)
    for ti in range(3):
        pair_preview_figure(res, 0, ti)
    rows = pair_same_rows(res, 0, 0)
    assert [r[0] for r in rows] == ["Cam2 ID2", "Cam1 ID3"]
    assert rows[1][1] is not None and pair_same_rows(res, 0, 1)[1][1] is None      # ID3 は 30px の画像だけ（40px 以上では無い）
    res.blocks[(0, 2)] = Block(n_src=res.block(0, 2).n_src, src_img=res.block(0, 2).src_img,
                               pair_mat=np.zeros((res.block(0, 2).n_src, 0), np.float32))
    pair_preview_figure(res, 0, 2)                                                    # 検索先が無いブロックでも落ちない


# ---- 類似確率と同じにしたもの（比較対象の条件・登場時刻・上位一覧・最小値）とフォント ----
def test_conditions_and_times_match_similarity_prob(gallery, tmp_path):
    """比較対象の追跡IDと登場時刻は類似確率（TrackIndex）と同じ: 全角文字のフォルダの画像は比較対象外、
    登場時刻は採用基準に外れる画像も含めた最早。"""
    from compare_face.core.report.gallery import entry_seconds, scan_gallery
    from compare_face.core.similarity_prob.spec import TrackIndex
    _track(gallery, "Cam1", "v1", 7, (90, 90, 90), [70, 70], start=55, visible=[False, True])   # 1 枚目は骨格ルールで外れる
    _track(gallery, "Cam2", "v2", 9, (200, 30, 30), [70, 70], start=57)
    d = gallery / "run" / "Cam2" / "v2"
    (d / "9" / "9.json").rename(d / "9" / "９.json")
    (d / "9").rename(d / "９")                                                       # 全角の「９」のフォルダ
    res, _ = _calc(gallery, tmp_path, thresholds=THRESHOLDS)
    labels = [t.label() for t in res.tracks]
    assert "Cam2/v2/９" not in labels and "Cam1/v1/7" in labels
    idx = TrackIndex(gallery)
    assert {k.label() for k in idx.tracks} == {labels[t] for t in set(res.img_track.tolist())}   # 40px 以上の画像のある追跡ID
    for t in res.tracks:
        assert t.first_time == idx.first_time[TrackKey(t.camera_id, t.video_name, t.track_id)]
    t7 = res.tracks[labels.index("Cam1/v1/7")]
    assert t7.first_time == min(entry_seconds(e) for e in scan_gallery(gallery) if e.track_id == "7")   # 外れた 1 枚目の時刻
    # 全角文字のフォルダの画像は検索元にもしない
    with pytest.raises(ValueError, match="全角文字"):
        _calc_image(gallery, tmp_path, d / "９" / "20260311_125700_000_face.jpg")
    # 一覧の登場時刻 = 追跡IDの登場時刻（分布図の横・サマリの出現時間と同じ）
    out = tmp_path / "t.xlsx"
    write_score_report(out, res)
    wb = openpyxl.load_workbook(out)
    blk = res.block(0, 0)
    times = res.target_times(0, 0)
    from datetime import datetime
    got = {(r[2], str(r[4])): r[5] for r in wb[list_sheet_name(res)].iter_rows(min_row=2, values_only=True)}
    for i, t in enumerate(blk.targets):
        tr = res.tracks[int(t)]
        assert got[(tr.camera_id, tr.track_id)].replace(microsecond=0) == datetime.fromtimestamp(times[i]).replace(microsecond=0)


def test_side_top_lists_and_min(gallery, tmp_path):
    """分布図のシートの図の右: そのカメラの統計と、そのシートのスコアの高い順の上位（類似確率の「確率 上位」と同じ件数・顔画像 1 枚）。
    検索元の下の「全カメラ」の段に全カメラの上位。最小値は N×M 組の最小。"""
    res, _ = _calc(gallery, tmp_path, thresholds=THRESHOLDS)
    out = tmp_path / "side.xlsx"
    write_score_report(out, res)
    wb = openpyxl.load_workbook(out)
    assert "上位一覧" not in wb.sheetnames
    blk = res.block(0, 0)
    tid = [res.tracks[int(t)].track_id for t in blk.targets]
    cam = [res.tracks[int(t)].camera_id for t in blk.targets]
    same = {res.tracks[t].track_id for t in res.same_set(0)}
    from compare_face.core.similarity_score.excel import _TimeAxis
    for sheet, m in (("最大値", "max"), ("平均値", "mean"), ("中央値", "median"), ("上位90%平均", "topk3"), ("代表ベクトル", "rep")):
        ws = wb[sheet]
        v = blk.values(m, KS)
        label = method_label(m, KS)
        # 列: B 検索元 / C〜E カメラ / F〜I 図 / J 統計 / K〜T 上位 10 件
        assert ws["J3"].value == f"そのカメラの{label}" and ws["K3"].value.startswith(f"{label}の高い順の上位 10 件")
        assert [ws.cell(r, 3).value.split("\n")[0] for r in (4, 5)] == ["Cam2", "Cam1"] and ws["C6"].value == "全カメラまとめた上位\n（1〜50 位）"
        n_img: dict[int, int] = {}
        for im in ws._images:
            n_img[im.anchor._from.row + 1] = n_img.get(im.anchor._from.row + 1, 0) + 1
        for r, scope in ((4, "Cam2"), (5, "Cam1"), (6, None)):
            idx = [i for i in range(len(tid)) if scope is None or cam[i] == scope]
            want = sorted(idx, key=lambda i: (-v[i], res.tracks[int(blk.targets[i])].first_time))
            got = [ws.cell(r, 11 + j).value for j in range(len(want))]
            assert [g.split("\n")[0] for g in got] == [f"{k + 1}位 ID{tid[i]}" for k, i in enumerate(want)]
            assert [float(g.split("\n")[-1]) for g in got] == pytest.approx([round(float(v[i]), 3) for i in want], abs=1e-9)
            assert [g.split("\n")[1] for g in got] == [res.tracks[int(blk.targets[i])].video_name for i in want]     # 映像ファイル名
            assert ws.cell(r, 11 + len(want)).value is None
            for k, i in enumerate(want):                                     # 同一人物は赤
                assert (ws.cell(r, 11 + k).font.color is not None and ws.cell(r, 11 + k).font.color.rgb == "FFE34948") == (tid[i] in same)
            assert n_img.get(r, 0) == len(want)                               # 顔画像 1 件 1 枚
            stats = ws.cell(r, 10).value
            vals = [float(v[i]) for i in idx]
            assert stats.startswith(f"件数 {len(idx)}\n最高 {max(vals):.3f} / 最低 {min(vals):.3f}")
            oth = [float(v[i]) for i in idx if tid[i] not in same]
            assert f"他人の最高 {max(oth):.3f}" in stats
            assert ("同一人物 ID2" in stats) == (scope in (None, "Cam2"))
        assert all(ws.cell(r, 10).value is None and ws.cell(r, 11).value is None for r in range(7, 11))   # 全カメラ 3 件なので 2 段目以降は空
        assert [ws.row_dimensions[r].height for r in range(4, 11)] == [96] * 7
        # 全カメラの段（6〜10 行）: C〜E と F〜I をそれぞれ 1 つに結合し、中に横線を引かない（上は 6 行目の上、下は 10 行目の下だけ）。
        # openpyxl は読み込むときに結合の罫線を書き換えるので、保存した XML の罫線で確かめる
        assert {"C6:E10", "F6:I10"} <= {str(m) for m in ws.merged_cells.ranges}
        assert ws["F6"].value.startswith("全カメラの上位は右")
        b = _stored_borders(out, sheet)
        assert b["F6"] == {"left": "thin", "top": "medium"} and b["I10"] == {"right": "thin", "bottom": "medium"}
        # カメラごとの段と全カメラの段の間（6 行目の上）に、C 列から図の右の最後の列（T）まで太線
        assert all(b.get(f"{c}6", {}).get("top") == "medium" for c in "CDEFGHIJKLMNOPQRST")
        assert all(b.get(f"{c}5", {}).get("top") != "medium" for c in "JKT")
        assert all("top" not in b.get(f"{c}{r}", {}) and ("bottom" not in b.get(f"{c}{r}", {}) or r == 10)
                   for r in range(6, 11) for c in "CDEFGHI" if r > 6)
        assert b["F5"].get("bottom") == "thin"                                        # カメラの段はそのまま
        assert all("top" not in b.get(f"B{r}", {}) for r in range(5, 11))           # 検索元の列（結合）の中にも横線なし
    # 一覧の最小値の列（N×M 組の最小）・登場時刻は秒未満を切り捨て
    ls = wb[list_sheet_name(res)]
    assert ls["L1"].value == "最小値"
    for row in ls.iter_rows(min_row=2, values_only=True):
        i = tid.index(str(row[4]))
        assert row[11] == pytest.approx(float(blk.pair_sims(i).min())) and row[11] <= row[12] <= row[10]
        assert row[5].microsecond == 0


def test_select_sources_and_reports_per_source(gallery, tmp_path):
    """検索元の追跡IDを複数選ぶと、1 つずつ検索元にする（値はその追跡IDだけを検索元にしたときと同じ）。レポートは検索元ごとに別のファイル。"""
    from compare_face.core.similarity_score.batch import write_reports
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2&Cam1|v1.mp4|3")]
    models = (_MeanExtractor(), get_aligner("なし"))
    picks = [TrackKey("Cam2", "v2", "2"), TrackKey("Cam1", "v1", "4"), TrackKey("Cam1", "v1", "1")]
    res, path = run_score_calc(gallery, picks, groups, models=models, out_path=tmp_path / "multi.npz")
    assert [s.label for s in res.sources] == ["Cam2/v2/2", "Cam1/v1/4", "Cam1/v1/1"]           # 選んだ順
    lab = {i: t.label() for i, t in enumerate(res.tracks)}
    assert {lab[t] for t in res.sources[0].same} == {"Cam1/v1/1"} and res.sources[1].same == []   # 同一人物は各自の行
    # Cam1/v1/3 は 30px の画像だけ（40px 以上の採用画像が無い）なので、類似確率と同じく同一人物に入れず「比較対象に無い追跡ID」にする
    assert res.missing == ["Cam1/v1/3"]
    for si, pk in enumerate(picks):
        one, _ = run_score_calc(gallery, pk, groups, models=models, out_path=tmp_path / f"one{si}.npz")
        a, b = res.block(si, 0), one.block(0, 0)
        assert np.array_equal(a.targets, b.targets) and np.array_equal(a.mean, b.mean) and np.array_equal(a.sorted_sims, b.sorted_sims)
        assert res.sources[si] == one.sources[0]
    with pytest.raises(ValueError, match="1 つ以上"):
        run_score_calc(gallery, [], groups, models=models, out_path=tmp_path / "none.npz")
    # 検索元ごとに別の Excel（名前 = 検索元のカメラ_動画名_追跡ID。日時は同じ）
    from datetime import datetime
    now = datetime(2026, 12, 9, 13, 0, 0)
    for unit, head in (("track", "類似スコアレポート_"), ("pair", "類似スコアレポート_画像ペア_")):
        outs, skipped = write_reports(tmp_path / unit, res, unit, None, str(path), now=now)
        assert skipped == []
        assert [p.name for p, _ in outs] == [f"{head}{t}_20261209_130000.xlsx" for t in (f"{s.camera_id}_{s.video_name}_{s.track_id}" for s in res.sources)]
        for (p, info), src in zip(outs, res.sources):
            wb = openpyxl.load_workbook(p)
            summ = wb["サマリ"]
            col_a = {summ.cell(r, 1).value for r in range(1, summ.max_row + 1)}
            assert src.label in col_a and not ({s.label for s in res.sources} - {src.label}) & col_a     # ほかの検索元は入らない
    # 同じカメラ・追跡IDが別の動画にもあるときも、動画名で区別される
    _track(gallery, "Cam1", "v9", 4, (90, 90, 90), [70, 70], start=58)
    res2, _ = run_score_calc(gallery, [TrackKey("Cam1", "v1", "4"), TrackKey("Cam1", "v9", "4")], groups, models=models,
                             out_path=tmp_path / "dup.npz")
    names = [p.name for p, _ in write_reports(tmp_path / "dup", res2, "track", now=now)[0]]
    assert names == ["類似スコアレポート_Cam1_v1_4_20261209_130000.xlsx", "類似スコアレポート_Cam1_v9_4_20261209_130000.xlsx"]


def test_reports_use_meiryo_ui(gallery, tmp_path):
    """Excel のフォントは Meiryo UI（既定のフォント・セル・リッチテキスト・グラフの文字）。"""
    from compare_face.core.similarity_score.excel_pairs import write_pair_report
    res, _ = _calc(gallery, tmp_path, thresholds=THRESHOLDS)
    for out, write in ((tmp_path / "t.xlsx", write_score_report), (tmp_path / "p.xlsx", write_pair_report)):
        write(out, res)
        with zipfile.ZipFile(out) as z:
            styles = z.read("xl/styles.xml").decode()
            charts = [z.read(n).decode() for n in z.namelist() if n.startswith("xl/charts/chart")]
            sheets = [z.read(n).decode() for n in z.namelist() if n.startswith("xl/worksheets/sheet")]
        assert set(re.findall(r'<name val="([^"]+)"', styles)) == {"Meiryo UI"}              # Calibri が残っていない
        assert charts and all('typeface="Meiryo UI"' in c and "Calibri" not in c for c in charts)
        assert set(m for s in sheets for m in re.findall(r'<rFont val="([^"]+)"', s)) <= {"Meiryo UI"}
        assert openpyxl.load_workbook(out)["サマリ"]["A1"].font.name == "Meiryo UI"


def test_per_source_files_review_fixes(gallery, tmp_path, monkeypatch):
    """検索元ごとのファイル: 画像ペアが 1 シートに収まらない検索元だけ飛ばす・比較対象に無い追跡IDはその検索元の行のものだけ。"""
    from compare_face.core.similarity_score import excel_pairs
    from compare_face.core.similarity_score.batch import write_reports
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2&Cam9|x.mp4|99"), parse_group("Cam2|v2.mp4|5&Cam8|y.mp4|88")]
    models = (_MeanExtractor(), get_aligner("なし"))
    res, _ = run_score_calc(gallery, [TrackKey("Cam1", "v1", "1"), TrackKey("Cam2", "v2", "5")], groups, models=models,
                            out_path=tmp_path / "m.npz")
    assert sorted(res.missing) == ["Cam8/y/88", "Cam9/x/99"]
    assert res.subset(0).missing == ["Cam9/x/99"] and res.subset(1).missing == ["Cam8/y/88"]     # その検索元の行のものだけ
    outs, _ = write_reports(tmp_path / "t", res, "track")
    for (path, _), want, other in zip(outs, ("Cam9/x/99", "Cam8/y/88"), ("Cam8/y/88", "Cam9/x/99")):
        text = " ".join(str(c.value) for row in openpyxl.load_workbook(path)["サマリ"].iter_rows() for c in row if c.value)
        assert want in text and other not in text
    # 画像ペアが収まらない検索元だけ飛ばし、ほかの検索元は書く
    sizes = [res.subset(si).total_image_pairs() for si in range(2)]
    monkeypatch.setattr(excel_pairs, "MAX_LIST_ROWS", min(sizes))
    assert sizes[0] != sizes[1]
    big = sizes.index(max(sizes))
    outs, skipped = write_reports(tmp_path / "p", res, "pair")
    assert len(outs) == 1 and len(skipped) == 1 and skipped[0].startswith(res.sources[big].label)
    assert outs[0][0].name.startswith("類似スコアレポート_画像ペア_" + (lambda s: f"{s.camera_id}_{s.video_name}_{s.track_id}")(res.sources[1 - big]))


def test_image_source_below_threshold_not_shown(gallery, tmp_path):
    """検索元の顔画像が閾値（40px）に届かず比べていないときは、サマリに「使った画像」として貼らない。"""
    img = gallery / "run" / "Cam1" / "v1" / "1" / "20260311_120000_000_face.jpg"      # 高さ 30px の画像
    res, _ = run_score_calc(gallery, img, [], models=(_MeanExtractor(), get_aligner("なし")), out_path=tmp_path / "i.npz")
    assert res.block(0, 0).n_src == 0
    out = tmp_path / "i.xlsx"
    write_score_report(out, res)
    ws = openpyxl.load_workbook(out)["サマリ"]
    assert len(ws._images) == 0
    assert any(str(ws.cell(r, 2).value).startswith("（40px 以上の画像ではないので比べていない") for r in range(1, ws.max_row + 1))


def test_picker_folders(tmp_path):
    """算出画面の「選択する」: 比較対象フォルダの Cam で始まるフォルダ（直下か、抽出の日時フォルダの下）→ 動画 → 追跡ID。"""
    pytest.importorskip("PySide6")
    from compare_face.ui.similarity_score_calc_screen import camera_dirs, key_text, sub_dirs
    for root, layout in ((tmp_path / "flat", ""), (tmp_path / "runs", "20261013104320")):
        for cam, video, tid in (("Cam2", "v2", "10"), ("Cam10", "v1", "2"), ("Cam2", "v3", "9"), ("Cam2", "v2", "old")):
            (root / layout / cam / video / tid).mkdir(parents=True, exist_ok=True)
        (root / "similarity_score").mkdir()
        (root / layout / "Cam2" / "Cam2-20261116-195915" / "3").mkdir(parents=True)        # 名前が Cam で始まる動画
        (root / QUERY_SETS_DIR_NAME / "cam4_test").mkdir(parents=True)                       # 検索元セット
        cams = camera_dirs(root)
        assert list(cams) == ["Cam2", "Cam10"]                                     # 自然な順・Cam で始まるフォルダだけ
        videos = sub_dirs(cams["Cam2"])
        assert list(videos) == ["Cam2-20261116-195915", "v2", "v3"] and list(sub_dirs(videos["v2"])) == ["10"]   # old は追跡IDにしない
    assert camera_dirs(tmp_path / "none") == {}
    assert key_text(TrackKey("Cam4", "20260311114210", "79")) == "Cam4|20260311114210|79"          # 拡張子なし
    assert parse_group("Cam4|20260311114210|79") == parse_group("Cam4|20260311114210.mp4|79")       # どちらの書き方でも同じ


def test_person_book(tmp_path):
    """検証用人物の一覧: シート名の №N = 人物No、B21 からの表の 1 行 = 1 追跡ID。追跡IDの無い行は skipped、空の行は飛ばす。"""
    from datetime import time
    from compare_face.core.similarity_score.person_book import PERSON_BOOK_NAME, person_book_path, read_person_book
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    heads = ["№", "人物", "ロケーション", "カメラID", "時間", "映像ファイル名", "映像開始時間", "追跡ID", "向き", "備考"]
    for title, rows in (("検証結果(№3)", [[1, "Cさん", "L", "Cam4", "12:09", "20260311114210.mp4", "11:42.10", 80, "右斜め正面"],
                                          [2, None, "L", "Cam3", time(12, 10), "20260311120205.mp4", "12:02.05", 29.0, "右斜め後ろ"],
                                          [3, None, "L", "Cam1", "12:38", "20260311122723.mp4", "12:27.23", None],     # 追跡IDなし
                                          [4, None, None, None, None, ".mp4", ":.", None]]),                         # 空の行
                        ("検証結果(№1)", [[1, "Aさん", "L", "Cam2", "12:10", "20260311113024", "", "172", ""],
                                          [2, None, "L", "Cam1", "12:11", "2026.03.11_1142", "", "5", ""]]),
                        ("メモ", [])):
        ws = wb.create_sheet(title)
        for j, h in enumerate(heads, 2):
            ws.cell(21, j, h)
        for i, row in enumerate(rows, 22):
            for j, v in enumerate(row, 2):
                ws.cell(i, j, v)
    path = person_book_path(tmp_path)
    assert path.name == PERSON_BOOK_NAME
    wb.save(path)
    book = read_person_book(path)
    assert list(book) == [1, 3]                                                  # 人物No の順。№ の無いシートは読まない
    c = book[3]
    assert c.name == "Cさん" and c.label() == "№3 Cさん（追跡ID 2 件）"
    assert [(t.key, t.time, t.direction) for t in c.tracks] == [(TrackKey("Cam4", "20260311114210", "80"), "12:09", "右斜め正面"),
                                                               (TrackKey("Cam3", "20260311120205", "29"), "12:10", "右斜め後ろ")]
    assert c.skipped == ["Cam1 20260311122723 12:38"]
    assert book[1].tracks[0].key == TrackKey("Cam2", "20260311113024", "172")   # 拡張子なしでも同じ
    assert book[1].tracks[1].key == parse_group("Cam1|2026.03.11_1142|5")[0]       # 途中の . は動画名の一部（拡張子として外さない）
    with pytest.raises(ValueError, match="見つかりません"):
        read_person_book(tmp_path / "none.xlsx")


def test_sources_without_images_are_skipped(gallery, tmp_path):
    """検索元を複数選んだとき、採用できる顔画像の無い追跡IDだけ飛ばして残りを算出する（全部無ければ特徴量の計算の前に止める）。"""
    _track(gallery, "Cam1", "v1", 7, (90, 90, 90), [70, 70], start=55, visible=[False, False])   # 全部骨格ルールで外れる
    models = (_MeanExtractor(), get_aligner("なし"))
    groups = [parse_group("Cam1|v1|1&Cam1|v1|7")]
    res, path = run_score_calc(gallery, [TrackKey("Cam1", "v1", "7"), TrackKey("Cam1", "v1", "1")], groups, models=models,
                               out_path=tmp_path / "s.npz")
    assert [s.label for s in res.sources] == ["Cam1/v1/1"] and res.skipped_sources == ["Cam1/v1/7"]
    assert "Cam1/v1/7" in res.missing and load_result(path).skipped_sources == ["Cam1/v1/7"]
    res3, _ = run_score_calc(gallery, [TrackKey("Cam1", "v1", "3"), TrackKey("Cam1", "v1", "1")], groups, models=models,
                             out_path=tmp_path / "small.npz")                      # Cam1/v1/3 は 30px の画像だけ
    assert [s.label for s in res3.sources] == ["Cam1/v1/1"] and res3.skipped_sources == ["Cam1/v1/3"]
    with pytest.raises(ValueError, match="どれにも"):
        run_score_calc(gallery, [TrackKey("Cam1", "v1", "7"), TrackKey("Cam9", "x", "1")], groups, models=models, out_path=tmp_path / "n.npz")
    with pytest.raises(ValueError, match="40px 以上の採用画像がありません: Cam1/v1/7"):
        run_score_calc(gallery, TrackKey("Cam1", "v1", "7"), groups, models=models, out_path=tmp_path / "o.npz")


def test_image_source_fullwidth_original(gallery, tmp_path):
    """検索元の顔画像の全角フォルダの判定は、元の画像の場所で行う（検索元セットへのコピーの置き場所ではない）。"""
    _track(gallery, "Cam2", "v2", 9, (200, 30, 30), [70, 70], start=57)
    d = gallery / "run" / "Cam2" / "v2"
    (d / "9" / "9.json").rename(d / "9" / "９.json")
    (d / "9").rename(d / "９")
    src = d / "９" / "20260311_125700_000_face.jpg"
    copy = gallery / QUERY_SETS_DIR_NAME / "setA" / src.name                        # 英字のセット名でも、元の画像が全角フォルダなら使わない
    copy.parent.mkdir(parents=True)
    shutil.copy2(src, copy)
    with pytest.raises(ValueError, match="元の画像のフォルダ名"):
        _calc_image(gallery, tmp_path, copy)
    ok = gallery / "run" / "Cam2" / "v2" / "2" / "20260311_121100_000_face.jpg"   # 普通の画像のコピーは、日本語のセット名でも使える
    copy2 = gallery / QUERY_SETS_DIR_NAME / "テスト" / ok.name
    copy2.parent.mkdir(parents=True)
    shutil.copy2(ok, copy2)
    res, _ = _calc_image(gallery, tmp_path, copy2)
    assert res.sources[0].camera_id == "Cam2" and res.sources[0].track_id == "2"
