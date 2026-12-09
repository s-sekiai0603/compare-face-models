"""類似確率（core/similarity_prob）。GPU・モデル重みなしで通る。"""
import json

import numpy as np
import openpyxl
import pytest

from compare_face.core.common.imageio import imwrite
from compare_face.core.landmarks import get_aligner
from compare_face.core.similarity_prob.beta import fit_beta, probability
from compare_face.core.similarity_prob.ini_io import ProbParams, read_ini, write_ini
from compare_face.core.similarity_prob.pairs import (
    MIN_DIFF_IMAGE_PAIRS, required_diff_image_pairs, same_pairs, suggest_diff_pairs,
)
from compare_face.core.similarity_prob.param_run import run_param_calc
from compare_face.core.similarity_prob.report import run_similarity_report
from compare_face.core.similarity_prob.spec import TrackIndex, TrackKey, format_groups, parse_group, parse_groups
from test_query_set import _MeanExtractor

COLORS = {1: (200, 30, 30), 2: (190, 40, 40), 3: (195, 35, 35), 4: (30, 30, 200), 5: (40, 40, 190), 6: (30, 200, 30)}


def _track(root, cam, video, tid, n=4, color=None, face_height=60, shoulder=None, start=0):
    d = root / cam / video / str(tid)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(tid * 100 + start)
    color = color or COLORS[tid]
    images = []
    for k in range(n):
        ts = f"20260311_12{start + k:02d}00_000"
        img = np.clip(np.array(color, np.float64) + rng.normal(0, 8, (40, 36, 3)), 0, 255).astype(np.uint8)
        assert imwrite(d / f"{ts}_face.jpg", img)
        im = {"file_face": f"{ts}_face.jpg", "gate_ok": True, "face_visible": True, "face_bbox_xyxy": [0, 0, 30, face_height]}
        if shoulder is not None:
            im["keypoints"] = [{"x": 0, "y": 0, "conf": 1.0}] * 5 + [{"x": 0, "y": 0, "conf": 1.0}, {"x": shoulder * 100, "y": 0, "conf": 1.0}]
            im["bbox_xyxy"] = [0, 0, 50, 100]
        images.append(im)
    (d / f"{tid}.json").write_text(json.dumps({"video_file": f"{video}.mp4", "images": images}), encoding="utf-8")
    return d


def test_parse_group_and_groups():
    g = parse_group("Cam4|20260311114210.mp4|41&cam1|20260311113522|295 & Cam4|20260311123210.mp4|58")
    assert [k.track_id for k in g] == ["41", "295", "58"] and g[1].video_name == "20260311113522"
    assert TrackKey("CAM4", "x", "1") == TrackKey("cam4", "X", "1")
    assert parse_groups("\nCam1|a.mp4|1&Cam1|a.mp4|2\n\nCam2|b.mp4|3\n") == [parse_group("Cam1|a|1&Cam1|a|2"), parse_group("Cam2|b|3")]
    assert format_groups([g]).startswith("Cam4|20260311114210.mp4|41&")
    for bad in ("Cam1|a.mp4", "Cam1||3", "", "&"):
        with pytest.raises(ValueError):
            parse_group(bad)
    with pytest.raises(ValueError, match="2 行目"):
        parse_groups("Cam1|a|1\nbad")


def test_adoption_conditions(tmp_path):
    _track(tmp_path, "Cam1", "v", 1, face_height=60)
    _track(tmp_path, "Cam1", "v", 2, face_height=39)                # 高さ 40px 未満
    _track(tmp_path, "Cam1", "v", 3, face_height=60, shoulder=0.1)  # 肩の逆転 >= 0.10
    _track(tmp_path, "Cam1", "v", 4, face_height=40, shoulder=0.09)  # ちょうど 40px・逆転 < 0.10 は採用
    idx = TrackIndex(tmp_path)
    assert {k.track_id for k in idx.tracks} == {"1", "4"}
    assert len(idx.all_keys) == 4 and idx.n_excluded == 8


def test_beta_fit_and_probability():
    rng = np.random.default_rng(0)
    same = rng.beta(8, 3, 4000) * 2 - 1
    diff = rng.beta(3, 8, 4000) * 2 - 1
    bs, bd = fit_beta(same), fit_beta(diff)
    assert abs(bs.alpha - 8) < 0.6 and abs(bs.beta - 3) < 0.4 and abs(bd.alpha - 3) < 0.4
    ps = probability(np.array([-0.5, 0.0, 0.5, 0.9]), bs, bd, 0.5)
    assert np.all(np.diff(ps) > 0) and ps[0] < 0.05 and ps[-1] > 0.95
    assert probability(0.3, bs, bd, 0.9) > probability(0.3, bs, bd, 0.1)
    with pytest.raises(ValueError):
        fit_beta([0.1, 0.2])


def test_ini_round_trip(tmp_path):
    g = [parse_group("Cam1|a.mp4|1&Cam2|b.mp4|2"), parse_group("Cam3|c.mp4|3")]
    p = ProbParams(fit_beta(np.linspace(0.2, 0.9, 50)), fit_beta(np.linspace(-0.4, 0.4, 50)), 0.3, "F", "L", g)
    write_ini(tmp_path / "x.ini", p)
    q = read_ini(tmp_path / "x.ini")
    assert q.groups == g and q.prior == 0.3 and q.feature_model == "F"
    assert q.same.alpha == pytest.approx(p.same.alpha) and q.diff.n == 50
    with pytest.raises(ValueError):
        read_ini(tmp_path / "none.ini")


def test_pairs_suggestion(tmp_path):
    for t in (1, 2, 3, 4, 5, 6):
        _track(tmp_path, "Cam1", "v", t, n=3)
    idx = TrackIndex(tmp_path)
    groups = [parse_group("Cam1|v|1&Cam1|v|2&Cam1|v|3"), parse_group("Cam1|v|4&Cam1|v|5")]
    sp = same_pairs(idx, groups)
    assert len(sp) == 3 + 1 and all(p.n_images == 9 for p in sp)
    assert required_diff_image_pairs(36) == MIN_DIFF_IMAGE_PAIRS
    diff = suggest_diff_pairs(idx, groups, target=80)
    keys = {p.key for p in diff}
    assert len(keys) == len(diff) and all(not p.same for p in diff)
    assert 80 <= sum(p.n_images for p in diff) < 80 + 9   # 目標の画像ペア数に届いたところで止める
    for p in diff:   # 同じグループ同士は別人にしない
        assert not any(p.a in g and p.b in g for g in groups)


def test_param_calc_and_report_end_to_end(tmp_path):
    _track(tmp_path, "Cam1", "v1", 1, start=0)
    _track(tmp_path, "Cam2", "v2", 2, start=10)
    _track(tmp_path, "Cam2", "v3", 3, start=20)
    _track(tmp_path, "Cam1", "v1", 4, start=30)
    _track(tmp_path, "Cam1", "v1", 5, start=40)
    _track(tmp_path, "Cam2", "v2", 6, start=50)
    idx = TrackIndex(tmp_path)
    models = (_MeanExtractor(), get_aligner("なし"))
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2&Cam2|v3.mp4|3"), parse_group("Cam1|v1.mp4|4&Cam1|v1.mp4|5")]
    items = same_pairs(idx, groups) + suggest_diff_pairs(idx, groups, 50)
    res = run_param_calc(tmp_path, items, groups, models=models, index=idx)
    assert res.ini_path.is_file() and res.params.same.n == 3 * 16 + 16
    assert res.params.same.mean > res.params.diff.mean
    assert 0 < res.params.prior < 1

    out, stats, scopes = run_similarity_report(tmp_path, TrackKey("Cam1", "v1", "1"), models=models)
    assert out.parent == tmp_path and out.suffix == ".xlsx"
    assert set(scopes) == {"Cam1", "Cam2", "全カメラ"}
    assert all(r.key != TrackKey("Cam1", "v1", "1") for r in scopes["全カメラ"])
    red = {r.key.track_id for r in scopes["全カメラ"] if r.is_same}
    assert red == {"2", "3"}
    assert stats["全カメラ"]["max"] >= stats["全カメラ"]["median"] >= stats["全カメラ"]["min"]
    probs = {r.key.track_id: r.prob for r in scopes["全カメラ"]}
    assert min(probs["2"], probs["3"]) > max(probs["4"], probs["5"])
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["サマリ", "一覧"]
    # 画像 = 比較元の顔画像 + チャート 3 枚 + 各チャートの右の上位（Cam1: 追跡ID 4・5、Cam2: 2・3・6、全カメラ: 5 件）の顔画像
    assert len(wb["サマリ"]._images) > 3 + 2 and len(wb["サマリ"]._images) >= 1 + 3 + 5 + 2 + 3 + 5
    assert wb["一覧"].max_row == 1 + 5

    # 比較元が画像: 同一人物の追跡ID 1 行を指定。追加した同一人物情報は ini に書き戻される
    face = next((tmp_path / "Cam1" / "v1" / "4").glob("*_face.jpg"))
    out2, _, sc2 = run_similarity_report(tmp_path, face, same_line="Cam1|v1.mp4|4&Cam1|v1.mp4|5", models=models,
                                         groups=[parse_group("Cam1|v1|1&Cam2|v2|2")])
    assert {r.key.track_id for r in sc2["全カメラ"] if r.is_same} == {"4", "5"} and len(sc2["全カメラ"]) == 6
    assert read_ini(tmp_path / "similarity_prob_params.ini").groups == [parse_group("Cam1|v1|1&Cam2|v2|2")]


def test_compute_rows_method():
    """確率の算出方法: 類似度の平均から / 画像ペアごとの確率の平均。"""
    import numpy as np
    from types import SimpleNamespace
    from compare_face.core.similarity_prob.beta import BetaParams, probability
    from compare_face.core.similarity_prob.ini_io import ProbParams
    from compare_face.core.similarity_prob.report import METHOD_MEAN_PROB, METHOD_MEAN_SIM, compute_rows

    params = ProbParams(BetaParams(19.14, 9.28), BetaParams(68.5, 58.4), 0.5, "f", "l", [])
    k = TrackKey("Cam1", "v1", "1")
    src = np.array([[1.0, 0.0]])
    emb = np.array([[0.1, 0.995], [0.8, 0.6]])          # 類似度 0.1 と 0.8
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    index = SimpleNamespace(first_time={})
    sims = (src @ emb.T).ravel()
    r1 = compute_rows(index, params, src, {k: emb}, set(), None, METHOD_MEAN_SIM)[0]
    r2 = compute_rows(index, params, src, {k: emb}, set(), None, METHOD_MEAN_PROB)[0]
    assert abs(r1.prob - float(probability(sims.mean(), params.same, params.diff, 0.5))) < 1e-9
    assert abs(r2.prob - float(np.mean(probability(sims, params.same, params.diff, 0.5)))) < 1e-9
    assert abs(r1.prob - r2.prob) > 0.01 and r1.mean_sim == r2.mean_sim


def test_fullwidth_dir_excluded(tmp_path):
    """直上のフォルダ名に全角文字を含む顔画像は比較対象外。"""
    from pathlib import Path
    from compare_face.core.similarity_prob.spec import has_fullwidth, in_fullwidth_dir
    root = tmp_path / "出力"            # 起点が全角でも対象外にしない
    assert has_fullwidth("別人") and has_fullwidth("ＡＢ") and not has_fullwidth("Cam1_old-1")
    assert in_fullwidth_dir(root / "Cam1" / "v1" / "別人" / "a_face.jpg", root)
    assert not in_fullwidth_dir(root / "別人" / "v1" / "5" / "a_face.jpg", root)    # 直上以外の階層は見ない
    assert not in_fullwidth_dir(root / "a_face.jpg", root)
    assert not in_fullwidth_dir(root / "Cam1" / "v1" / "5" / "a_face.jpg", root)


def test_logistic_fit_and_prior_shift():
    """ロジスティック回帰: 真の係数を回復する・事前確率の付け替えが効く・Beta と比較できる。"""
    from compare_face.core.similarity_prob.logistic import LogisticParams, compare_models, fit_logistic
    from compare_face.core.similarity_prob.logistic import probability as lg_prob
    rng = np.random.default_rng(1)
    same = np.clip(rng.normal(0.6, 0.12, 3000), -1, 1)
    diff = np.clip(rng.normal(0.1, 0.12, 3000), -1, 1)
    lg = fit_logistic(same, diff)
    assert lg.w > 0 and lg.n_same == 3000 and lg.prior_train == pytest.approx(0.5)
    # 等分散の正規分布なら logit P = (μ1−μ0)/σ²·s + … なので w ≈ 0.5/0.0144 ≈ 34.7、判別境界（P=0.5）は 2 つの平均の中点 0.35
    assert abs(lg.w - 0.5 / 0.12 ** 2) < 4 and abs(-lg.b / lg.w - 0.35) < 0.02
    p = lg_prob(np.array([-0.5, 0.0, 0.35, 0.9]), lg, 0.5)
    assert np.all(np.diff(p) > 0) and p[0] < 0.01 and p[-1] > 0.99 and abs(p[2] - 0.5) < 0.1
    # 事前確率が小さいほど確率が下がる。学習時と同じ事前確率なら付け替えは無し
    assert lg_prob(0.35, lg, 0.001) < lg_prob(0.35, lg, 0.5) * 0.05
    assert lg_prob(0.3, lg, lg.prior_train) == pytest.approx(1 / (1 + np.exp(-(lg.w * 0.3 + lg.b))))
    # 同一 : 別人が 1 : 9 の学習でも、事前確率 0.5 に付け替えれば確率はほぼ変わらない（切片に比が混ざらない）
    lg9 = fit_logistic(same[:300], diff[:2700])
    assert lg9.prior_train == pytest.approx(0.1)
    assert abs(float(lg_prob(0.35, lg9, 0.5)) - 0.5) < 0.15
    # 完全に分離できるデータでも発散しない
    sep = fit_logistic(np.full(10, 0.9), np.full(10, -0.5))
    assert np.isfinite(sep.w) and sep.w > 0
    with pytest.raises(ValueError):
        fit_logistic([0.1, 0.2], [0.0, 0.1])
    cmp = compare_models(same, diff, fit_beta(same), fit_beta(diff), lg)
    assert set(cmp) == {"beta", "logistic"} and cmp["logistic"]["auc"] > 0.95
    assert cmp["logistic"]["log_loss"] < 0.3 and cmp["beta"]["brier"] < 0.1
    assert isinstance(lg, LogisticParams)


def test_logistic_in_ini_param_calc_and_report(tmp_path):
    from compare_face.core.similarity_prob.report import MODEL_BETA, MODEL_LOGISTIC
    for t, (cam, v, st) in enumerate([("Cam1", "v1", 0), ("Cam2", "v2", 10), ("Cam2", "v3", 20), ("Cam1", "v1", 30), ("Cam1", "v1", 40), ("Cam2", "v2", 50)], 1):
        _track(tmp_path, cam, v, t, start=st)
    idx = TrackIndex(tmp_path)
    models = (_MeanExtractor(), get_aligner("なし"))
    groups = [parse_group("Cam1|v1.mp4|1&Cam2|v2.mp4|2&Cam2|v3.mp4|3"), parse_group("Cam1|v1.mp4|4&Cam1|v1.mp4|5")]
    items = same_pairs(idx, groups) + suggest_diff_pairs(idx, groups, 50)
    res = run_param_calc(tmp_path, items, groups, models=models, index=idx)
    lg = res.params.logistic
    assert lg is not None and lg.n_same == res.params.same.n and lg.n_diff == res.params.diff.n and res.comparison is not None
    back = read_ini(res.ini_path)
    assert back.logistic.w == pytest.approx(lg.w) and back.logistic.n_diff == lg.n_diff

    src = TrackKey("Cam1", "v1", "1")
    out_b, _, sc_b = run_similarity_report(tmp_path, src, models=models, model=MODEL_BETA)
    out_l, _, sc_l = run_similarity_report(tmp_path, src, models=models, model=MODEL_LOGISTIC)
    rb, rl = sc_b["全カメラ"], sc_l["全カメラ"]
    assert [r.prob_beta for r in rb] == pytest.approx([r.prob_beta for r in rl])                  # 比較用の列はモデルの選択に依らない
    assert [r.prob for r in rb] == pytest.approx([r.prob_beta for r in rb])
    assert [r.prob for r in rl] == pytest.approx([r.prob_logistic for r in rl])
    ws = openpyxl.load_workbook(out_l)["一覧"]
    assert [c.value for c in ws[1]][-2:] == ["確率(Beta)", "確率(ロジスティック回帰)"]
    assert ws.cell(2, 15).value is not None

    # ロジスティック回帰を含まない古い ini: Beta は使えるが、ロジスティック回帰を選ぶとわかりやすいエラー
    old = read_ini(res.ini_path)
    old.logistic = None
    write_ini(res.ini_path, old)
    assert read_ini(res.ini_path).logistic is None
    run_similarity_report(tmp_path, src, models=models, model=MODEL_BETA)
    with pytest.raises(ValueError, match="ロジスティック回帰"):
        run_similarity_report(tmp_path, src, models=models, model=MODEL_LOGISTIC)
