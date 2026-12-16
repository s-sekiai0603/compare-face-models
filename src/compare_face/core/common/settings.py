"""前回指定したフォルダ・抽出頻度・レポート条件の保存/読込（ワークスペース直下の settings.json）。"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_INTERVAL_SEC = 0.5
PROJECT_ROOT = Path(__file__).resolve().parents[4]  # ワークスペースのルートフォルダ
SETTINGS_PATH = PROJECT_ROOT / "settings.json"

DEFAULTS = {
    "video_root": "",
    "output_root": "",
    "interval_sec": DEFAULT_INTERVAL_SEC,
    "estimate_foot": False,          # 抽出: 足首が取れない場合は足元を動きから推測する
    "extract_min_face_height_on": False,  # 抽出: 顔の高さ条件を有効にする
    "extract_min_face_height": 40,   # 抽出: 顔の高さ(px)。有効時、これ未満の顔は抽出しない
    "fisheye_correct": False,        # 抽出: 映像のフレームを魚眼補正してから処理する
    "extract_camera_dir": "",        # 抽出: カメラ設定フォルダ（<カメラID>.json。魚眼補正に使う）
    "report_mode": "顔画像指定",
    "report_query_path": "",
    "report_track_dir": "",
    "report_gallery_dir": "",
    "report_output_dir": "",
    "report_show_body": True,
    "report_include_old": False,
    "report_min_face_conf": 0.0,
    "report_min_norm": 0.0,
    "report_min_face_width": 0,
    # 顔の採用基準の既定 = 抽出時と同じ値（extract/face_crop.py の MIN_EYE_RATIO / MIN_CROP_SIDE。common から extract を
    # import しないよう値を直接書く。食い違いは tests/test_report.py で検出する）
    "report_face_gate": True,                 # 骨格ルール（鼻+片目 / 下向きでない）を適用
    "report_min_eye_ratio": 0.05,             # 両目間隔比のしきい値
    "report_min_crop_side": 60,               # 切り出し短辺(px)のしきい値
    "report_max_shoulder_reverse": 0.0,       # 肩の左右逆転量のしきい値（骨格ルール有効時のみ。0 で判定しない）
    "report_model": "AdaFace",
    "report_landmark": "なし",
    "report_pose": "なし",
    "report_limit": 500,
    "report_targets": [],
    "report_merge_sec": 0.0,
    "query_set_name": "",            # 検索元セット検索: 前回選んだセット名（顔画像出力先\検索元\<セット名>）
    "query_set_gallery_dir": "",
    "query_set_output_dir": "",
    "query_set_persons": "",         # 本人の追跡IDの追加指定（1 行 1 件「カメラID|映像ファイル名|追跡ID」）
}


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    data = dict(DEFAULTS)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    return data


def save_settings(settings: dict, path: Path = SETTINGS_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ---- 顔サイズ別精度検証画面の設定（画面専用のファイル。入力内容をすべて保存して次回起動時に復元する） ----
VERIFY_FACE_SIZE_SETTINGS_PATH = PROJECT_ROOT / "verify_face_size_screen_setting.json"
VERIFY_FACE_SIZE_TRACK_COUNT = 10  # 検証対象人物の追跡IDフォルダの数

VERIFY_FACE_SIZE_DEFAULTS = {
    "output_mode": "similarity",      # similarity（同一人物の類似度）/ misidentify（誤識別の枚数）/ rank（類似度順位）/ both（すべて）
    "track_dirs": [""] * VERIFY_FACE_SIZE_TRACK_COUNT,
    "gallery_dir": "",                # 比較対象フォルダ（誤識別となる画像の枚数レポートで使う）
    "output_dir": "",
    "camera_image_dir": "",           # カメラ画像フォルダ（<カメラID>.png。距離の算出に使う画像サイズをここの画像から取る）
    "camera_dir": "",                 # カメラ設定フォルダ（射影変換設定抽出画面の出力先。<カメラID>.json）。レポートの「距離」の算出に使う
    "model": "AdaFace",
    "landmark": "なし",
    "face_gate": True,
    "min_eye_ratio": 0.05,
    "min_crop_side": 60,
    "max_shoulder_reverse": 0.0,
    "grayscale": False,               # 特徴量抽出前に顔画像をグレースケール化する
    "align168": False,                # 168×168 でアラインしてから 112×112 に縮小して特徴量化する
    "angle_model": "average",         # 顔の角度（yaw）に使う頭部姿勢モデル（モデル名 / "average" = 全モデルの平均）
}


def load_verify_face_size_settings(path: Path = VERIFY_FACE_SIZE_SETTINGS_PATH) -> dict:
    data = {**VERIFY_FACE_SIZE_DEFAULTS, "track_dirs": list(VERIFY_FACE_SIZE_DEFAULTS["track_dirs"])}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    dirs = [str(d) for d in data["track_dirs"]] if isinstance(data["track_dirs"], list) else []
    data["track_dirs"] = (dirs + [""] * VERIFY_FACE_SIZE_TRACK_COUNT)[:VERIFY_FACE_SIZE_TRACK_COUNT]
    return data


def save_verify_face_size_settings(settings: dict, path: Path = VERIFY_FACE_SIZE_SETTINGS_PATH) -> None:
    save_settings(settings, path)


# ---- 指定顔サイズマッピング画面の設定（画面専用のファイル。入力内容を保存して次回起動時に復元する） ----
FACE_SIZE_MAP_SETTINGS_PATH = PROJECT_ROOT / "face_size_map_screen_setting.json"

FACE_SIZE_MAP_DEFAULTS = {
    "face_height": 80,                                               # 顔 bbox の高さ(px)。この値以上の顔の足元をプロットする
    "gallery_dir": "",                                               # 比較対象フォルダ
    "camera_dir": str(PROJECT_ROOT / "debug" / "cam_pics" / "org"),  # カメラ画像フォルダ（ファイル名 = カメラID）
    "output_dir": str(PROJECT_ROOT / "debug" / "cam_pics" / "out"),  # 結果出力先フォルダ
    "mode": "face_size",                                             # "face_size"（顔サイズマッピング）/ "distance_range"（距離範囲マッピング）
    "config_dir": "",                                                # カメラ設定フォルダ（<カメラID>.json。距離範囲マッピング用）
    "max_distance_m": 10.0,                                          # カメラからこの距離(m)以内を塗る（距離範囲マッピング用）
}


def load_face_size_map_settings(path: Path = FACE_SIZE_MAP_SETTINGS_PATH) -> dict:
    data = dict(FACE_SIZE_MAP_DEFAULTS)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    return data


def save_face_size_map_settings(settings: dict, path: Path = FACE_SIZE_MAP_SETTINGS_PATH) -> None:
    save_settings(settings, path)


# ---- 距離・向き・精度分析画面の設定（画面専用のファイル。最後に選んだ Excel を保存して次回起動時に復元する） ----
DISTANCE_POSE_CHART_SETTINGS_PATH = PROJECT_ROOT / "distance_pose_chart_screen_setting.json"

DISTANCE_POSE_CHART_DEFAULTS = {
    "excel_path": "",    # チャートを追加する Excel（顔サイズ別精度検証のレポート）
    "split_lr": False,   # 顔の向きをチャートの左右に振り分ける（横軸を中心 0 m の左右にとる）
    "unit_m": 0.0,       # 距離の集計単位(m)。0 = 集計しない（画像 1 枚ずつプロット）
    "transparent": False,    # チャート画像の背景を透明にする（プロット領域の内側も含む）
    "output_excel": True,    # チャート出力方式: Excel シートに出力する
    "combination": False,    # 色 × アイコンの組合せごとにチャートを出力する（False = 選んだ色・アイコンの OR 条件で 1 チャート）
    "png_dir": "",           # PNG の出力先フォルダ（空 = Excel と同じフォルダ）
    "output_png": False,     # チャート出力方式: 画像ファイル(png)として出力する（Excel と同じフォルダ）
    "all_cameras": True,     # 出力対象: すべてのカメラを 1 チャートにプロット
    "per_camera": False,     # 出力対象: カメラIDごとに 1 チャートずつプロット
    "excluded_colors": [],   # 出力対象から外した色の段階の番号（distance_pose_chart.COLOR_GROUPS。それ以外は対象）
    "excluded_icons": [],    # 出力対象から外したアイコンのファイル名（それ以外は対象）
    "excluded_cameras": [],  # カメラIDのリストで、チェックを外したカメラID（それ以外は対象）
    "viewer_dir": "",        # チャートビューアの PNG の格納先（空 = 「PNG の出力先」）
    "angle_mode": False,     # ビューア: 顔角度の組合せ表示
    "angle_excel_path": "",  # 顔角度の組合せ表示の Excel（空 = 「summary_excel_path」→「excel_path」を初期値にする）
    "heat_excel_path": "",   # 距離の組合せ表示の Excel（空 = 「excel_path」→「summary_excel_path」を初期値にする）
    "heat_split_lr": False,  # 距離の組合せ表示: 顔の向きを左右に振り分け
    "heat_unit_m": 0.0,      # 距離の組合せ表示: 距離の集計単位(m。0 = 集計しない)
    "dist_show_icons": True, # 距離の組合せ表示: アイコンを表示
    "dist_show_heat": False, # 距離の組合せ表示: ヒートマップを表示
    "angle_show_points": True,   # 顔角度の組合せ表示: 点（アイコン）を表示
    "angle_show_heat": True,     # 顔角度の組合せ表示: ヒートマップを表示
    "angle_filter": False,   # 顔角度の組合せ表示: 距離で絞り込む
    "angle_separate": False, # 顔角度の組合せ表示: 距離範囲を縦（基準）と横（比較対象）で別々に指定する
    "angle_ranges": [[0.0, 10.0, 0.0, 10.0], [0.0, 10.0, 0.0, 10.0]],   # 範囲 1・2 の [縦の下限, 縦の上限, 横の下限, 横の上限](m)
    "angle_use_range2": False,   # 範囲 2 も使う（範囲 1 と合算）
    "viewer_out_dir": "",    # ビューアで重ねた画像の PNG の出力先フォルダ
    "viewer_color_order": [],   # ビューアの対象の色の並び順（色の段階の番号。上ほど手前。空 = 既定の順）
    "viewer_icon_order": [],    # ビューアの対象のアイコンの並び順（ファイル名。上ほど手前）
    "viewer_excluded_colors": [],   # ビューアで外した色の段階の番号
    "viewer_excluded_icons": [],    # ビューアで外したアイコンのファイル名
    "summary_excel_path": "",       # 集計画面の Excel（空 = 「excel_path」を初期値にする）
    "summary_separate": False,      # 集計画面: 距離範囲を縦と横で別々に指定する（False = 縦横を合わせて指定）
    "summary_ranges": [[0.0, 10.0, 0.0, 10.0], [0.0, 10.0, 0.0, 10.0]],   # 範囲 1・2 の [縦の下限, 縦の上限, 横の下限, 横の上限](m)
    "summary_use_range2": False,    # 範囲 2 も使う（範囲 1 と合算して集計）
    "summary_excluded_colors": [],  # 集計画面で外した色の段階の番号
    "summary_excluded_icons": [],   # 集計画面で外したアイコンのファイル名
}


def load_distance_pose_chart_settings(path: Path = DISTANCE_POSE_CHART_SETTINGS_PATH) -> dict:
    data = dict(DISTANCE_POSE_CHART_DEFAULTS)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    return data


def save_distance_pose_chart_settings(settings: dict, path: Path = DISTANCE_POSE_CHART_SETTINGS_PATH) -> None:
    save_settings(settings, path)


# ---- 射影変換設定抽出画面の設定（画面専用のファイル。最後に選んだ画像・出力先を保存して次回起動時に復元する） ----
CAMERA_PROJECTION_SETTINGS_PATH = PROJECT_ROOT / "camera_projection_screen_setting.json"

CAMERA_PROJECTION_DEFAULTS = {
    "image_path": "",                                                       # カメラ画像ファイル（ファイル名 = カメラID）
    "output_dir": str(PROJECT_ROOT / "debug" / "cam_pics" / "settings"),    # 設定ファイル出力先フォルダ
    "show_guides": False,                                                   # 消失点・地平線を表示
    "antialias": False,                                                     # アンチエイリアス
    "show_points": True,                                                    # 長方形 4 点の表示
}
CAMERA_PROJECTION_IMAGE_DIR = PROJECT_ROOT / "debug" / "cam_pics" / "org"   # 画像選択時の既定フォルダ


def load_camera_projection_settings(path: Path = CAMERA_PROJECTION_SETTINGS_PATH) -> dict:
    data = dict(CAMERA_PROJECTION_DEFAULTS)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    for key in ("show_guides", "antialias", "show_points"):
        data[key] = data[key] is True
    return data


def save_camera_projection_settings(settings: dict, path: Path = CAMERA_PROJECTION_SETTINGS_PATH) -> None:
    save_settings(settings, path)


# ---- 類似確率パラメータ算出画面・類似確率レポート出力画面の設定（画面専用のファイル。入力内容を保存して次回起動時に復元する） ----
SIMILARITY_PARAM_SETTINGS_PATH = PROJECT_ROOT / "similarity_param_screen_setting.json"
SIMILARITY_PARAM_DEFAULTS = {
    "gallery_dir": "",        # 比較対象フォルダ
    "groups_text": "",        # 同一人物の追跡ID情報（1 行 1 名）
    "auto_prior": True,       # 事前確率を「同一：別人の組合せ数比」にする
    "prior": 0.5,
}
SIMILARITY_REPORT_SETTINGS_PATH = PROJECT_ROOT / "similarity_report_screen_setting.json"
SIMILARITY_REPORT_DEFAULTS = {
    "gallery_dir": "",        # 比較対象フォルダ
    "source_mode": "track",   # track（比較元 = 追跡ID）/ image（比較元 = 顔画像）
    "source_track": "",       # 比較元の追跡ID（カメラID|動画ファイル|追跡ID）
    "source_image": "",       # 比較元の顔画像
    "same_line": "",          # 比較元が画像のときの、同一人物となるはずの追跡ID（1 行）
    "method": "mean_sim",     # 追跡ID単位の確率の算出方法（mean_sim = 類似度の平均から / mean_prob = 画像ペアごとの確率を合成）
    "model": "beta",          # 類似度 → 確率のモデル（beta = Beta 尤度比 / logistic = ロジスティック回帰）
}


def _load_defaults(path: Path, defaults: dict) -> dict:
    data = dict(defaults)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update({k: loaded[k] for k in data if k in loaded})
    except (OSError, ValueError):
        pass
    return data


def load_similarity_param_settings(path: Path = SIMILARITY_PARAM_SETTINGS_PATH) -> dict:
    return _load_defaults(path, SIMILARITY_PARAM_DEFAULTS)


def save_similarity_param_settings(settings: dict, path: Path = SIMILARITY_PARAM_SETTINGS_PATH) -> None:
    save_settings(settings, path)


def load_similarity_report_settings(path: Path = SIMILARITY_REPORT_SETTINGS_PATH) -> dict:
    return _load_defaults(path, SIMILARITY_REPORT_DEFAULTS)


def save_similarity_report_settings(settings: dict, path: Path = SIMILARITY_REPORT_SETTINGS_PATH) -> None:
    save_settings(settings, path)


# ---- 類似スコア算出画面・類似スコアレポート出力画面の設定（画面専用のファイル。入力内容を保存して次回起動時に復元する） ----
SIMILARITY_SCORE_CALC_SETTINGS_PATH = PROJECT_ROOT / "similarity_score_calc_screen_setting.json"
SIMILARITY_SCORE_CALC_DEFAULTS = {
    "gallery_dir": "",        # 比較対象フォルダ（選ぶ一覧のカメラ → 動画 → 追跡ID もここから）
    "persons": [],            # 同一人物の追跡ID情報（人物A〜E の 5 欄。1 欄 = 1 人。動画ファイル名は拡張子なし）
    "person_nos": [],         # 人物A〜E で選んだ人物No（検証用人物の一覧。欄の中身が同じなら次回も選んだ状態で開く）
    "group_input": "select",  # 人物A〜E の入れ方: select（カメラ → 動画 → 追跡ID から選ぶ）/ text（書く）
    "groups_text": "",        # 以前の設定の同一人物の追跡ID情報（1 行 1 名。persons が空のときだけ初期値に使う）
    "source_mode": "track",   # track（検索元 = 追跡ID）/ image（検索元 = 顔画像）
    "source_track": "",       # 以前の設定の検索元の追跡ID（1 つ。source_tracks が空のときだけ初期値に使う）
    "source_image": "",       # 検索元の顔画像
    "same_line": "",          # 検索元が画像のときの、同一人物となるはずの追跡ID（1 行）
    "source_tracks": [],      # 検索元の追跡ID（チェックしたもの。1 つずつ検索元にし、レポートは検索元ごとに別のファイル）
    "topk_pcts": [50.0, 75.0, 90.0],   # 上位k%平均の k（3 つ）
    "merge_sec": 1.5,         # 代表ベクトルのマージ単位(秒)
    "dump_faces": False,   # 検索元・検索対象顔画像出力（算出時、特徴量抽出に使った顔画像を debug\debug_pic\(タイムスタンプ)\ に出す）
    "exclude_masked_profile": False,   # マスク着用の横顔画像（両目のランドマークが両方は検出されていない かつ マスク着用）を不採用にするか
    "min_aspect_on": False,   # 顔の縦横比率（顔枠の横÷縦）を使うか（既定は使わない）
    "min_aspect": 0.48,       # 顔の縦横比率の下限（これ未満の顔画像を使わない。チェックを入れたときだけ使う）
    "target_book_on": False,  # 検索先を Excel（検証用人物の洗い出し【統合】.xlsx）の人物の追跡IDだけにするか（既定は全追跡ID）
    "last_result": "",        # 最後に保存した算出結果（レポート出力画面の既定）
}
SIMILARITY_SCORE_REPORT_SETTINGS_PATH = PROJECT_ROOT / "similarity_score_report_screen_setting.json"
SIMILARITY_SCORE_REPORT_DEFAULTS = {
    "result_path": "",        # 算出結果ファイル（空 = 算出画面で最後に保存したもの）
    "output_dir": "",         # Excel の出力先（空 = 比較対象フォルダ）
    "topk_pcts": [],          # 上位k%平均の k（3 つ。空 = 算出結果の k）
    "unit": "track",          # 単位: track（追跡ID単位）/ pair（画像ペア単位）
}


def load_similarity_score_calc_settings(path: Path = SIMILARITY_SCORE_CALC_SETTINGS_PATH) -> dict:
    return _load_defaults(path, SIMILARITY_SCORE_CALC_DEFAULTS)


def save_similarity_score_calc_settings(settings: dict, path: Path = SIMILARITY_SCORE_CALC_SETTINGS_PATH) -> None:
    save_settings(settings, path)


def load_similarity_score_report_settings(path: Path = SIMILARITY_SCORE_REPORT_SETTINGS_PATH) -> dict:
    return _load_defaults(path, SIMILARITY_SCORE_REPORT_DEFAULTS)


def save_similarity_score_report_settings(settings: dict, path: Path = SIMILARITY_SCORE_REPORT_SETTINGS_PATH) -> None:
    save_settings(settings, path)
