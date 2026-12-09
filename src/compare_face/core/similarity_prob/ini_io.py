r"""類似確率パラメータの ini の読み書き。

パラメータ算出画面が出力し、類似確率レポート出力画面が読む。保存先は比較対象フォルダ直下の similarity_prob_params.ini。
[same_person] に 1 行 1 名の同一人物の追跡ID情報（g1, g2, ...）を持つ。レポート画面で追加・削除した内容はレポート出力時に書き戻す。
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from pathlib import Path

from .beta import BetaParams
from .logistic import LogisticParams
from .spec import TrackKey, format_group, parse_group

INI_NAME = "similarity_prob_params.ini"


@dataclass
class ProbParams:
    same: BetaParams
    diff: BetaParams
    prior: float = 0.5
    feature_model: str = ""
    landmark_model: str = ""
    groups: list[list[TrackKey]] = field(default_factory=list)
    logistic: LogisticParams | None = None    # 古い ini には無い（None）


def default_ini_path(gallery_dir: Path | str) -> Path:
    return Path(gallery_dir) / INI_NAME


def _parser() -> configparser.RawConfigParser:
    p = configparser.RawConfigParser()
    p.optionxform = str  # type: ignore[assignment]
    return p


def _put_beta(p, sec: str, b: BetaParams) -> None:
    p[sec] = {"alpha": repr(b.alpha), "beta": repr(b.beta), "n": str(b.n), "mean": repr(b.mean), "std": repr(b.std)}


def _get_beta(p, sec: str) -> BetaParams:
    s = p[sec]
    return BetaParams(float(s["alpha"]), float(s["beta"]), int(s.get("n", 0)), float(s.get("mean", 0)), float(s.get("std", 0)))


def _get_logistic(p) -> LogisticParams | None:
    if not p.has_section("logistic"):
        return None
    s = p["logistic"]
    return LogisticParams(float(s["w"]), float(s["b"]), int(s.get("n_same", 0)), int(s.get("n_diff", 0)))


def write_ini(path: Path | str, params: ProbParams) -> None:
    p = _parser()
    p["model"] = {"feature": params.feature_model, "landmark": params.landmark_model}
    _put_beta(p, "beta_same", params.same)
    _put_beta(p, "beta_diff", params.diff)
    if params.logistic is not None:
        lg = params.logistic
        p["logistic"] = {"w": repr(lg.w), "b": repr(lg.b), "n_same": str(lg.n_same), "n_diff": str(lg.n_diff)}
    p["prior"] = {"value": repr(float(params.prior))}
    p["same_person"] = {"count": str(len(params.groups)), **{f"g{i}": format_group(g) for i, g in enumerate(params.groups, 1)}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        p.write(f)


def read_ini(path: Path | str) -> ProbParams:
    p = _parser()
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"パラメータの ini が見つかりません: {path}")
    try:
        p.read(path, encoding="utf-8")
        groups = []
        if p.has_section("same_person"):
            sp = p["same_person"]
            i = 1
            while f"g{i}" in sp:
                if sp[f"g{i}"].strip():
                    groups.append(parse_group(sp[f"g{i}"]))
                i += 1
        return ProbParams(
            same=_get_beta(p, "beta_same"), diff=_get_beta(p, "beta_diff"),
            prior=float(p["prior"]["value"]) if p.has_section("prior") else 0.5,
            feature_model=p.get("model", "feature", fallback=""), landmark_model=p.get("model", "landmark", fallback=""),
            groups=groups, logistic=_get_logistic(p))
    except (KeyError, ValueError, configparser.Error) as e:
        raise ValueError(f"ini を読み込めません（{path.name}）: {e}") from e
