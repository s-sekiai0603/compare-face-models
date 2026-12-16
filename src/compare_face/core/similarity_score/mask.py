r"""マスク着用の判定（類似スコア算出の「マスク着用の横顔画像を不採用」オプション用。GUI 非依存）。

重みは models\det_mask\det_mask.pt（pose_estimation の finetuning_detect_mask\train.py で学習した timm の 2 クラス分類。
チェックポイントに model_name / state_dict / classes / img_size / mean / std が入っている）。顔画像（*_face.jpg）を RGB で
img_size に縮小して mean / std で正規化し、クラス "mask" の確率が "no_mask" 以上ならマスク着用とみなす。

横顔 = 両目のランドマーク（抽出時の骨格 keypoints の左目・右目。信頼度 KP_CONF_TH 以上）が両方は検出されていない画像
（片方だけ・両方とも検出されていない）。両目が検出できる画像・骨格の記録が無い画像は横顔とみなさない（マスクの判定もしない）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common.imageio import imread
from ..common.weights import MODELS_DIR, WeightsUnavailable
from ..report.gallery import GalleryEntry

MASK_WEIGHTS = MODELS_DIR / "det_mask" / "det_mask.pt"
BATCH = 64


def is_profile_candidate(e: GalleryEntry) -> bool:
    """両目のランドマークが両方は検出されていない画像か（骨格の記録が無い古い抽出結果は False）。"""
    return e.eyes_detected is not None and e.eyes_detected < 2


class MaskClassifier:
    def __init__(self, weights: Path = MASK_WEIGHTS):
        import torch
        import timm
        if not Path(weights).is_file():
            raise WeightsUnavailable(f"マスク判定の重みがありません: {weights}\nmodels\\det_mask\\det_mask.pt を置いてください")
        ck = torch.load(str(weights), map_location="cpu", weights_only=False)
        classes = list(ck["classes"])
        if "mask" not in classes:
            raise ValueError(f"マスク判定の重みのクラスに mask がありません: {classes}")
        self.torch = torch
        self.mask_idx = classes.index("mask")
        self.size = int(ck.get("img_size", 224))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = np.array(ck.get("mean", [0.485, 0.456, 0.406]), np.float32)
        self.std = np.array(ck.get("std", [0.229, 0.224, 0.225]), np.float32)
        self.model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(classes))
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval().to(self.device)

    def _prep(self, path: Path) -> np.ndarray:
        import cv2
        img = imread(path)
        if img is None:
            raise ValueError(f"顔画像を読めません: {path}")
        rgb = cv2.cvtColor(cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)

    def is_masked(self, paths: list[Path], progress=lambda i, n: None) -> list[bool]:
        """顔画像ごとにマスク着用か。"""
        out: list[bool] = []
        with self.torch.no_grad():
            for s in range(0, len(paths), BATCH):
                x = np.stack([self._prep(p) for p in paths[s:s + BATCH]])
                prob = self.model(self.torch.from_numpy(x).to(self.device)).softmax(1).cpu().numpy()
                out += [bool(p.argmax() == self.mask_idx) for p in prob]
                progress(min(s + BATCH, len(paths)), len(paths))
        return out


def masked_profile_ids(entries: list[GalleryEntry], progress=lambda i, n: None, classifier: MaskClassifier | None = None) -> set[int]:
    """横顔（両目が両方は検出されていない）でマスクを着用している画像の id(entry) の集合（不採用にする画像）。"""
    cand = [e for e in entries if is_profile_candidate(e)]
    if not cand:
        return set()
    clf = classifier or MaskClassifier()
    flags = clf.is_masked([e.face_path for e in cand], progress)
    return {id(e) for e, m in zip(cand, flags) if m}
