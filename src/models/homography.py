from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class HomographyCalibrator:
    enabled: bool
    fallback_m_per_px: float
    matrix: np.ndarray | None = None

    @classmethod
    def from_analytics_config(cls, a_cfg: dict[str, Any]) -> "HomographyCalibrator":
        fallback = float(a_cfg.get("speed_scale_m_per_px", 0.05))
        h_cfg = a_cfg.get("homography") or {}
        enabled = bool(h_cfg.get("enabled", False))

        if not enabled:
            return cls(enabled=False, fallback_m_per_px=fallback, matrix=None)

        src_pts = h_cfg.get("src_points_px")
        dst_pts = h_cfg.get("dst_points_m")
        if not src_pts or not dst_pts or len(src_pts) != 4 or len(dst_pts) != 4:
            raise ValueError("Homography requires exactly 4 src_points_px and 4 dst_points_m.")

        src_arr = np.array(src_pts, dtype=np.float32)
        dst_arr = np.array(dst_pts, dtype=np.float32)
        mat = cv2.getPerspectiveTransform(src_arr, dst_arr)
        return cls(enabled=True, fallback_m_per_px=fallback, matrix=mat)

    def project_to_meters(self, pt_px: tuple[float, float]) -> tuple[float, float]:
        if not self.enabled or self.matrix is None:
            return (pt_px[0] * self.fallback_m_per_px, pt_px[1] * self.fallback_m_per_px)

        arr = np.array([[[float(pt_px[0]), float(pt_px[1])]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(arr, self.matrix)
        mx, my = float(projected[0][0][0]), float(projected[0][0][1])
        return (mx, my)

    def distance_meters(self, p1_px: tuple[float, float], p2_px: tuple[float, float]) -> float:
        if not self.enabled or self.matrix is None:
            dist_px = math.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1])
            return dist_px * self.fallback_m_per_px

        x1_m, y1_m = self.project_to_meters(p1_px)
        x2_m, y2_m = self.project_to_meters(p2_px)
        return math.hypot(x2_m - x1_m, y2_m - y1_m)