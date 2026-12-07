from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class ZoneRuleEvaluator:
    enabled: bool
    expected_dir: tuple[float, float]
    wrong_way_min_cosine: float
    wrong_way_min_move_px: float
    restricted_polygon: np.ndarray | None
    restricted_stop_min_seconds: float

    @classmethod
    def from_analytics_config(cls, a_cfg: dict[str, Any]) -> "ZoneRuleEvaluator":
        z_cfg = a_cfg.get("zones") or {}
        enabled = bool(z_cfg.get("enabled", False))

        raw_dir = z_cfg.get("expected_direction_xy") or [0.0, 1.0]
        dx, dy = float(raw_dir[0]), float(raw_dir[1])
        norm = math.hypot(dx, dy)
        expected_dir = (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 1.0)

        min_cos = float(z_cfg.get("wrong_way_min_cosine", -0.5))
        min_move = float(z_cfg.get("wrong_way_min_move_px", 25.0))
        restricted_min_sec = float(z_cfg.get("restricted_stop_min_seconds", 4.0))

        raw_poly = z_cfg.get("restricted_stop_polygon_px") or []
        poly_arr: np.ndarray | None = None
        if len(raw_poly) >= 3:
            poly_arr = np.array(raw_poly, dtype=np.float32).reshape((-1, 1, 2))

        return cls(
            enabled=enabled,
            expected_dir=expected_dir,
            wrong_way_min_cosine=min_cos,
            wrong_way_min_move_px=min_move,
            restricted_polygon=poly_arr,
            restricted_stop_min_seconds=restricted_min_sec,
        )

    def is_wrong_way(
        self, start_pt: tuple[float, float], end_pt: tuple[float, float]
    ) -> tuple[bool, float]:
        if not self.enabled:
            return False, 1.0

        vx = end_pt[0] - start_pt[0]
        vy = end_pt[1] - start_pt[1]
        move_dist = math.hypot(vx, vy)
        if move_dist < self.wrong_way_min_move_px:
            return False, 1.0

        ux, uy = vx / move_dist, vy / move_dist
        cosine_sim = ux * self.expected_dir[0] + uy * self.expected_dir[1]
        return cosine_sim <= self.wrong_way_min_cosine, round(cosine_sim, 3)

    def in_restricted_zone(self, pt_px: tuple[float, float]) -> bool:
        if not self.enabled or self.restricted_polygon is None:
            return False
        dist = cv2.pointPolygonTest(
            self.restricted_polygon, (float(pt_px[0]), float(pt_px[1])), False
        )
        return dist >= 0.0