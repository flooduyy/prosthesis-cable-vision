# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only
"""Общие настройки проекта, параметры камеры и подключение OpenCV."""

from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEMO_DIR = PROJECT_DIR / "data" / "demo"
DEFAULT_CONFIG_PATH = DEMO_DIR / "zed2i-hd.conf"
DEFAULT_DATA_DIR = DEMO_DIR / "images"
DEFAULT_OUT_DIR = PROJECT_DIR / "artifacts"

STEREO_MODE = "HD"

CABLE_SIDES = ("left", "right")
CABLE_LABELS = {
    "left": "внешний/левый",
    "right": "внутренний/правый",
}
CABLE_COLORS = {
    "left": (0, 255, 0),
    "right": (255, 0, 255),
}

CLAW_IGNORE_FRACTION = 0.20
CLAW_IGNORE_MIN_PX = 95.0
INNER_CABLE_CLAW_IGNORE_FRACTION = 0.26
INNER_CABLE_CLAW_IGNORE_MIN_PX = 120.0

try:
    import cv2
except ImportError:
    cv2 = None


def require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError(
            "В окружении не найден модуль cv2. Установите зависимости из requirements.txt."
        )


@dataclass(slots=True)
class CableDetectionConfig:
    canny_low: int = 50
    canny_high: int = 150
    morph_length_px: int = 25
    min_cable_px: int = 80
    hsv_lower: tuple[int, int, int] | None = None
    hsv_upper: tuple[int, int, int] | None = None
    cable_value_max: int = 150
    cable_saturation_max: int = 190

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CableDetectionConfig":
        hsv_lower = tuple(int(v) for v in raw["hsv_lower"]) if "hsv_lower" in raw else None
        hsv_upper = tuple(int(v) for v in raw["hsv_upper"]) if "hsv_upper" in raw else None
        return cls(
            canny_low=int(raw.get("canny_low", 50)),
            canny_high=int(raw.get("canny_high", 150)),
            morph_length_px=int(raw.get("morph_length_px", 25)),
            min_cable_px=int(raw.get("min_cable_px", 80)),
            hsv_lower=hsv_lower,
            hsv_upper=hsv_upper,
            cable_value_max=int(raw.get("cable_value_max", 150)),
            cable_saturation_max=int(raw.get("cable_saturation_max", 190)),
        )


@dataclass(slots=True)
class StereoCalibration:
    projection_left: np.ndarray
    projection_right: np.ndarray

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StereoCalibration":
        if "projection_left" not in raw and "projection_right" not in raw:
            fx = float(raw["fx"])
            fy = float(raw.get("fy", fx))
            cx = float(raw.get("cx", raw.get("ppx")))
            cy = float(raw.get("cy", raw.get("ppy")))
            baseline_mm = float(raw.get("baseline_mm", raw.get("baseline")))
            return cls.from_camera_parameters(fx, fy, cx, cy, baseline_mm)

        return cls(
            projection_left=_as_matrix(raw["projection_left"], (3, 4), "projection_left"),
            projection_right=_as_matrix(raw["projection_right"], (3, 4), "projection_right"),
        )

    @classmethod
    def from_zed_conf(cls, parser: configparser.ConfigParser, mode: str = STEREO_MODE) -> "StereoCalibration":
        left_section = f"LEFT_CAM_{mode}"
        stereo_section = "STEREO"

        if not parser.has_section(left_section):
            raise ValueError(f"В .conf не найдена секция [{left_section}].")
        if not parser.has_section(stereo_section):
            raise ValueError("В .conf не найдена секция [STEREO].")

        fx = parser.getfloat(left_section, "fx")
        fy = parser.getfloat(left_section, "fy")
        cx = parser.getfloat(left_section, "cx")
        cy = parser.getfloat(left_section, "cy")
        baseline_mm = parser.getfloat(stereo_section, "Baseline")
        return cls.from_camera_parameters(fx, fy, cx, cy, baseline_mm)

    @classmethod
    def from_camera_parameters(
        cls,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        baseline_mm: float,
    ) -> "StereoCalibration":
        if fx <= 0 or fy <= 0 or baseline_mm <= 0:
            raise ValueError("fx, fy и baseline_mm должны быть положительными числами.")

        projection_left = np.array([
            [fx, 0.0, cx, 0.0],
            [0.0, fy, cy, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float64)
        projection_right = np.array([
            [fx, 0.0, cx, -fx * baseline_mm],
            [0.0, fy, cy, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float64)
        return cls(projection_left=projection_left, projection_right=projection_right)


@dataclass(slots=True)
class SystemConfig:
    stereo: StereoCalibration
    cable_detection: CableDetectionConfig = field(default_factory=CableDetectionConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SystemConfig":
        return cls(
            stereo=StereoCalibration.from_dict(raw["stereo"]),
            cable_detection=CableDetectionConfig.from_dict(raw.get("cable_detection", {})),
        )


def load_config(path: Path) -> SystemConfig:
    if path.suffix.lower() == ".conf":
        parser = configparser.ConfigParser()
        parser.optionxform = str
        read_files = parser.read(path, encoding="utf-8")
        if not read_files:
            raise FileNotFoundError(path)
        return SystemConfig(
            stereo=StereoCalibration.from_zed_conf(parser),
            cable_detection=CableDetectionConfig(),
        )

    raise ValueError(f"{path}: ожидается официальный ZED .conf файл.")


def _as_matrix(raw: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.shape != shape:
        raise ValueError(f"Ожидалась матрица {name} размера {shape}, получено {matrix.shape}.")
    return matrix
