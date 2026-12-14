# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only
"""OpenCV-обработка стереопар: поиск тросов, измерение длины и экспорт 3D-моделей."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app_config import (
    CABLE_COLORS,
    CABLE_SIDES,
    CLAW_IGNORE_FRACTION,
    CLAW_IGNORE_MIN_PX,
    INNER_CABLE_CLAW_IGNORE_FRACTION,
    INNER_CABLE_CLAW_IGNORE_MIN_PX,
    CableDetectionConfig,
    StereoCalibration,
    cv2,
)


def polyline_px_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def triangulate_stereo_endpoints(
    left_pts: np.ndarray,
    right_pts: np.ndarray,
    stereo: StereoCalibration,
) -> float | None:
    """Триангулирует концы троса из стереопары и возвращает 3D-расстояние в мм."""
    results: dict[str, np.ndarray] = {}
    for key, lp, rp in [
        ("start", left_pts[0], right_pts[0]),
        ("end", left_pts[-1], right_pts[-1]),
    ]:
        l2 = np.asarray(lp, dtype=np.float64).reshape(2, 1)
        r2 = np.asarray(rp, dtype=np.float64).reshape(2, 1)
        hom = cv2.triangulatePoints(stereo.projection_left, stereo.projection_right, l2, r2)
        if abs(float(hom[3, 0])) < 1e-9:
            return None
        results[key] = (hom[:3, 0] / hom[3, 0]).astype(np.float64)

    return float(np.linalg.norm(results["end"] - results["start"]))


def triangulate_stereo_polyline(
    left_pts: np.ndarray,
    right_pts: np.ndarray,
    stereo: StereoCalibration,
    sample_count: int = 80,
) -> np.ndarray | None:
    if len(left_pts) < 2 or len(right_pts) < 2:
        return None

    left_sampled = _resample_polyline_to_count(left_pts, sample_count)
    right_sampled = _resample_polyline_to_count(right_pts, sample_count)
    left_2d = left_sampled.astype(np.float64).T
    right_2d = right_sampled.astype(np.float64).T
    hom = cv2.triangulatePoints(stereo.projection_left, stereo.projection_right, left_2d, right_2d)
    valid = np.abs(hom[3]) > 1e-9
    if int(valid.sum()) < 2:
        return None

    points_3d = (hom[:3, valid] / hom[3, valid]).T.astype(np.float64)
    return points_3d


def export_stereo_cables_obj(
    left_cables: dict[str, np.ndarray],
    right_cables: dict[str, np.ndarray],
    stereo: StereoCalibration,
    path: Path,
) -> None:
    lines = [
        "# 3D model of detected prosthesis cables",
        "# Units: millimeters, camera coordinate system",
    ]
    vertex_index = 1

    for side in CABLE_SIDES:
        points_3d = triangulate_stereo_polyline(left_cables[side], right_cables[side], stereo)
        if points_3d is None:
            continue

        object_name = "outer_left_cable" if side == "left" else "inner_right_cable"
        lines.append(f"o {object_name}")
        for x, y, z in points_3d:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")

        indices = " ".join(str(index) for index in range(vertex_index, vertex_index + len(points_3d)))
        lines.append(f"l {indices}")
        vertex_index += len(points_3d)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_cables(
    frame_bgr: np.ndarray,
    cfg: CableDetectionConfig,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Детектирует оба троса рядом с розовым протезом. Возвращает (сторона -> точки, визуализация)."""
    viz = frame_bgr.copy()

    prosthesis = _detect_prosthesis(frame_bgr)
    if prosthesis is None:
        cv2.putText(viz, "prosthesis not found", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return {}, viz

    prosthesis_mask, prosthesis_bbox = prosthesis
    prosthesis_mask = _largest_mask_component(prosthesis_mask)
    prosthesis_bbox = _bbox_from_mask(prosthesis_mask) or prosthesis_bbox
    prosthesis_axes = _prosthesis_axes(prosthesis_mask)
    cable_mask, roi_bbox = _make_cable_candidate_mask(
        frame_bgr,
        prosthesis_mask,
        prosthesis_bbox,
        cfg,
    )
    cable_mask = _remove_distal_claw_region(cable_mask, prosthesis_mask)
    x, y, w, h = prosthesis_bbox
    rx, ry, rw, rh = roi_bbox
    cv2.rectangle(viz, (rx, ry), (rx + rw, ry + rh), (255, 0, 0), 2)
    cv2.rectangle(viz, (x, y), (x + w, y + h), (0, 255, 255), 2)

    detected: dict[str, np.ndarray] = {}
    missing: list[str] = []
    guide_cables = _detect_cables_from_guides(prosthesis_mask, prosthesis_bbox, cable_mask)
    for side in CABLE_SIDES:
        pts = guide_cables.get(side)
        if pts is None or len(pts) < 2:
            component_mask = _select_cable_component(
                cable_mask,
                prosthesis_bbox,
                roi_bbox,
                side,
                cfg,
                prosthesis_axes,
            )
            if component_mask is None:
                missing.append(side)
                continue

            pts = _centerline_from_mask(component_mask)
        if len(pts) < 2:
            missing.append(side)
            continue

        detected[side] = pts.astype(np.float32)
        color = CABLE_COLORS[side]
        cv2.polylines(viz, [pts.astype(np.int32)], False, color, 3)
        cv2.circle(viz, tuple(pts[0].astype(int)), 6, (0, 0, 255), -1)
        cv2.circle(viz, tuple(pts[-1].astype(int)), 6, (255, 128, 0), -1)

    if missing:
        text = "missing: " + ",".join(missing)
        cv2.putText(viz, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    return detected, viz


def _detect_prosthesis(frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    red_orange = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 45, 80], dtype=np.uint8), np.array([18, 255, 255], dtype=np.uint8)),
        cv2.inRange(hsv, np.array([170, 45, 80], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8)),
    )
    red_orange = cv2.morphologyEx(red_orange, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    red_orange = cv2.morphologyEx(red_orange, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))

    contours, _ = cv2.findContours(red_orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 150]
    if not contours:
        return None

    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 500:
        return None

    bx, by, bw, bh = cv2.boundingRect(best)
    ex0 = max(0, bx - 80)
    ey0 = max(0, by - 80)
    ex1 = min(frame_bgr.shape[1], bx + bw + 80)
    ey1 = min(frame_bgr.shape[0], by + bh + 80)
    selected_contours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x + w < ex0 or x > ex1 or y + h < ey0 or y > ey1:
            continue
        selected_contours.append(contour)

    if not selected_contours:
        selected_contours = [best]

    x, y, w, h = cv2.boundingRect(best)
    mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, selected_contours, -1, 255, thickness=cv2.FILLED)
    return mask, (x, y, w, h)


def _largest_mask_component(mask: np.ndarray) -> np.ndarray:
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if label_count <= 1:
        return mask

    largest_label = max(range(1, label_count), key=lambda label: int(stats[label, cv2.CC_STAT_AREA]))
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    return cv2.boundingRect(points)


def _prosthesis_axes(prosthesis_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.where(prosthesis_mask > 0)
    if len(xs) < 2:
        center = np.array([prosthesis_mask.shape[1] / 2.0, prosthesis_mask.shape[0] / 2.0], dtype=np.float64)
        tangent = np.array([1.0, 0.0], dtype=np.float64)
        normal = np.array([0.0, 1.0], dtype=np.float64)
        return center, tangent, normal

    coords = np.column_stack([xs, ys]).astype(np.float64)
    center = coords.mean(axis=0)
    covariance = np.cov(coords - center, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tangent = eigenvectors[:, int(np.argmax(eigenvalues))]

    if abs(tangent[0]) >= abs(tangent[1]):
        if tangent[0] < 0:
            tangent = -tangent
    elif tangent[1] < 0:
        tangent = -tangent

    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
    if abs(tangent[1]) > abs(tangent[0]):
        if normal[0] < 0:
            normal = -normal
    elif normal[1] < 0:
        normal = -normal

    return center, tangent, normal


def _detect_cables_from_guides(
    prosthesis_mask: np.ndarray,
    prosthesis_bbox: tuple[int, int, int, int],
    cable_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    guide_paths = _side_guide_paths(prosthesis_mask)
    detected: dict[str, np.ndarray] = {}

    for side, guide in guide_paths.items():
        pts = _snap_guide_to_cable_mask(guide, cable_mask)
        pts = _trim_base_tail(pts, prosthesis_bbox)
        pts = _trim_distal_claw_tail(pts, prosthesis_mask, side)
        if len(pts) >= 2 and polyline_px_length(pts) >= 40.0:
            detected[side] = pts.astype(np.float32)

    return detected


def _side_guide_paths(prosthesis_mask: np.ndarray) -> dict[str, np.ndarray]:
    guide_mask = cv2.dilate(
        prosthesis_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        iterations=1,
    )
    guide_mask = cv2.morphologyEx(
        guide_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43)),
    )

    contours, _ = cv2.findContours(guide_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(contour) < 6:
        return {}

    center, tangent, normal = _prosthesis_axes(guide_mask)
    projection = (contour - center) @ tangent
    start_idx = int(np.argmin(projection))
    end_idx = int(np.argmax(projection))
    raw_paths = [
        _contour_arc(contour, start_idx, end_idx),
        _contour_arc(contour, end_idx, start_idx),
    ]

    paths: list[tuple[float, np.ndarray]] = []
    for raw_path in raw_paths:
        if len(raw_path) < 2:
            continue
        if float((raw_path[0] - center) @ tangent) > float((raw_path[-1] - center) @ tangent):
            raw_path = raw_path[::-1]
        path = _smooth_polyline(_resample_polyline(raw_path, step_px=4.0), window=9)
        if len(path) < 2:
            continue
        side_coord = float(np.mean((path.astype(np.float64) - center) @ normal))
        paths.append((side_coord, path))

    if len(paths) < 2:
        return {}

    paths.sort(key=lambda item: item[0])
    return {
        "left": paths[0][1],
        "right": paths[1][1],
    }


def _contour_arc(contour: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    if start_idx <= end_idx:
        return contour[start_idx:end_idx + 1]
    return np.vstack([contour[start_idx:], contour[:end_idx + 1]])


def _snap_guide_to_cable_mask(
    guide: np.ndarray,
    cable_mask: np.ndarray,
    radius_px: int = 16,
) -> np.ndarray:
    height, width = cable_mask.shape
    snapped: list[np.ndarray] = []
    hits: list[bool] = []

    for point in guide.astype(np.float32):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        x0 = max(0, x - radius_px)
        x1 = min(width, x + radius_px + 1)
        y0 = max(0, y - radius_px)
        y1 = min(height, y + radius_px + 1)

        local_ys, local_xs = np.where(cable_mask[y0:y1, x0:x1] > 0)
        if len(local_xs) == 0:
            snapped.append(point)
            hits.append(False)
            continue

        local_points = np.column_stack([local_xs + x0, local_ys + y0]).astype(np.float32)
        nearest_idx = int(np.argmin(np.sum((local_points - point) ** 2, axis=1)))
        nearest = local_points[nearest_idx]
        snapped.append(nearest * 0.75 + point * 0.25)
        hits.append(True)

    snapped_array = np.asarray(snapped, dtype=np.float32)
    hit_array = np.asarray(hits, dtype=bool)
    if int(hit_array.sum()) >= 4:
        hit_indices = np.where(hit_array)[0]
        start = max(0, int(hit_indices[0]) - 2)
        end = min(len(snapped_array) - 1, int(hit_indices[-1]) + 2)
        snapped_array = snapped_array[start:end + 1]

    return _smooth_polyline(snapped_array, window=9)


def _trim_base_tail(points: np.ndarray, prosthesis_bbox: tuple[int, int, int, int]) -> np.ndarray:
    if len(points) < 4:
        return points

    _, y, _, h = prosthesis_bbox
    bottom_limit = y + h - max(48.0, h * 0.10)
    keep = points[:, 1] <= bottom_limit
    if int(keep.sum()) >= 4:
        return points[keep]
    return points


def _remove_distal_claw_region(cable_mask: np.ndarray, prosthesis_mask: np.ndarray) -> np.ndarray:
    cutoff = _distal_claw_cutoff(prosthesis_mask)
    if cutoff is None:
        return cable_mask

    center, tangent, limit, keep_less_than_limit = cutoff
    ys, xs = np.indices(cable_mask.shape)
    coords = np.stack([xs, ys], axis=-1).astype(np.float64)
    projection = (coords - center) @ tangent
    if keep_less_than_limit:
        keep_mask = np.where(projection <= limit, 255, 0).astype(np.uint8)
    else:
        keep_mask = np.where(projection >= limit, 255, 0).astype(np.uint8)
    return cv2.bitwise_and(cable_mask, keep_mask)


def _trim_distal_claw_tail(points: np.ndarray, prosthesis_mask: np.ndarray, side: str) -> np.ndarray:
    if len(points) < 4:
        return points

    cutoff = _distal_claw_cutoff(prosthesis_mask, side)
    if cutoff is None:
        return points

    center, tangent, limit, keep_less_than_limit = cutoff
    point_projection = (points.astype(np.float64) - center) @ tangent
    if keep_less_than_limit:
        keep = point_projection <= limit
    else:
        keep = point_projection >= limit
    if int(keep.sum()) >= 4:
        return points[keep]

    return points


def _distal_claw_cutoff(
    prosthesis_mask: np.ndarray,
    side: str | None = None,
) -> tuple[np.ndarray, np.ndarray, float, bool] | None:
    center, tangent, _ = _prosthesis_axes(prosthesis_mask)
    mask_ys, mask_xs = np.where(prosthesis_mask > 0)
    if len(mask_xs) < 2:
        return None

    mask_points = np.column_stack([mask_xs, mask_ys]).astype(np.float64)
    mask_projection = (mask_points - center) @ tangent
    min_projection = float(mask_projection.min())
    max_projection = float(mask_projection.max())
    prosthesis_length = max_projection - min_projection
    if prosthesis_length < 1.0:
        return None

    claw_margin = max(CLAW_IGNORE_MIN_PX, prosthesis_length * CLAW_IGNORE_FRACTION)
    if side == "right":
        claw_margin = max(
            INNER_CABLE_CLAW_IGNORE_MIN_PX,
            prosthesis_length * INNER_CABLE_CLAW_IGNORE_FRACTION,
        )

    edge_band = max(12.0, prosthesis_length * 0.08)
    min_edge = mask_points[mask_projection <= min_projection + edge_band]
    max_edge = mask_points[mask_projection >= max_projection - edge_band]
    if len(min_edge) == 0 or len(max_edge) == 0:
        return None

    min_edge_center = min_edge.mean(axis=0)
    max_edge_center = max_edge.mean(axis=0)
    vertical_gap = abs(float(min_edge_center[1] - max_edge_center[1]))
    y_threshold = max(18.0, prosthesis_mask.shape[0] * 0.035)

    if vertical_gap >= y_threshold:
        claw_is_min_projection = bool(min_edge_center[1] < max_edge_center[1])
    else:
        claw_is_min_projection = bool(min_edge_center[0] > max_edge_center[0])

    if claw_is_min_projection:
        return center, tangent, min_projection + claw_margin, False

    return center, tangent, max_projection - claw_margin, True


def _resample_polyline(points: np.ndarray, step_px: float) -> np.ndarray:
    if len(points) < 2:
        return points.astype(np.float32)

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total < 1.0:
        return points.astype(np.float32)

    sample_count = max(2, int(total / step_px) + 1)
    targets = np.linspace(0.0, total, sample_count)
    xs = np.interp(targets, cumulative, points[:, 0])
    ys = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack([xs, ys]).astype(np.float32)


def _resample_polyline_to_count(points: np.ndarray, sample_count: int) -> np.ndarray:
    points = points.astype(np.float64)
    if len(points) < 2:
        return points

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total < 1e-6:
        return np.repeat(points[:1], sample_count, axis=0)

    targets = np.linspace(0.0, total, sample_count)
    xs = np.interp(targets, cumulative, points[:, 0])
    ys = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack([xs, ys])


def _smooth_polyline(points: np.ndarray, window: int) -> np.ndarray:
    if len(points) < window:
        return points.astype(np.float32)

    kernel = np.ones(window, dtype=np.float32) / float(window)
    padding = window // 2
    smoothed = points.astype(np.float32).copy()
    for axis in (0, 1):
        padded = np.pad(smoothed[:, axis], (padding, padding), mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")

    return smoothed


def _make_cable_candidate_mask(
    frame_bgr: np.ndarray,
    prosthesis_mask: np.ndarray,
    prosthesis_bbox: tuple[int, int, int, int],
    cfg: CableDetectionConfig,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    x, y, w, h = prosthesis_bbox
    height, width = frame_bgr.shape[:2]

    margin_x = max(140, int(w * 0.25))
    x0 = max(0, x - margin_x)
    x1 = min(width, x + w + margin_x)
    y0 = max(0, y - 90)
    y1 = min(height, y + h + 120)

    roi_mask = np.zeros((height, width), dtype=np.uint8)
    roi_mask[y0:y1, x0:x1] = 255

    dark_gray = (value < cfg.cable_value_max) & (saturation < cfg.cable_saturation_max)
    very_dark = value < 85
    cable_mask = np.where(
        dark_gray | very_dark,
        255,
        0,
    ).astype(np.uint8)

    outer_band = cv2.dilate(
        prosthesis_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)),
        iterations=1,
    )
    inner_core = cv2.erode(
        prosthesis_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        iterations=1,
    )
    cable_band = cv2.bitwise_and(outer_band, cv2.bitwise_not(inner_core))

    cable_mask = cv2.bitwise_and(cable_mask, roi_mask)
    cable_mask = cv2.bitwise_and(cable_mask, cable_band)
    cable_mask = cv2.morphologyEx(cable_mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    cable_mask = cv2.morphologyEx(
        cable_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    return cable_mask, (x0, y0, x1 - x0, y1 - y0)


def _select_cable_component(
    cable_mask: np.ndarray,
    prosthesis_bbox: tuple[int, int, int, int],
    roi_bbox: tuple[int, int, int, int],
    side: str,
    cfg: CableDetectionConfig,
    prosthesis_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray | None:
    candidates = _find_cable_components(cable_mask, prosthesis_bbox, roi_bbox, cfg, prosthesis_axes)
    ranked = _rank_cable_candidates(candidates, prosthesis_bbox)
    if len(ranked) < 2:
        return None

    best = ranked[0] if side == "left" else ranked[1]
    selected = np.zeros_like(cable_mask)
    for candidate in _cable_fragments_for_anchor(candidates, best, prosthesis_bbox):
        selected[candidate["mask"] > 0] = 255

    return selected


def _rank_cable_candidates(
    candidates: list[dict[str, Any]],
    prosthesis_bbox: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    _, _, pw, ph = prosthesis_bbox
    min_side_gap = max(6.0, min(pw, ph) * 0.015)
    selected: list[dict[str, Any]] = []

    for pool in (
        [item for item in candidates if item["side_coord"] < -min_side_gap],
        [item for item in candidates if item["side_coord"] > min_side_gap],
    ):
        if pool:
            selected.append(max(pool, key=lambda item: item["score"]))

    if len(selected) < 2:
        min_distance = max(18.0, min(pw, ph) * 0.08)
        selected = []
        for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
            if any(abs(candidate["side_coord"] - item["side_coord"]) < min_distance for item in selected):
                continue
            selected.append(candidate)
            if len(selected) == 2:
                break

    return sorted(selected, key=lambda item: item["side_coord"])


def _cable_fragments_for_anchor(
    candidates: list[dict[str, Any]],
    anchor: dict[str, Any],
    prosthesis_bbox: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    _, _, pw, ph = prosthesis_bbox
    side_tolerance = max(42.0, min(pw, ph) * 0.18)
    weak_score_limit = anchor["score"] * 0.16
    fragments: list[dict[str, Any]] = []

    for candidate in candidates:
        side_distance = abs(candidate["side_coord"] - anchor["side_coord"])
        same_side = candidate["side_coord"] * anchor["side_coord"] >= -8.0
        strong_fragment = candidate["score"] >= weak_score_limit

        if side_distance <= side_tolerance and same_side and strong_fragment:
            fragments.append(candidate)

    if anchor not in fragments:
        fragments.append(anchor)

    return fragments


def _find_cable_components(
    cable_mask: np.ndarray,
    prosthesis_bbox: tuple[int, int, int, int],
    roi_bbox: tuple[int, int, int, int],
    cfg: CableDetectionConfig,
    prosthesis_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[dict[str, Any]]:
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(cable_mask, connectivity=8)
    px, py, pw, ph = prosthesis_bbox
    rx, ry, rw, rh = roi_bbox
    center, tangent, normal = prosthesis_axes

    candidates: list[dict[str, Any]] = []
    for label in range(1, label_count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 10 or max(w, h) < 18:
            continue
        if y + h > py + ph + 8:
            continue

        touches_roi = (
            x <= rx + 2
            or x + w >= rx + rw - 2
            or y <= ry + 2
            or y + h >= ry + rh - 2
        )
        if touches_roi:
            continue

        component_mask = np.where(labels == label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        length = max(cv2.arcLength(contour, False) for contour in contours)
        if length < cfg.min_cable_px:
            continue

        elongation = max(w, h) / max(1, min(w, h))
        if elongation < 1.15:
            continue

        fill_ratio = area / max(1, w * h)
        if fill_ratio > 0.62:
            continue

        component_center = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float64)
        side_coord = float((component_center - center) @ normal)
        along_coord = float((component_center - center) @ tangent)
        fill_bonus = max(0.1, 1.0 - min(fill_ratio, 0.9) * 1.3)
        side_bonus = 1.0 + min(abs(side_coord), 80.0) / 160.0
        score = length * (elongation ** 1.1) * fill_bonus * side_bonus
        candidates.append({
            "score": score,
            "center_x": component_center[0],
            "center_y": component_center[1],
            "side_coord": side_coord,
            "along_coord": along_coord,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "length": length,
            "mask": component_mask,
        })

    return candidates


def _centerline_from_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) < 2:
        return np.empty((0, 2), dtype=np.float32)

    coords = np.column_stack([xs, ys]).astype(np.float64)
    mean = coords.mean(axis=0)
    centered = coords - mean
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]

    if abs(direction[0]) >= abs(direction[1]):
        if direction[0] < 0:
            direction = -direction
    elif direction[1] < 0:
        direction = -direction

    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    longitudinal = centered @ direction
    transverse = centered @ normal
    min_longitudinal = float(longitudinal.min())
    bins = np.floor((longitudinal - min_longitudinal) / 2.0).astype(np.int32)

    points_raw: list[np.ndarray] = []
    for bin_number in np.unique(bins):
        in_bin = bins == bin_number
        if int(in_bin.sum()) < 2:
            continue

        point = (
            mean
            + float(np.median(longitudinal[in_bin])) * direction
            + float(np.median(transverse[in_bin])) * normal
        )
        points_raw.append(point)

    if len(points_raw) < 2:
        return np.empty((0, 2), dtype=np.float32)

    points = np.asarray(points_raw, dtype=np.float32)
    if len(points) >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        for axis in (0, 1):
            padded = np.pad(points[:, axis], (2, 2), mode="edge")
            points[:, axis] = np.convolve(padded, kernel, mode="valid")

    return points
