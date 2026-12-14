# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only
"""Сценарии запуска анализа и формирование текстовых отчетов."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app_config import (
    CABLE_LABELS,
    CABLE_SIDES,
    CODE_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OUT_DIR,
    SystemConfig,
    cv2,
    load_config,
    require_cv2,
)
from processing import export_stereo_cables_obj, polyline_px_length, triangulate_stereo_endpoints, detect_cables

UI_WIDTH = 92


def print_line(char: str = "-", width: int = UI_WIDTH, *, stream: Any = sys.stdout) -> None:
    print(char * width, file=stream)


def print_section(title: str, char: str = "=", width: int = UI_WIDTH) -> None:
    print()
    print_line(char, width)
    print(title)
    print_line(char, width)


def print_subsection(title: str, width: int = UI_WIDTH) -> None:
    print()
    print(title)
    print_line("-", width)


def format_output_value(value: Any) -> Any:
    if not isinstance(value, Path):
        return value

    path = value.resolve()
    for base in (Path.cwd().resolve(), CODE_DIR.parent.resolve()):
        try:
            return path.relative_to(base)
        except ValueError:
            continue
    return path


def print_kv(label: str, value: Any, *, indent: int = 2, stream: Any = sys.stdout) -> None:
    value = format_output_value(value)
    print(f"{' ' * indent}{label:<18}: {value}", file=stream)


def print_status(status: str, message: str, *, stream: Any = sys.stdout) -> None:
    print(f"[{status}] {message}", file=stream)


def print_error(message: str) -> None:
    print_status("ERROR", message, stream=sys.stderr)


def print_warning(message: str) -> None:
    print_status("WARN", message)


@dataclass(slots=True)
class MomentResult:
    label: str
    lengths_px: dict[str, float]
    lengths_3d_mm: dict[str, float | None]


@dataclass(slots=True)
class CableTrend:
    side: str
    delta_px: float
    px_status: str
    delta_3d_mm: float | None
    mm_status: str


@dataclass(slots=True)
class AnalysisTrendReport:
    title: str
    cable_trends: list[CableTrend]


def dispatch_command(args: argparse.Namespace) -> int:
    if args.command == "compare":
        return run_compare_moments(args, load_config(args.calibration))
    raise RuntimeError(f"Неизвестная команда: {args.command}")


def run_default_analysis() -> int:
    config = load_config(DEFAULT_CONFIG_PATH)
    return run_compare_moment_groups(
        data_dir=DEFAULT_DATA_DIR,
        out_dir=DEFAULT_OUT_DIR,
        config=config,
        group_size=3,
        verbose=False,
    )


def run_compare_moment_groups(
    data_dir: Path,
    out_dir: Path,
    config: SystemConfig,
    group_size: int,
    verbose: bool = False,
) -> int:
    pairs = _find_moment_pairs(data_dir)
    if not pairs:
        raise RuntimeError(
            f"Не найдено пар moment{{N}}_left / moment{{N}}_right в {data_dir}.\n"
            "Сначала запусти capture.py."
        )

    print_section("Автоматический анализ")
    print_kv("Изображения", data_dir)
    print_kv("Результаты", out_dir)
    print_kv("Найдено моментов", len(pairs))
    print_kv("Размер пакета", group_size)

    grouped: dict[int, list[tuple[int, Path, Path]]] = {}
    for pair in pairs:
        number = pair[0]
        group_number = (number - 1) // group_size + 1
        grouped.setdefault(group_number, []).append(pair)

    trend_reports: list[AnalysisTrendReport] = []
    for group_number in sorted(grouped):
        group_pairs = sorted(grouped[group_number], key=lambda item: item[0])
        if len(group_pairs) < 2:
            print_warning(
                f"Пакет {group_number} пропущен: найден только момент "
                f"{_format_moment_numbers(group_pairs)}."
            )
            continue

        moments_text = ",".join(str(number) for number, _, _ in group_pairs)
        args = argparse.Namespace(
            command="compare",
            data_dir=str(data_dir),
            moments=moments_text,
            out_dir=str(out_dir),
            verbose=verbose,
            summary_title=f"Пакет {group_number}: моменты {_format_moment_numbers(group_pairs)}",
            trend_reports=trend_reports,
        )
        status = run_compare_moments(args, config)
        if status != 0:
            return status

    _print_overall_trend_summary(trend_reports)
    print_status("OK", f"Готово. Визуализации и OBJ-модели сохранены в {format_output_value(out_dir)}.")
    return 0


def run_compare_moments(args: argparse.Namespace, config: SystemConfig) -> int:
    require_cv2()

    verbose = bool(getattr(args, "verbose", False))
    summary_title = getattr(args, "summary_title", None)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    pairs = _find_moment_pairs(data_dir)
    if not pairs:
        raise RuntimeError(
            f"Не найдено пар moment{{N}}_left / moment{{N}}_right в {data_dir}.\n"
            "Сначала запусти capture.py."
        )
    if args.moments:
        selected_numbers = _parse_moment_selection(args.moments)
        available_numbers = {number for number, _, _ in pairs}
        missing = sorted(selected_numbers - available_numbers)
        if missing:
            raise RuntimeError(
                "Не найдены выбранные моменты: "
                f"{', '.join(str(n) for n in missing)}. "
                f"Доступные: {_format_moment_numbers(pairs)}"
            )
        pairs = [pair for pair in pairs if pair[0] in selected_numbers]

    if len(pairs) < 2:
        raise RuntimeError("Нужно минимум 2 момента для сравнения.")

    if verbose:
        print_section("Подготовка анализа")
        print_kv("Найдено моментов", len(pairs))
        print_kv("Анализируются", _format_moment_numbers(pairs))
        print_kv("Папка данных", data_dir)
        print_kv("Результаты", out_dir)

    moments: list[MomentResult] = []
    for moment_number, left_path, right_path in pairs:
        label = f"Момент {moment_number}"
        if verbose:
            print_subsection(label)
            print_kv("Левое изображение", left_path.name)
            print_kv("Правое изображение", right_path.name)

        left_img = cv2.imread(str(left_path))
        if left_img is None:
            raise RuntimeError(f"Не удалось прочитать {left_path}")
        right_img = cv2.imread(str(right_path))
        if right_img is None:
            raise RuntimeError(f"Не удалось прочитать {right_path}")

        left_cables, left_viz = detect_cables(left_img, config.cable_detection)
        right_cables, right_viz = detect_cables(right_img, config.cable_detection)

        missing_left = [side for side in CABLE_SIDES if side not in left_cables]
        missing_right = [side for side in CABLE_SIDES if side not in right_cables]
        if missing_left:
            names = ", ".join(CABLE_LABELS[side] for side in missing_left)
            raise RuntimeError(f"{label}: не найден трос на левом изображении: {names}.")
        if missing_right:
            names = ", ".join(CABLE_LABELS[side] for side in missing_right)
            raise RuntimeError(f"{label}: не найден трос на правом изображении: {names}.")

        lengths_px: dict[str, float] = {}
        lengths_3d_mm: dict[str, float | None] = {}
        for side in CABLE_SIDES:
            left_len = polyline_px_length(left_cables[side])
            right_len = polyline_px_length(right_cables[side])
            avg_len = (left_len + right_len) / 2.0
            cable_3d_mm = triangulate_stereo_endpoints(left_cables[side], right_cables[side], config.stereo)
            lengths_px[side] = avg_len
            lengths_3d_mm[side] = cable_3d_mm

            if verbose:
                print()
                print_status("ТРОС", CABLE_LABELS[side])
                print_kv("левый вид", f"{left_len:.1f} px", indent=4)
                print_kv("правый вид", f"{right_len:.1f} px", indent=4)
                print_kv("среднее", f"{avg_len:.1f} px", indent=4)
                if cable_3d_mm is not None:
                    print_kv("3D длина", f"{cable_3d_mm:.2f} мм", indent=4)
                else:
                    print_kv("3D длина", "N/A", indent=4)

        h = max(left_viz.shape[0], right_viz.shape[0])
        if left_viz.shape[0] != h:
            s = h / left_viz.shape[0]
            left_viz = cv2.resize(left_viz, (int(left_viz.shape[1] * s), h))
        if right_viz.shape[0] != h:
            s = h / right_viz.shape[0]
            right_viz = cv2.resize(right_viz, (int(right_viz.shape[1] * s), h))
        viz_path = out_dir / f"moment_{moment_number}.jpg"
        if not cv2.imwrite(str(viz_path), np.hstack([left_viz, right_viz])):
            raise RuntimeError(f"Не удалось сохранить визуализацию: {viz_path}")
        model_path = model_dir / f"moment_{moment_number}.obj"
        export_stereo_cables_obj(left_cables, right_cables, config.stereo, model_path)
        if verbose:
            print()
            print_status("OK", "Результаты момента сохранены")
            print_kv("Визуализация", viz_path, indent=4)
            print_kv("3D модель", model_path, indent=4)

        moments.append(MomentResult(
            label=label,
            lengths_px=lengths_px,
            lengths_3d_mm=lengths_3d_mm,
        ))

    if verbose:
        _print_reference_comparison(moments)
        _print_three_moment_trend_summary(moments)
    else:
        report = _print_compact_analysis_summary(moments, summary_title)
        trend_reports = getattr(args, "trend_reports", None)
        if report is not None and trend_reports is not None:
            trend_reports.append(report)

    return 0


def _interpret(delta: float) -> str:
    if abs(delta) < 1.0:
        return "не изменился"
    return "удлинился (провис)" if delta > 0 else "укоротился (натяжение)"


def _print_reference_comparison(moments: list[MomentResult]) -> None:
    ref = moments[0]
    for side in CABLE_SIDES:
        print_section(f"Сравнение с {ref.label}: {CABLE_LABELS[side]} трос", "=", 86)
        print(f"{'Момент':<10} {'2D (px)':>10} {'Δ 2D (px)':>12} {'3D (мм)':>10} {'Δ 3D (мм)':>12}  Статус")
        print_line("-", 86)
        for m in moments:
            delta_px = m.lengths_px[side] - ref.lengths_px[side]
            current_3d = m.lengths_3d_mm[side]
            ref_3d = ref.lengths_3d_mm[side]
            delta_3d = current_3d - ref_3d if current_3d is not None and ref_3d is not None else None
            d3d_str = f"{delta_3d:+.2f}" if delta_3d is not None else "N/A"
            mm_str = f"{current_3d:.2f}" if current_3d is not None else "N/A"
            status = _interpret(delta_3d if delta_3d is not None else delta_px)
            print(f"{m.label:<10} {m.lengths_px[side]:>10.1f} {delta_px:>+12.1f} {mm_str:>10} {d3d_str:>12}  {status}")


def _print_compact_analysis_summary(
    moments: list[MomentResult],
    title: str | None = None,
) -> AnalysisTrendReport | None:
    if len(moments) != 3:
        _print_reference_comparison(moments)
        return None

    title = title or f"Анализ моментов: {_format_result_moment_numbers(moments)}"
    report = _build_analysis_trend_report(moments, title)

    print()
    print(title)
    print_line("-", 82)
    print(f"{'Трос':<22} {'Δ2D 1->3':>12} {'Основной вывод':<18} {'Δ3D 1->3':>12} {'3D-контроль':<16}")
    print_line("-", 82)

    for trend in report.cable_trends:
        delta_3d_text = f"{trend.delta_3d_mm:+.2f} мм" if trend.delta_3d_mm is not None else "N/A"
        print(
            f"{CABLE_LABELS[trend.side]:<22} {trend.delta_px:>+9.1f} px  "
            f"{trend.px_status:<18} {delta_3d_text:>12}  {trend.mm_status:<16}"
        )
    return report


def _build_analysis_trend_report(moments: list[MomentResult], title: str) -> AnalysisTrendReport:
    cable_trends: list[CableTrend] = []
    for side in CABLE_SIDES:
        px_values = [m.lengths_px[side] for m in moments]
        mm_values = [m.lengths_3d_mm[side] for m in moments]
        delta_px = px_values[-1] - px_values[0]
        px_status = _trend_status(px_values, tolerance=1.0)

        if all(value is not None for value in mm_values):
            mm_numbers = [float(value) for value in mm_values if value is not None]
            delta_3d = mm_numbers[-1] - mm_numbers[0]
            mm_status = _trend_status(mm_numbers, tolerance=1.0)
        else:
            delta_3d = None
            mm_status = "нет 3D"

        cable_trends.append(CableTrend(
            side=side,
            delta_px=delta_px,
            px_status=px_status,
            delta_3d_mm=delta_3d,
            mm_status=mm_status,
        ))

    return AnalysisTrendReport(title=title, cable_trends=cable_trends)


def _print_overall_trend_summary(reports: list[AnalysisTrendReport]) -> None:
    if not reports:
        return

    total_packages = len(reports)
    total_cables = sum(len(report.cable_trends) for report in reports)
    shortened_packages = sum(
        1 for report in reports
        if all(_is_shortening_status(trend.px_status) for trend in report.cable_trends)
    )
    shortened_cables = sum(
        1 for report in reports
        for trend in report.cable_trends
        if _is_shortening_status(trend.px_status)
    )
    shortening_percent = shortened_packages / total_packages * 100.0
    cable_percent = shortened_cables / total_cables * 100.0 if total_cables else 0.0

    print_section("Итоговая оценка по основному критерию")
    print_kv("Критерий", "уменьшение средней 2D-длины троса от 1-го к 3-му моменту")
    print_kv("Пакеты", f"{shortened_packages} из {total_packages} ({shortening_percent:.1f}%)")
    print_kv("Отдельные тросы", f"{shortened_cables} из {total_cables} ({cable_percent:.1f}%)")
    if shortened_packages > total_packages / 2:
        print_status("ИТОГ", "На большинстве пакетов наблюдается сокращение управляющих тросов.")
    else:
        print_status("ИТОГ", "Для большинства пакетов требуется повторный захват или настройка детектора.")
    print_status("INFO", "3D-оценка оставлена как контрольная, так как она чувствительна к точности найденных концов троса.")


def _print_three_moment_trend_summary(moments: list[MomentResult]) -> None:
    if len(moments) != 3:
        return

    print_section("Итог по тройке: изменение длины троса", "=", 118)
    print(
        f"{'Трос':<22} {'Моменты':<14} {'2D длины (px)':<28} "
        f"{'Δ2D 1->2':>10} {'Δ2D 2->3':>10} {'Итог 2D':<18} "
        f"{'3D длины (мм)':<28} {'Итог 3D'}"
    )
    print_line("-", 118)

    moment_numbers = ", ".join(m.label.replace("Момент ", "") for m in moments)
    for side in CABLE_SIDES:
        px_values = [m.lengths_px[side] for m in moments]
        mm_values = [m.lengths_3d_mm[side] for m in moments]
        delta_px_12 = px_values[1] - px_values[0]
        delta_px_23 = px_values[2] - px_values[1]
        px_status = _trend_status(px_values, tolerance=1.0)

        if all(value is not None for value in mm_values):
            mm_numbers = [float(value) for value in mm_values if value is not None]
            mm_text = " > ".join(f"{value:.1f}" for value in mm_numbers)
            mm_status = _trend_status(mm_numbers, tolerance=1.0)
        else:
            mm_text = "N/A"
            mm_status = "нет 3D"

        px_text = " > ".join(f"{value:.1f}" for value in px_values)
        print(
            f"{CABLE_LABELS[side]:<22} {moment_numbers:<14} {px_text:<28} "
            f"{delta_px_12:>+10.1f} {delta_px_23:>+10.1f} {px_status:<18} "
            f"{mm_text:<28} {mm_status}"
        )


def _trend_status(values: list[float], tolerance: float) -> str:
    first_delta = values[1] - values[0]
    second_delta = values[2] - values[1]
    total_delta = values[-1] - values[0]

    if first_delta < -tolerance and second_delta < -tolerance:
        return "сокращается"
    if first_delta > tolerance and second_delta > tolerance:
        return "увеличивается"
    if abs(first_delta) <= tolerance and abs(second_delta) <= tolerance:
        return "без изменений"
    if total_delta < -tolerance:
        return "сократился"
    if total_delta > tolerance:
        return "увеличился"
    return "смешанная динамика"


def _is_shortening_status(status: str) -> bool:
    return status in {"сокращается", "сократился"}


def _find_moment_pairs(data_dir: Path) -> list[tuple[int, Path, Path]]:
    """Ищет пары moment{N}_left.jpg / moment{N}_right.jpg, возвращает отсортированный список."""
    pairs: list[tuple[int, Path, Path]] = []
    for left in data_dir.glob("moment*_left.*"):
        n = left.stem.replace("moment", "").replace("_left", "")
        if not n.isdigit():
            continue
        right = left.with_name(f"moment{n}_right{left.suffix}")
        if right.exists():
            pairs.append((int(n), left, right))
    pairs.sort(key=lambda x: x[0])
    return pairs


def _format_moment_numbers(pairs: list[tuple[int, Path, Path]]) -> str:
    return ", ".join(str(number) for number, _, _ in pairs)


def _format_result_moment_numbers(moments: list[MomentResult]) -> str:
    return ", ".join(moment.label.replace("Момент ", "") for moment in moments)


def _parse_moment_selection(raw: str) -> set[int]:
    selected: set[int] = set()
    for chunk in raw.replace(" ", "").split(","):
        if not chunk:
            continue

        if "-" in chunk:
            start_text, end_text = chunk.split("-", maxsplit=1)
            if not start_text.isdigit() or not end_text.isdigit():
                raise ValueError(f"Некорректный диапазон моментов: {chunk}")

            start = int(start_text)
            end = int(end_text)
            if start <= 0 or end <= 0:
                raise ValueError("Номера моментов должны быть положительными.")
            if start > end:
                raise ValueError(f"Некорректный диапазон моментов: {chunk}")

            selected.update(range(start, end + 1))
            continue

        if not chunk.isdigit():
            raise ValueError(f"Некорректный номер момента: {chunk}")

        number = int(chunk)
        if number <= 0:
            raise ValueError("Номера моментов должны быть положительными.")
        selected.add(number)

    if not selected:
        raise ValueError("Не выбраны моменты для анализа.")

    return selected
