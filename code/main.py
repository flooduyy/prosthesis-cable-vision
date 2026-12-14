#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only
"""Точка входа в систему анализа положения троса тягового протеза.

Основная логика разнесена по модулям:
    analysis_runner.py  -- сценарии анализа и итоговые таблицы;
    processing.py       -- OpenCV-обработка, 3D-реконструкция и экспорт OBJ;
    app_config.py       -- пути, константы, параметры камеры и детектора.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis_runner import dispatch_command, print_error, run_default_analysis
from app_config import DEFAULT_CONFIG_PATH, DEFAULT_OUT_DIR


def main() -> int:
    try:
        if len(sys.argv) == 1:
            return run_default_analysis()
        parser = build_parser()
        args = parser.parse_args()
        return dispatch_command(args)
    except FileNotFoundError as exc:
        print_error(f"Файл не найден: {exc}")
        return 1
    except ValueError as exc:
        print_error(f"Ошибка конфигурации: {exc}")
        return 1
    except RuntimeError as exc:
        print_error(f"Ошибка выполнения: {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Анализ изменения длины троса по N моментам времени.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="команда")

    compare = subparsers.add_parser(
        "compare",
        help="Сравнить длину троса по моментам из папки.",
    )
    compare.add_argument("--data-dir", required=True, help="Папка с изображениями (moment1_left.jpg, ...).")
    compare.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Файл калибровки ZED в режиме HD. По умолчанию используется калибровка демо.",
    )
    compare.add_argument(
        "--moments",
        help="Какие моменты анализировать: например 1-3, 4-6 или 1,3,7. По умолчанию все.",
    )
    compare.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Папка для сохранения визуализации. По умолчанию artifacts/.",
    )
    compare.add_argument("--verbose", action="store_true", help="Показать подробный протокол по каждому моменту.")

    return parser


if __name__ == "__main__":
    raise SystemExit(main())
