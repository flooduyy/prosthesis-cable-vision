#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Daniil Rudnev
# SPDX-License-Identifier: GPL-2.0-only
"""Захват стереопары с ZED 2i и сохранение в data/captured/.

ZED 2i выдаёт side-by-side кадр (оба объектива в одном изображении).
Программа делит его пополам и сохраняет левую и правую части отдельно.

Управление:
  при запуске ввести номер первого момента
  ПРОБЕЛ — сохранить следующий момент
  q      — выйти
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("Установите OpenCV: pip install opencv-python")

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "captured"
WINDOW_NAME = "ZED 2i - Left | Right"


def split_sbs(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mid = frame.shape[1] // 2
    return frame[:, :mid], frame[:, mid:]


def capture_moment(left_frame: np.ndarray, right_frame: np.ndarray, moment: int) -> None:
    left_path = DATA_DIR / f"moment{moment}_left.jpg"
    right_path = DATA_DIR / f"moment{moment}_right.jpg"
    if left_path.exists() or right_path.exists():
        raise RuntimeError(f"Момент {moment} уже существует в {DATA_DIR}. Выберите другой номер.")

    left_ok = cv2.imwrite(str(left_path), np.ascontiguousarray(left_frame))
    right_ok = cv2.imwrite(str(right_path), np.ascontiguousarray(right_frame))
    if not left_ok or not right_ok:
        raise RuntimeError(f"Не удалось сохранить файлы в {DATA_DIR}")

    print(f"  Момент {moment} сохранён -> {left_path.name}  |  {right_path.name}")


def prompt_start_moment(default: int = 1) -> int:
    while True:
        value = input(f"С какого момента начать [{default}]: ").strip()
        if not value:
            return default

        try:
            moment = int(value)
        except ValueError:
            print("Введите целое положительное число.")
            continue

        if moment > 0:
            return moment

        print("Номер момента должен быть больше нуля.")


def read_key(delay_ms: int = 20) -> int:
    """Возвращает полный код клавиши без потери старших байтов."""
    if hasattr(cv2, "waitKeyEx"):
        return cv2.waitKeyEx(delay_ms)
    return cv2.waitKey(delay_ms)


def is_quit_key(key: int) -> bool:
    if key < 0:
        return False

    low_byte = key & 0xFF
    return key in {27, ord("q"), ord("Q"), ord("й"), ord("Й")} or low_byte in {
        27,
        ord("q"),
        ord("Q"),
    }


def is_save_key(key: int) -> bool:
    return key == 32 or (key >= 0 and (key & 0xFF) == 32)


def window_was_closed(window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) == 0
    except cv2.error:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Захват стереопары с ZED 2i.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Индекс камеры (по умолчанию 0).")
    parser.add_argument("--start-moment", type=int,
                        help="Номер первого сохраняемого момента.")
    parser.add_argument("--debug-keys", action="store_true",
                        help="Печатать коды нажатых клавиш для отладки.")
    args = parser.parse_args()

    if args.start_moment is not None and args.start_moment <= 0:
        parser.error("--start-moment должен быть больше нуля.")
    if not cv2.currentUIFramework():
        sys.exit("Для захвата нужно окружение с opencv-python. См. раздел Capture в README.")
    next_moment = args.start_moment if args.start_moment is not None else prompt_start_moment()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        sys.exit(f"Не удалось открыть камеру {args.camera}.")

    saved_count = 0

    print(f"ZED 2i подключена (камера {args.camera}).")
    print(f"  Первый сохраняемый момент: {next_moment}")
    print("  ПРОБЕЛ — сохранить следующий момент")
    print("  q      — выйти\n")

    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Потеряли кадр с камеры.")
                break
            if frame.shape[:2] != (720, 2560):
                sys.exit("Нужен side-by-side кадр 2560 × 720 для калибровки HD.")

            left_frame, right_frame = split_sbs(frame)
            left_view = left_frame.copy()
            right_view = right_frame.copy()

            cv2.putText(left_view, f"Next: moment {next_moment}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(right_view, f"Saved: {saved_count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 80), 2)

            preview = np.hstack([left_view, right_view])
            cv2.putText(preview, "SPACE = save moment   q / ESC = quit",
                        (10, preview.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow(WINDOW_NAME, preview)

            if window_was_closed(WINDOW_NAME):
                break

            key = read_key()
            if args.debug_keys and key >= 0:
                print(f"key={key} low_byte={key & 0xFF}")

            if is_quit_key(key):
                break
            if is_save_key(key):
                capture_moment(left_frame, right_frame, next_moment)
                saved_count += 1
                next_moment += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nСохранено {saved_count} момент(ов) в {DATA_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
