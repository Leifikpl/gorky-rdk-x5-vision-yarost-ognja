#!/usr/bin/env python3
"""Пример запуска детектора «Горький · RDK X5 Vision · Ярость Огня».

Одно изображение:
    python3 example.py --image photo.jpg --save result.jpg

USB-камера (окно с детекциями, выход — q или Esc):
    python3 example.py --camera 0

Модель выбирается автоматически:
  * на RDK X5 (есть hbm_runtime или pyeasy_dnn) —
    models/best_v13_int16_640x640_nv12.bin;
  * на обычном ПК — models/best_v13.onnx (нужен onnxruntime).
Явно задать файл можно через --model.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from detector import YoloDetector

HERE = os.path.dirname(os.path.abspath(__file__))
BIN_MODEL = os.path.join(HERE, "models", "best_v13_int16_640x640_nv12.bin")
ONNX_MODEL = os.path.join(HERE, "models", "best_v13.onnx")


def has_bpu_runtime():
    """Есть ли на машине системный рантайм BPU RDK X5."""
    try:
        import hbm_runtime  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        from hobot_dnn import pyeasy_dnn  # noqa: F401
        return True
    except ImportError:
        return False


def default_model():
    if os.path.isfile(BIN_MODEL) and has_bpu_runtime():
        return BIN_MODEL
    return ONNX_MODEL


def imread_unicode(path):
    """cv2.imread, который работает и с путями, содержащими кириллицу."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, image):
    """cv2.imwrite, который работает и с путями, содержащими кириллицу."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(path)
    return True


def open_camera(source, width, height, fps=30):
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Не удалось открыть камеру %r. Проверьте номер/путь "
            "(на Linux: ls /dev/v4l/by-id/) и что камера не занята." % (source,)
        )
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def run_image(det, args):
    frame = imread_unicode(args.image)
    if frame is None:
        print("Не удалось прочитать изображение:", args.image, file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    dets = det.detect(frame)
    dt = time.perf_counter() - t0

    print("Инференс: %.1f мс (%.1f FPS)" % (dt * 1000.0, 1.0 / dt if dt else 0.0))
    print("Найдено объектов:", len(dets))
    for x1, y1, x2, y2, score, cid in sorted(dets, key=lambda d: -d[4]):
        print("  %-13s %.3f  [%4d, %4d, %4d, %4d]"
              % (det.class_names[cid], score,
                 round(x1), round(y1), round(x2), round(y2)))

    det.draw(frame, dets)
    out = args.save or "result.jpg"
    if not imwrite_unicode(out, frame):
        print("Не удалось сохранить результат:", out, file=sys.stderr)
        return 1
    print("Сохранено:", out)
    return 0


def run_camera(det, args):
    try:
        cap = open_camera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print("Ошибка:", exc, file=sys.stderr)
        return 1

    win = "Gorky RDK X5 Vision | press Q to quit"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 540)

    fps_val = 0.0
    t_prev = time.perf_counter()
    n = 0
    print("Камера: %s (%dx%d). Выход — q / Esc."
          % (args.camera, args.width, args.height))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Кадр не получен — камера отключилась?", file=sys.stderr)
                break

            dets = det.detect(frame)
            det.draw(frame, dets)

            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                cur = 1.0 / dt
                fps_val = cur if fps_val == 0 else 0.9 * fps_val + 0.1 * cur
            cv2.putText(frame, "DET %.1f FPS" % fps_val, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            n += 1
            if not args.no_show:
                cv2.imshow(win, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            if args.frames and n >= args.frames:
                break
    except KeyboardInterrupt:
        print("\nОстановка...")
    finally:
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print("Кадров: %d, последний DET FPS: %.1f" % (n, fps_val))
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Пример запуска детектора «Горький · RDK X5 Vision · Ярость Огня»")
    ap.add_argument("--model", default=None,
                    help=".bin для BPU RDK X5 или .onnx для CPU "
                         "(по умолчанию выбирается автоматически)")
    ap.add_argument("--image", default=None,
                    help="изображение для проверки; если не задано — работа с камерой")
    ap.add_argument("--save", default=None,
                    help="куда сохранить размеченное изображение (по умолчанию result.jpg)")
    ap.add_argument("--camera", default="0",
                    help="номер или путь USB-камеры (по умолчанию 0)")
    ap.add_argument("--width", type=int, default=1280,
                    help="ширина кадра камеры (по умолчанию 1280)")
    ap.add_argument("--height", type=int, default=720,
                    help="высота кадра камеры (по умолчанию 720)")
    ap.add_argument("--score", type=float, default=0.45,
                    help="порог уверенности (по умолчанию 0.45)")
    ap.add_argument("--nms", type=float, default=0.70,
                    help="порог IoU для NMS (по умолчанию 0.70)")
    ap.add_argument("--frames", type=int, default=0,
                    help="остановиться после N кадров камеры (0 — без ограничения)")
    ap.add_argument("--no-show", action="store_true",
                    help="не открывать окно (полезно без монитора)")
    args = ap.parse_args()

    model_path = args.model or default_model()
    if not os.path.isfile(model_path):
        print("Модель не найдена: %s" % model_path, file=sys.stderr)
        return 2

    print("Модель: %s" % model_path)
    try:
        det = YoloDetector(model_path, score_thres=args.score, nms_thres=args.nms)
    except Exception as exc:
        print("Не удалось загрузить модель: %s" % exc, file=sys.stderr)
        return 2
    print("Бэкенд: %s | вход: %s" % (det.model.backend, det.model.input_shape))

    if args.image:
        return run_image(det, args)
    return run_camera(det, args)


if __name__ == "__main__":
    sys.exit(main())
