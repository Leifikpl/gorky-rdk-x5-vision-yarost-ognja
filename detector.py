"""
Детектор объектов YOLOv8 на BPU RDK X5.

Модуль самодостаточный: нужны только numpy и cv2 (плюс системный рантайм
hbm_runtime, который уже есть в образе RDK X5).

Модель: models/best_v13_int16_640x640_nv12.bin (YOLOv8n, 12 классов, int16)
  вход  : NV12, 640x640 (packed uint8, H*W*3/2 байт)
  выходы: 6 float32 NHWC тензоров — cls (1,H/s,W/s,N) и box (1,H/s,W/s,64)
          для strides 8/16/32, где 64 = 4 стороны * 16 DFL-бинов.

Можно передать .onnx — тогда сеть считается на CPU через onnxruntime,
без BPU (медленнее, но не требует конвертации в .bin).

Проверка модели без камер:
    python3 detector.py --model models/best_v13_int16_640x640_nv12.bin \
                        --image test.jpg --save out.jpg
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------- настройки

CLASS_NAMES = [
    'blue_ball', 'red_ball', 'white_ball',
    'clamp_blue', 'clamp_red',
    'white_plate', 'yellow_plate',
    # новые классы добавляются в конец, чтобы старая разметка осталась валидной
    'red_waypoint', 'blue_waypoint', 'car', 'fire', 'house',
]

SCORE_THRES = 0.50      # порог уверенности
NMS_THRES = 0.70        # порог IoU для NMS (значение по умолчанию для X5)
REG_BINS = 16           # число DFL-бинов
STRIDES = (8, 16, 32)   # strides голов модели
PAD_VALUE = 127         # цвет letterbox-полей (как в эталонном препроцессинге)

# Адаптивное осветление тёмных кадров: модель училась на нормально освещённых
# сценах, поэтому ночью/в тени её надо «подтянуть» к привычной яркости.
EXPOSURE_TARGET = 120.0   # средняя яркость, к которой тянем тёмный кадр
EXPOSURE_MIN_MEAN = 80.0  # ниже этой яркости включаем осветление
EXPOSURE_MAX_GAMMA = 2.8  # ограничение, чтобы не вытянуть шум из темноты

# Цвета рамок по классам (BGR)
COLORS = [
    (255, 128, 0), (0, 0, 255), (255, 255, 255), (255, 0, 0),
    (0, 0, 200), (200, 200, 200), (0, 220, 255),
    (0, 80, 255), (255, 160, 0), (50, 200, 50), (0, 128, 255), (180, 105, 255),
]


# ------------------------------------------------------------ ONNX-рантайм

class OnnxModel:
    """Та же сеть на CPU через onnxruntime — когда .bin собрать нечем.

    Интерфейс совпадает с BpuModel: input_shape, output_shapes, run().
    Медленнее BPU, но работает на любой плате без конвертации.
    """

    def __init__(self, model_path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError('Модель не найдена: %s' % model_path)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                'Для запуска .onnx нужен onnxruntime: '
                'pip3 install --user onnxruntime'
            ) from exc

        self.path = model_path
        self.backend = 'onnx'
        self.model_name = os.path.basename(model_path)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, os.cpu_count() or 1)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            model_path, sess_options=opts, providers=['CPUExecutionProvider'])

        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = tuple(inp.shape)
        outs = self.sess.get_outputs()
        self.output_names = [o.name for o in outs]
        self.output_shapes = {o.name: tuple(o.shape) for o in outs}

    def run(self, x):
        """x — float32 NCHW (1, 3, H, W) в диапазоне 0..1."""
        outs = self.sess.run(None, {self.input_name: x})
        return {name: np.asarray(v) for name, v in zip(self.output_names, outs)}


# ------------------------------------------------------------ BPU-рантайм

class BpuModel:
    """Тонкая обёртка над системным рантаймом: hbm_runtime или pyeasy_dnn."""

    def __init__(self, model_path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError('Модель не найдена: %s' % model_path)
        self.path = model_path
        self.backend = None
        self.model_name = None
        self.input_name = None
        self.input_shape = None
        self.output_names = []
        self.output_shapes = {}
        self._load()

    def _load(self):
        # Основной путь для свежих образов RDK X5 (OE 1.2.x).
        try:
            import hbm_runtime
        except ImportError:
            hbm_runtime = None

        if hbm_runtime is not None and hasattr(hbm_runtime, 'HB_HBMRuntime'):
            self._rt = hbm_runtime.HB_HBMRuntime(self.path)
            self.backend = 'hbm_runtime'
            names = tuple(getattr(self._rt, 'model_names', ()) or ())
            if not names:
                raise RuntimeError('hbm_runtime не сообщил model_names')
            self.model_name = names[0]
            self.input_name = self._field('input_names')[0]
            self.input_shape = tuple(self._field('input_shapes')[self.input_name])
            self.output_names = list(self._field('output_names'))
            shapes = self._field('output_shapes')
            self.output_shapes = {n: tuple(shapes[n]) for n in self.output_names}
            return

        # Резервный путь для старых образов.
        try:
            from hobot_dnn import pyeasy_dnn as dnn
        except ImportError as exc:
            raise RuntimeError(
                'Не найден ни hbm_runtime, ни hobot_dnn.pyeasy_dnn. '
                'Проверьте, что запуск идёт на RDK X5 с системным Python.'
            ) from exc

        self._rt = dnn.load(self.path)[0]
        self.backend = 'pyeasy_dnn'
        self.model_name = 'model'
        inp = self._rt.inputs[0].properties
        self.input_shape = tuple(inp.shape)
        self.input_name = getattr(inp, 'name', 'input')
        self.output_names = []
        self.output_shapes = {}
        for i, out in enumerate(self._rt.outputs):
            name = getattr(out.properties, 'name', 'out%d' % i)
            self.output_names.append(name)
            self.output_shapes[name] = tuple(out.properties.shape)

    def _field(self, name):
        """Поле метаданных может быть общим или вложенным по имени модели."""
        value = getattr(self._rt, name, None)
        if isinstance(value, dict) and self.model_name in value:
            return value[self.model_name]
        return value

    def run(self, nv12):
        """Один инференс. nv12 — uint8 массив длиной H*W*3/2."""
        if self.backend == 'hbm_runtime':
            out = self._rt.run({self.model_name: {self.input_name: nv12}})
            if isinstance(out, dict) and self.model_name in out:
                out = out[self.model_name]
            return {str(k): np.asarray(v) for k, v in out.items()}

        outs = self._rt.forward(nv12)
        return {name: np.asarray(v) for name, v in zip(self.output_names, outs)}


# ---------------------------------------------------------------- детектор

class YoloDetector:
    """Препроцессинг -> BPU -> DFL-декод -> NMS -> координаты исходного кадра."""

    def __init__(self, model_path, class_names=None,
                 score_thres=SCORE_THRES, nms_thres=NMS_THRES,
                 reg_bins=REG_BINS, strides=STRIDES):
        self.class_names = list(class_names or CLASS_NAMES)
        self.score_thres = float(score_thres)
        self.nms_thres = float(nms_thres)
        self.reg_bins = int(reg_bins)
        self.strides = tuple(strides)

        self.model = OnnxModel(model_path) if model_path.lower().endswith('.onnx') \
            else BpuModel(model_path)

        # shape входа: (1, 3, H, W)
        shape = self.model.input_shape
        if len(shape) != 4:
            raise RuntimeError('Неожиданная форма входа: %r' % (shape,))
        self.input_h = int(shape[2])
        self.input_w = int(shape[3])

        self._bind_outputs()

    # -- привязка выходов по форме (имена компилятора не важны) -----------
    def _bind_outputs(self):
        n_cls = len(self.class_names)
        self.cls_out = {}
        self.box_out = {}
        self.nchw = False

        for name, shape in self.model.output_shapes.items():
            if len(shape) != 4:
                continue
            # NHWC: (1, h, w, c); NCHW: (1, c, h, w)
            if shape[3] in (n_cls, 4 * self.reg_bins):
                h, w, ch, layout = shape[1], shape[2], shape[3], 'NHWC'
            elif shape[1] in (n_cls, 4 * self.reg_bins):
                h, w, ch, layout = shape[2], shape[3], shape[1], 'NCHW'
            else:
                continue

            stride = self.input_h // h
            if stride not in self.strides:
                continue
            if ch == n_cls:
                self.cls_out[stride] = name
            else:
                self.box_out[stride] = name
            if layout == 'NCHW':
                self.nchw = True

        missing = [s for s in self.strides
                   if s not in self.cls_out or s not in self.box_out]
        if missing:
            raise RuntimeError(
                'Не удалось сопоставить выходы модели для strides %s.\n'
                'Фактические выходы: %s\n'
                'Ожидалось на каждом stride: cls(...,%d) и box(...,%d)'
                % (missing, self.model.output_shapes, len(self.class_names),
                   4 * self.reg_bins))

    # -- препроцессинг ----------------------------------------------------
    def _preprocess(self, bgr):
        """Letterbox до размера модели. Возвращает кадр-полотно и поправки."""
        h, w = bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_h, self.input_w, 3), PAD_VALUE, np.uint8)
        left = (self.input_w - nw) // 2
        top = (self.input_h - nh) // 2
        canvas[top:top + nh, left:left + nw] = resized

        return canvas, scale, left, top

    def _model_input(self, canvas):
        """Полотно после letterbox -> вход модели.

        BPU ждёт NV12 (uint8), ONNX — RGB float32 NCHW в диапазоне 0..1.
        """
        if self.model.backend == 'onnx':
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            return np.transpose(rgb, (2, 0, 1))[None]
        return self._to_nv12(canvas)

    @staticmethod
    def _brighten(bgr):
        """Подтягивает слишком тёмный кадр к привычной модели яркости.

        Считаем среднюю яркость; если кадр темнее EXPOSURE_MIN_MEAN, подбираем
        гамму так, чтобы средняя стала EXPOSURE_TARGET. Нормальные кадры
        не трогаем вовсе, поэтому днём поведение не меняется.
        """
        mean = float(bgr.mean())
        if mean >= EXPOSURE_MIN_MEAN or mean < 5.0:
            return bgr

        gamma = math.log(EXPOSURE_TARGET / 255.0) / math.log(mean / 255.0)
        gamma = min(max(gamma, 1.0 / EXPOSURE_MAX_GAMMA), 1.0)

        table = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)],
                         dtype=np.uint8)
        return cv2.LUT(bgr, table)

    @staticmethod
    def _to_nv12(bgr):
        """BGR -> packed NV12 (Y-плоскость + чередующиеся UV)."""
        h, w = bgr.shape[:2]
        area = h * w
        yuv420p = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(area * 3 // 2)
        y = yuv420p[:area]
        uv_planar = yuv420p[area:].reshape(2, area // 4)
        uv_packed = uv_planar.transpose(1, 0).reshape(area // 2)
        nv12 = np.empty(area * 3 // 2, dtype=np.uint8)
        nv12[:area] = y
        nv12[area:] = uv_packed
        return nv12

    # -- декодирование ----------------------------------------------------
    def _decode(self, raw, scale, pad_x, pad_y, orig_w, orig_h):
        all_boxes, all_scores, all_ids = [], [], []

        for stride in self.strides:
            cls = raw[self.cls_out[stride]]
            box = raw[self.box_out[stride]]
            if self.nchw:
                cls = np.transpose(cls, (0, 2, 3, 1))
                box = np.transpose(box, (0, 2, 3, 1))
            cls = cls[0]
            box = box[0]
            gh, gw = cls.shape[0], cls.shape[1]

            # sigmoid применяем только к максимуму по классам
            logits_max = cls.max(axis=2)
            score = 1.0 / (1.0 + np.exp(-logits_max))
            mask = score > self.score_thres
            if not mask.any():
                continue

            ids = cls.argmax(axis=2)[mask]
            b = box[mask].reshape(-1, 4, self.reg_bins)
            b = b - b.max(axis=2, keepdims=True)
            np.exp(b, out=b)
            b /= b.sum(axis=2, keepdims=True)
            bins = np.arange(self.reg_bins, dtype=np.float32)
            offs = (b * bins).sum(axis=2)          # (k, 4) в единицах ячейки

            gy, gx = np.nonzero(mask)
            ax = (gx.astype(np.float32) + 0.5) * stride
            ay = (gy.astype(np.float32) + 0.5) * stride

            x1 = ax - offs[:, 0] * stride
            y1 = ay - offs[:, 1] * stride
            x2 = ax + offs[:, 2] * stride
            y2 = ay + offs[:, 3] * stride

            all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
            all_scores.append(score[mask])
            all_ids.append(ids)

        if not all_boxes:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)

        boxes = np.concatenate(all_boxes).astype(np.float32)
        scores = np.concatenate(all_scores).astype(np.float32)
        ids = np.concatenate(all_ids).astype(np.int64)

        keep = _nms_classwise(boxes, scores, ids, self.nms_thres)
        boxes, scores, ids = boxes[keep], scores[keep], ids[keep]

        # обратно из letterbox в координаты исходного кадра
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h - 1)
        return boxes, scores, ids

    # -- публичный интерфейс ---------------------------------------------
    def detect(self, bgr):
        """Возвращает список (x1, y1, x2, y2, score, class_id) в пикселях кадра."""
        if bgr is None or bgr.size == 0:
            return []
        if getattr(self, 'auto_exposure', True):
            bgr = self._brighten(bgr)
        h, w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = self._preprocess(bgr)
        raw = self.model.run(self._model_input(canvas))
        boxes, scores, ids = self._decode(raw, scale, pad_x, pad_y, w, h)
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                 float(s), int(c)) for b, s, c in zip(boxes, scores, ids)]

    def draw(self, frame, detections, sx=1.0, sy=None):
        """Рисует рамки и подписи прямо на кадре (in-place).

        sx, sy — коэффициенты пересчёта из координат кадра, на котором
        считалась детекция, в координаты отображаемого кадра.
        """
        if sy is None:
            sy = sx
        for x1, y1, x2, y2, score, cid in detections:
            x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
            color = COLORS[cid % len(COLORS)]
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            name = self.class_names[cid] if cid < len(self.class_names) else str(cid)
            label = '%s %.2f' % (name, score)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(int(y1) - 4, th + 4)
            cv2.rectangle(frame, (int(x1), ty - th - 4),
                          (int(x1) + tw + 4, ty + 2), color, -1)
            # тёмный текст на светлом фоне и наоборот
            b, g, r = color
            txt_color = (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255)
            cv2.putText(frame, label, (int(x1) + 2, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1, cv2.LINE_AA)


def _nms_classwise(boxes, scores, ids, thres):
    """NMS отдельно по каждому классу. Возвращает индексы оставшихся рамок."""
    keep = []
    for cid in np.unique(ids):
        idx = np.where(ids == cid)[0]
        order = idx[np.argsort(-scores[idx])]
        while order.size:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
            order = rest[iou <= thres]
    return np.array(sorted(keep), dtype=np.int64)


# ---------------------------------------------------------------- self-test

def _main():
    ap = argparse.ArgumentParser(description='Проверка детектора на одном изображении')
    ap.add_argument('--model', required=True, help='путь к .bin (BPU) или .onnx (CPU)')
    ap.add_argument('--image', required=True, help='путь к тестовому изображению')
    ap.add_argument('--save', default='detect_result.jpg')
    ap.add_argument('--score', type=float, default=SCORE_THRES)
    ap.add_argument('--nms', type=float, default=NMS_THRES)
    args = ap.parse_args()

    t0 = time.time()
    det = YoloDetector(args.model, score_thres=args.score, nms_thres=args.nms)
    print('Модель загружена за %.2f с' % (time.time() - t0))
    print('backend      :', det.model.backend)
    print('вход         :', det.model.input_shape)
    print('выходы       :', det.model.output_shapes)

    img = cv2.imread(args.image)
    if img is None:
        print('Не удалось прочитать', args.image)
        return 1

    t0 = time.time()
    dets = det.detect(img)
    dt = time.time() - t0
    print('Инференс: %.1f мс (%.1f FPS)' % (dt * 1000, 1.0 / dt if dt else 0))
    print('Найдено объектов:', len(dets))
    for x1, y1, x2, y2, s, c in dets:
        print('  %-12s %.3f  [%4.0f,%4.0f,%4.0f,%4.0f]'
              % (det.class_names[c], s, x1, y1, x2, y2))

    det.draw(img, dets)
    cv2.imwrite(args.save, img)
    print('Сохранено:', args.save)
    return 0


if __name__ == '__main__':
    sys.exit(_main())
