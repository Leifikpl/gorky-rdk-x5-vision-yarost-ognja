# Горький · RDK X5 Vision · «Ярость Огня»

**Детекция объектов в реальном времени на RDK X5 для Лиги Технологий.**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![Board](https://img.shields.io/badge/Board-RDK%20X5-0E7C86)
![Model](https://img.shields.io/badge/Model-YOLOv8n-FF6F00)
![Classes](https://img.shields.io/badge/Classes-12-2E7D32)
![BPU](https://img.shields.io/badge/BPU-int16-6A1B9A)
![Season](https://img.shields.io/badge/Season-%D0%AF%D1%80%D0%BE%D1%81%D1%82%D1%8C%20%D0%9E%D0%B3%D0%BD%D1%8F-C62828)

Готовый детектор объектов для робота: **YOLOv8n**, **12 классов**, **640×640**.
В репозитории — модель для **BPU RDK X5** (int16), та же модель в **ONNX** для
проверки на обычном компьютере, веса для дообучения и пример запуска.

| | |
|---|---|
| **Команда** | «Горький» |
| **Соревнование** | Лига Технологий |
| **Сезон** | «Ярость Огня» |
| **Направление** | компьютерное зрение · детекция объектов на встраиваемой платформе |
| **Платформа** | Horizon Robotics **RDK X5** (BPU) |
| **Версия модели** | **v13** (20 декабря 2026) |

Репозиторий открыт для других команд: модель можно запустить как есть,
проверить на своих кадрах и дообучить под свою площадку.

## Содержимое репозитория

| Путь | Что это |
|---|---|
| [`models/best_v13_int16_640x640_nv12.bin`](models/best_v13_int16_640x640_nv12.bin) | готовая модель для BPU RDK X5: int16, вход NV12 640×640, 3,87 МБ |
| [`models/best_v13.onnx`](models/best_v13.onnx) | та же модель в ONNX (6 выходов) для запуска на CPU и проверки |
| [`models/best_v13.pt`](models/best_v13.pt) | веса Ultralytics YOLOv8 для дообучения (`last.pt`, 50-я эпоха) |
| [`detector.py`](detector.py) | самодостаточный детектор: препроцессинг, BPU/ONNX, DFL-декод, NMS, отрисовка |
| [`example.py`](example.py) | пример: одно изображение или USB-камера в реальном времени |
| [`docs/MODEL.md`](docs/MODEL.md) | карточка модели: метрики, история версий, обучение, экспорт и сборка `.bin` |
| [`requirements-pc.txt`](requirements-pc.txt) | зависимости для запуска `.onnx` на ПК |
| [`LICENSE`](LICENSE) | лицензия MIT для кода |

## Модель v13

- **Архитектура:** YOLOv8n (Ultralytics), три головы (stride 8/16/32), 12 классов.
- **Вход `.bin`:** NV12, 640×640, packed `uint8` (614 400 байт).
- **Вход `.onnx`:** RGB, `float32`, `1×3×640×640`, значения `0..1` (NCHW).
- **Выходы:** 6 тензоров — `cls` и `box` (DFL, 16 бинов) для каждого stride.
  В `.onnx` раскладка NCHW, в `.bin` — NHWC; детектор определяет её по форме.
- **Квантизация:** int16; калибровка — 60 изображений, letterbox с полями 127.
- **Скорость:** 33–46 мс на инференс на RDK X5 (≈22–30 FPS); в приложении
  с одной USB-камерой — около 30 FPS.
- **Порог уверенности:** 0.45, **NMS:** 0.70 (рекомендуемые значения).
- **Инвариантность к повороту:** обучена на четырёх ориентациях кадра
  (0°/90°/180°/270°), вращать кадр перед детекцией не нужно.

### Классы

Порядок фиксирован: новые классы можно добавлять только в конец списка.

| ID | Класс | Что это |
|---:|---|---|
| 0 | `blue_ball` | синий мяч |
| 1 | `red_ball` | красный мяч |
| 2 | `white_ball` | белый мяч |
| 3 | `clamp_blue` | синий зажим |
| 4 | `clamp_red` | красный зажим |
| 5 | `white_plate` | белая тарелка |
| 6 | `yellow_plate` | жёлтая тарелка |
| 7 | `red_waypoint` | красный путевой маяк |
| 8 | `blue_waypoint` | синий путевой маяк |
| 9 | `car` | машинка |
| 10 | `fire` | огонь |
| 11 | `house` | огнетушитель |

## Быстрый старт

### 1. На RDK X5 (BPU)

На плате отдельно ничего ставить не нужно: используются системные
`hbm_runtime` (или `hobot_dnn.pyeasy_dnn`), `cv2` и `numpy`.

```bash
git clone https://github.com/Leifikpl/gorky-rdk-x5-vision-yarost-ognja.git
cd gorky-rdk-x5-vision-yarost-ognja

# проверка на одном изображении
python3 detector.py \
  --model models/best_v13_int16_640x640_nv12.bin \
  --image test.jpg --save result.jpg --score 0.45

# USB-камера в реальном времени (q или Esc — выход)
DISPLAY=:0 python3 example.py --camera 0
```

В `example.py` модель выбирается автоматически: на плате с BPU-рантаймом
берётся `.bin`, на ПК — `.onnx`. Путь к камере можно задать явно:
`--camera /dev/video0` или `--camera /dev/v4l/by-id/...`. Если окно не нужно
(например, запуск без монитора), добавьте `--no-show --frames 300`.

### 2. На ПК или ноутбуке (ONNX, CPU)

```bash
python -m pip install -r requirements-pc.txt
python example.py --image test.jpg --save result.jpg
```

На ПК по умолчанию выбирается `models/best_v13.onnx`. Работает без платы,
но медленнее BPU: на CPU это ориентировочно 100–150 мс на кадр.

### 3. В своём коде

```python
import cv2
from detector import YoloDetector

det = YoloDetector("models/best_v13_int16_640x640_nv12.bin", score_thres=0.45)

frame = cv2.imread("test.jpg")
dets = det.detect(frame)   # [(x1, y1, x2, y2, score, class_id), ...]

for x1, y1, x2, y2, score, cid in dets:
    print(det.class_names[cid], round(score, 3),
          [round(v) for v in (x1, y1, x2, y2)])

det.draw(frame, dets)      # рамки и подписи прямо на кадре
cv2.imwrite("result.jpg", frame)
```

На ПК замените путь к модели на `models/best_v13.onnx`.

## Качество модели (v13)

Оценка на валидации, IoU 0.5, порог 0.50:

| Проверка | Precision | Recall |
|---|---:|---:|
| Старая валидация (456 кадров) | 0.984 | 0.962 |
| Новые кадры валидации (12) | **1.000** | **1.000** |
| Повороты 0°/90°/180°/270° (504 кадра) | 0.979–0.991 | 0.959–0.966 |

Живые проверки:

- стоящий синий маяк — **38/38** кадров дают только `blue_waypoint`,
  ложного `red_waypoint` нет;
- синий маяк в руке — 45 из 47 (2 сильно обрезанных кадра не видит);
- красный маяк — 4 из 6 (2 обрезанных);
- негативы «маяк без крышки» — 209 из 212 чистых (3 ложных срабатывания
  только там, где цветной кончик маяка виден у самой кромки кадра);
- жёлтая кофта — 0/10 ложных срабатываний.

Метрики получены на наших данных; на другой площадке освещение и фон могут
отличаться, поэтому модель стоит проверить на своих кадрах.

### Инвариантность к повороту

Модель обучалась на каждом кадре во всех четырёх ориентациях, поэтому
recall почти не зависит от поворота: 0.966 / 0.961 / 0.959 / 0.963 для
0°/90°/180°/270°. Камеру можно ставить как удобно — вращение кадра в
приложении не требуется (`RDK_ROT=0`).

## Как это работает

```text
BGR-кадр
  → авто-подсветка тёмных кадров (гамма, только если кадр слишком тёмный)
  → letterbox 640×640 (поля 127)
  → NV12 packed uint8                     [для .onnx — RGB float32 NCHW]
  → BPU RDK X5 (int16) / onnxruntime CPU
  → 6 выходов: cls + box (DFL, 16 бинов) для stride 8/16/32
  → DFL-декод → NMS по классам (IoU 0.70)
  → координаты в пикселях исходного кадра
```

- [`detector.py`](detector.py) — один модуль без `torch` и `ultralytics`:
  на плате нужны только системный BPU-рантайм, `cv2` и `numpy`.
- `YoloDetector.detect(frame)` возвращает список
  `(x1, y1, x2, y2, score, class_id)` в координатах исходного кадра.
- `YoloDetector.draw(frame, dets)` рисует рамки и подписи.
- Поддерживаются `.bin` (BPU) и `.onnx` (CPU) с одинаковым интерфейсом.
- **Почему int16, а не int8:** на ранней версии int8 терял классы
  (`car` 0.40 вместо 0.91, `house` 0.29, `fire` пропадал) и не давал
  прироста скорости; int16 сохранил качество при ~30 FPS.

## Ограничения

1. Кадры, где цветной кончик маяка виден у самой кромки кадра, иногда дают
   ложный `red_waypoint` / `blue_waypoint` (редко).
2. Маяк без крышки или со скрытой верхушкой может изредка сработать как
   `blue_waypoint` / `red_waypoint`.
3. Объекты на фото, показанном с экрана телефона: крупные контрастные
   объекты (например, зажимы) распознаются, мелкие и неконтрастные могут
   теряться.
4. Модель обучена на нашей площадке и освещении; для сильно других условий
   может понадобиться дообучение (веса — `models/best_v13.pt`).
5. `.bin` работает только на RDK X5 с системным BPU-рантаймом; `.onnx`
   предназначен для проверки на ПК и медленнее.
6. `example.py` рассчитан на USB-камеру через OpenCV. Для MIPI-камер нужен
   `libsrcampy` (в пример не входит).
7. Наш опыт: при питании платы от USB-порта компьютера работала только
   USB-камера — MIPI-камеры вырубали плату. Для MIPI используйте штатное
   питание.

## Документация

Подробности — в [`docs/MODEL.md`](docs/MODEL.md): паспорт модели, история
версий, состав датасета, команда дообучения, экспорт в ONNX и сборка `.bin`.

## Команда

**«Горький»** · Лига Технологий · сезон **«Ярость Огня»**.

Если используете модель или код — будет приятно, если укажете авторов и
поставите звезду репозиторию. Вопросы и улучшения — через Issues / Pull
Requests.

## Лицензия и благодарности

Код (`detector.py`, `example.py`) распространяется по лицензии **MIT** —
см. [`LICENSE`](LICENSE). Модель обучена с помощью
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), который
распространяется под AGPL-3.0; при распространении весов учитывайте условия
лицензии Ultralytics.

Спасибо Horizon Robotics за платформу RDK X5 и OpenExplorer.

---

<details>
<summary><b>English summary</b></summary>

Object detection on Horizon Robotics RDK X5 for the League of Technology,
season “Yarost Ognja”, by team Gorky. YOLOv8n, 12 classes, 640×640,
int16 BPU model (`.bin`, NV12) with ONNX and `.pt` weights included.
The model is rotation-invariant (trained on 0°/90°/180°/270°), runs at about
30 FPS on RDK X5. Quick check on a PC:

```bash
python -m pip install -r requirements-pc.txt
python example.py --image test.jpg --save result.jpg
```

</details>
