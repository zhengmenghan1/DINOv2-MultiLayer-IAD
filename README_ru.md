# DINOv2-MultiLayer-IAD: обнаружение и локализация промышленных аномалий без учителя с замороженными многослойными признаками DINOv2 и банком памяти

[English](README.md) | [简体中文](README_zh.md) | **Русский**

Фреймворк для обнаружения промышленных дефектов без учителя и попиксельной локализации на основе многослойных признаков патчей замороженной предварительно обученной **DINOv2** и банка памяти нормальных образцов. Проект рассчитан на 30-категорийный бенчмарк **Omni-AD (CVPR 2026)** и сочетает точность локализации, низкую задержку вывода и строгое соблюдение ограничений обучения без учителя.

> **Данные:** репозиторий содержит только исходный код алгоритмов и конфигурации. Обучающих и тестовых изображений, эталонных попиксельных масок (GT masks) и закрытых внешних данных здесь нет. Получайте набор данных самостоятельно в соответствии с его официальными условиями.

---

## Демонстрация

<p align="center"><img src="assets/promo.gif" alt="Демонстрация DINOv2-MultiLayer-IAD" width="100%" /></p>

## Основные возможности

- **Строгое обучение без учителя и замороженный вывод:** для построения банка используются только нормальные образцы (`train/good`), параметры backbone не обновляются. Вывод выполняется в режимах `eval()` и `inference_mode()` с банком памяти только для чтения; адаптации во время тестирования нет (см. [COMPLIANCE.md](COMPLIANCE.md)).
- **Объединение признаков нескольких слоёв DINOv2:** замороженные backbone с Register (`vit_small_patch14_reg4_dinov2.lvd142m` / `vit_base_patch14_reg4_dinov2.lvd142m`), блоки Transformer `[2, 5, 8, 11]`, нормализация L2 каждого слоя и конкатенация признаков.
- **Раздельная постобработка изображения и пикселей:** выборочное повышение резкости «центр–окружение» или апсемплинг с сохранением пиков; стратегии агрегации оценок изображения `max` / `mean` / `top1%` / `q99.9`; бинаризация по порогу, морфологическая фильтрация и экспорт контуров в координатах исходного изображения. Для изображений без дефектов выводится `[]`.
- **Трёхэтапный асинхронный конвейер:** многопоточное декодирование и изменение размера на CPU ∥ проход FP16 и поиск ближайших соседей на GPU ∥ извлечение полигонов и сериализация в фоновом потоке.
- Потоковая оценка изображений высокого разрешения без переполнения памяти: AUROC / AP / F1 на уровне пикселей и AUPRO на основе гистограмм.

## Структура проекта

```text
configs/                  Конфигурации категорий и проекта
src/models/featbank/      Извлечение признаков DINOv2 и PatchBank
src/datasets/             Загрузчики Omni-AD
src/metrics/              Метрики изображений и пикселей
src/platform/             Формирование результатов и журналы
src/postprocess.py        Преобразование карт аномалий в контуры
src/compliance.py         Проверки замороженного вывода и банка только для чтения
tools/run_inference.py    Запуск вывода
train.py                  Построение банка памяти
start.sh                  Запуск вывода в контейнере
README.md                 Документация на английском
README_zh.md              Документация на упрощённом китайском
README_ru.md              Документация на русском
requirements.txt          Зависимости Python
```

## Установка

Рекомендуется Python 3.10 и CUDA (PyTorch 2.1.2 / CUDA 11.8 или совместимые версии):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Подготовка весов

`timm` автоматически загружает с Hugging Face backbone `vit_small_patch14_reg4_dinov2.lvd142m` (~84 МБ) и `vit_base_patch14_reg4_dinov2.lvd142m` (~330 МБ). Для зеркала можно задать `HF_ENDPOINT=https://hf-mirror.com`; автономный режим настраивается переменными `HF_HUB_OFFLINE=1` и `HF_HUB_CACHE=/path/to/hf_cache`.

Банк для 30 категорий можно получить из архива `omniad_30cls_banks_v1.zip` на странице [Releases](https://github.com/zhengmenghan1/DINOv2-MultiLayer-IAD/releases) (файл `output.bin`, около 1 ГБ, содержит только матрицы признаков `.pt` и `index.json`, без изображений) или построить по нормальным изображениям:

```bash
mkdir -p models/banks
unzip omniad_30cls_banks_v1.zip -d models/banks/
```

## Структура данных

Каталог `data/` исключён через `.gitignore`:

```text
data/omni-ad-30/<category_name>/
├── train/good/             # Только нормальные обучающие изображения
├── test/good/              # Нормальные тестовые изображения
├── test/<defect_type>/     # Тестовые изображения с дефектами
└── ground_truth/<defect_type>/  # Бинарные маски для оценки dev-набора
```

## Быстрый запуск

Убедитесь, что соответствующий банк `.pt` находится в `models/banks/`:

```bash
HF_HUB_OFFLINE=0 python tools/run_inference.py \
  --input-dir ./data/omni-ad-30/lunch_box_lid/test \
  --output-dir ./outputs/preds \
  --banks ./models/banks \
  --config ./configs/per_class.yaml \
  --class-name lunch_box_lid
```

PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "0"
python tools/run_inference.py `
  --input-dir .\data\omni-ad-30\lunch_box_lid\test `
  --output-dir .\outputs\preds `
  --banks .\models\banks `
  --config .\configs\per_class.yaml `
  --class-name lunch_box_lid
```

Результаты: `<image_name>.json` с контурами (или `[]` без дефектов), `reasoning.log`, `error_report.txt`, `pred.json` и карты `pred_maps/test/*.npy` (последние можно отключить через `--no-pred`).

Переменные вывода: `OMNIAD_PIPE=0` отключает конвейер; `OMNIAD_WORKERS=4` задаёт 1–4 потока подготовки изображений; `OMNIAD_NPY512=0` сохраняет карты в исходном разрешении; `OMNIAD_FORCE_FP32=1` и `OMNIAD_FORCE_CPU=1` включают FP32 и CPU соответственно.

## Запуск в Docker

```bash
# Построение банка: вход только для чтения, выход доступен для записи
docker run --rm --network none --gpus all \
  -v /absolute/train_input:/input:ro \
  -v /absolute/train_output:/output \
  --entrypoint /bin/bash <your-docker-image>:<tag> \
  -c 'cd /root && python train.py'

# Вывод; /input должен быть доступен для записи результатов в /input/pred
docker run --rm --network none --gpus all \
  -v /absolute/infer_input:/input \
  -v /absolute/infer_output:/output \
  --entrypoint /bin/bash <your-docker-image>:<tag> \
  -c 'cd /home/apps/ats-reasoning-tool && sh start.sh /input/ /output/'
```

## Примечания

- `train.py` — платформенная точка входа контейнера: по умолчанию читает `/input` и пишет `/output`. Для локального построения банка настройте `TOOL_DIR` / `OUT` или используйте `ViTFeatureExtractor` и `PatchBank` из `src/models/featbank/vit.py`.
- Пороги и параметры постобработки в `configs/per_class.yaml` откалиброваны на наборе разработки. При переносе на другие производственные данные рекомендуется повторная калибровка на соответствующей валидационной выборке.
