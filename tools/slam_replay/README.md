# Десктопный прогон SLAM

Python запускает RGB-D запись через тот же трекер Stella 0.7.0, который используется в Android. ORB, карта, проверки глубины и подача подсказки для релокализации используют общий C++ код. XFeat и LighterGlue запускаются в Python через ONNX Runtime на CPU с теми же моделями, что в приложении.

## Установка на macOS

Нужны Python 3.11, C++ toolchain и следующие пакеты Homebrew.

```sh
brew install cmake ninja opencv@4 libomp suite-sparse
python3.11 -m venv "$HOME/.cache/pocket-scanner/venv"
source "$HOME/.cache/pocket-scanner/venv/bin/activate"
python -m pip install -r tools/slam_replay/requirements.txt
python -m tools.slam_replay.build
```

Запускай команды из корня репозитория. Сборка загружает исходники и создаёт отдельный десктопный рантайм в `~/.cache/pocket-scanner/slam-replay`. Если уже есть установленная Stella 0.7.0 с FBoW, укажи её префикс через `python -m tools.slam_replay.build --stella-prefix /path/to/prefix`. Для Linux нужны C++ toolchain, CMake 3.22+, Ninja, Git, cURL, OpenCV 4, SuiteSparse и SQLite development headers.

## Воспроизвести A/B-тест

```sh
python -m tools.slam_replay --demo --output /tmp/pocket-slam-check
```

При первом запуске скачиваются запись TUM `freiburg1_xyz` (около 430 МБ) и словарь FBoW (около 43 МБ). Прогон проверяет ORB и ORB с нейросетевым восстановлением на чистой записи и с четырьмя одинаковыми искусственными перекрытиями. Кадры подаются по времени записи, около 10 кадров/с. [Записи TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

Существующую распакованную запись можно передать как каталог с `rgb.txt` и `depth.txt`. Для калибровки, отличной от TUM Freiburg 1, укажи YAML в формате Stella через `--config`. Окна перекрытий задаются в секундах от начала записи.

```sh
python -m tools.slam_replay /path/to/rgbd_sequence \
  --config /path/to/camera.yaml --occlusion 6:6.35 --occlusion 12:12.65 \
  --output /tmp/pocket-slam-rgbd
```

## Прогнать свой скан

```sh
python -m tools.slam_replay /path/to/scan.pscan --output /tmp/pocket-slam-scan
```

`.pscan` хранит ключевые кадры с RGB, глубиной и интринсиками. В нём отсутствуют время захвата и коэффициенты дисторсии. Поэтому прогон использует частоту из `--keyframe-fps` (по умолчанию 10) и нулевую дисторсию. Точную калибровку можно передать через `--config`. Позы пересчитываются по изображениям и глубине. Для проверки длительности потерь на исходном потоке используй полную запись RGB-D с таймстемпами.

`--mode orb` и `--mode neural` запускают один из режимов. `--vocab` принимает локальный `orb_vocab.fbow`. Для короткой проверки запуска есть `--unpaced`. Для сравнения восстановления оставляй обычный темп, поскольку интервал между попытками зависит от реального времени.

В новой директории `--output` появятся YAML каждого запуска, CSV с покадровыми состояниями, позами и статистикой матчинга, а также `summary.json` с числом потерянных кадров и длительностью восстановлений. Если у записи есть `groundtruth.txt`, отчёт включает ATE RMSE на общих отслеженных кадрах после жёсткого выравнивания без изменения масштаба.

## Сохранённые позы и повторные проходы

Если при подаче редких ключевых кадров трекинг теряется, можно [уточнить позы из самого архива](../scan_refine/README.md). Эта команда связывает повторные наблюдения, пересобирает сетку и сохраняет отдельный пакет для обучения сплатов.
