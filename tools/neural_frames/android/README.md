# Mask Lab

Отдельное тестовое приложение для Android 9+ ARM64. Работает на CPU в двух потоках без сети. Обе модели входят в APK. При первом запуске каждой модели приложение копирует её файлы в закрытый каталог для ONNX Runtime. На APK и рабочие файлы моделей нужно в сумме около 1,1 ГБ, при установке оставьте дополнительно место под временные файлы.

## Сравнение на телефоне

1. Оставьте точку на чашке из примера или откройте фотографию и коснитесь объекта. Длинная сторона фото ограничена 1600 пикселями.
2. Нажмите «Сравнить маски». Дождитесь обеих моделей, оставив приложение открытым. Кнопки с названиями моделей переключают результат на одном кадре. До сравнения можно запустить любую модель отдельно.
3. «Только маска» переключает вид между маской, фотографией и наложением. «Сохранить PNG» записывает чёрно-белую маску выбранной модели. «Поделиться замерами» открывает системное меню с текстом без фото.
4. Для проверки скорости декодера коснитесь другой точки того же изображения и нажмите «SAM3». При наличии кеша выполняется только декодирование. Сравнение двух моделей всегда включает работу энкодера.

Время в миллисекундах относится к вызовам ONNX Runtime. Распаковка, создание сессии, подготовка кадра, отрисовка и сохранение в него не входят. Пик RSS относится ко всему процессу с момента запуска. Процент рядом с классом YOLO показывает уверенность классификатора. Доля маски показывает площадь объекта на кадре. Оба показателя не измеряют точность контура.

## Сборка

Из корня репозитория с JDK 17, Android SDK 35, Python 3.11 и curl. Задайте ANDROID_HOME. Для APK не нужны NDK и библиотеки RealSense.

```sh
python3.11 -m venv "$HOME/.cache/pocket-scanner/lab-env"
source "$HOME/.cache/pocket-scanner/lab-env/bin/activate"
python -m pip install torch==2.6.0 onnx==1.17.0 numpy==2.2.6 tokenizers==0.21.4
python -m tools.neural_frames.prepare sam3
python tools/neural_frames/android/export_world.py
cd tools/neural_frames/android
../../../android/gradlew assembleDebug
```

Установочный файл находится в build/outputs/apk/debug/PocketScannerLab-debug.apk. Тесты на подключённом устройстве запускаются задачей connectedDebugAndroidTest. При изменении весов обновите версию каталога в Segmenter.unpack. При изменении labels.txt заново экспортируйте YOLO и обновите число классов в интерфейсе.

## Модели и пример

- [SAM3 Tracker](https://huggingface.co/onnx-community/sam3-tracker-ONNX), энкодер Q4 1008 × 1008 и декодер FP32. Разбиение внимания описано в [утилите для ADB](../README.md). Положительная точка задаёт объект. Наилучшая из трёх масок определяется по оценке модели. Условия [SAM License](src/main/assets/SAM-LICENSE.txt).
- [YOLO-World-Seg M](https://github.com/AILab-CVC/YOLO-World/tree/4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b/configs/segmentation), экспериментальный экспорт [весов LVIS](https://huggingface.co/wondervictor/YOLO-World/blob/4340b03f4f59f46279a6581bbb818e0f77765d4d/yolo_world_seg_m_dual_vlpan_2e-4_80e_8gpus_allmodules_finetune_lvis-ca465825.pth) в ONNX FP32 с входом 576 × 576. Классы из [списка](labels.txt) кодируются при экспорте с помощью CLIP из того же чекпойнта. Из кандидатов с уверенностью от 0,1 выбирается наиболее уверенная маска, содержащая точку. Условия [GPL v3](src/main/assets/YOLO-LICENSE.txt). Экспортёр и список классов также входят в APK.
- [ONNX Runtime 1.23.2](https://github.com/microsoft/onnxruntime/tree/v1.23.2) под лицензией [MIT](src/main/assets/ORT-LICENSE.txt).
- [Фотография чашки](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) из scikit-image, Rachel Michetti, Pikolo Espresso Bar, CC0.

Сравниваются только маски одного изображения. Приложение не захватывает поток RealSense и не перестраивает меш.
