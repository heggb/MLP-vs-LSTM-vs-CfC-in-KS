# Сравнение MLP, LSTM и CfC в задачах восстановления состояния и прогноза системы Куромото–Сивашинского

## 1. Описание работы

В проекте исследуется задача восстановления состояния и краткосрочного прогноза пространственно-распределённого процесса по ограниченному числу шумных измерений. В качестве модельного объекта используется система Куромото–Сивашинского, которая рассматривается как каноническая редуцированная модель сложной распределённой динамики.

После пространственной дискретизации состояние системы в момент времени представляется вектором значений поля на сетке. Полное состояние напрямую не наблюдается. Вместо этого доступны только измерения в нескольких пространственных точках, дополнительно искажённые шумом.

В работе рассматриваются две основные задачи:

- **Восстановление состояния (reconstruction)** — по разреженным и шумным наблюдениям восстановить полное текущее состояние системы.
- **Краткосрочный прогноз (forecasting)** — по окну наблюдений предсказать состояние системы на фиксированном горизонте.

В проекте сравниваются три архитектуры:

- **MLP** — статическая полносвязная модель без явной памяти.
- **LSTM** — рекуррентная модель с дискретной памятью.
- **CfC** — liquid-type continuous-time архитектура.

Основной акцент сделан на честном сравнении архитектур при одинаковом протоколе обучения и сопоставимом числе параметров.

---

## 2. Цель проекта

Цель проекта — исследовать, как архитектуры разных типов ведут себя в задаче восстановления и предсказания частично наблюдаемого распределённого процесса.

Отдельно анализируется влияние:

- числа датчиков,
- уровня измерительного шума,
- шага наблюдений,
- а также вычислительной цены модели.

Дополнительно подготовлен отдельный pilot-проект для теста с нерегулярными по времени измерениями.

---

## 3. Основные экспериментальные постановки

### 3.1 Основной regular-time benchmark

Основной проект использует регулярную временную сетку и включает:

- `reconstruction` baseline,
- `forecasting` baseline,
- `sensor sweep`,
- `noise sweep`,
- `temporal resolution sweep`,
- сравнение по `params` и `latency`.

В основном сравнении используются конфигурации:

- `mlp_large`
- `lstm_large`
- `cfc_matched`

Эти конфигурации выбраны так, чтобы сравнение было максимально честным по числу параметров.


## 4. Структура проекта

Типовая структура основного проекта:

```text
AIT/
├─ configs/
│  ├─ data/
│  ├─ experiment/
│  ├─ model/
│  └─ regime/
├─ outputs/
│  ├─ checkpoints/
│  ├─ datasets/
│  ├─ metrics/
│  ├─ plots/
│  └─ tables/
├─ src/
│  ├─ datasets/
│  ├─ experiments/
│  ├─ ks/
│  ├─ models/
│  └─ observations/
├─ run_main_test.ps1
└─ ...
```

## 5. Ключевые каталоги

### `configs/`
Содержит YAML-конфиги для:

- параметров данных,
- параметров экспериментов,
- конфигураций архитектур,
- режимов работы с шумом.

### `outputs/datasets/`
Содержит кэшированные датасеты. Они строятся по конфигурации задачи, а не по архитектуре модели.

### `outputs/checkpoints/`
Содержит сохранённые веса обученных моделей.

### `outputs/metrics/`
Содержит json-файлы с результатами отдельных запусков.

### `outputs/tables/`
Содержит собранные таблицы результатов:

- `all_results.csv`
- `aggregate_results.csv`

### `outputs/plots/`
Содержит итоговые графики.

---

## 6. Логика pipeline

### 6.1 Подготовка датасетов

Сначала строятся траектории численного решения системы Куромото–Сивашинского. Затем из них формируются наблюдения:

- по ограниченному числу датчиков,
- с добавлением шума,
- с заданной структурой временного окна.

Если включено кэширование, подготовленный датасет сохраняется в `outputs/datasets/`.

### 6.2 Обучение моделей

После подготовки датасета выполняется запуск baseline-эксперимента для выбранной архитектуры. Если используется `--use-dataset-cache`, модель обучается на уже подготовленном кэше.

### 6.3 Сбор результатов

После завершения запусков метрики собираются в общие таблицы.

### 6.4 Построение графиков

По итоговым таблицам строятся графики сравнения моделей. В русифицированной версии проекта подписи графиков переведены на русский язык.

---

## 7. Как пользоваться основным проектом

Все команды ниже предполагают запуск из корня проекта.

### 7.1 Полный запуск основного regular-time benchmark

```powershell
.\run_main_test.ps1 -Extended
```

Этот запуск:

- готовит датасеты,
- обучает модели,
- собирает таблицы,
- строит графики.

### 7.2 Только пересобрать таблицы и графики

```powershell
.\run_main_test.ps1 -SkipPrepare -SkipTraining
```

### 7.3 Только перерисовать графики

```powershell
.\run_main_test.ps1 -SkipPrepare -SkipTraining -SkipCollect
```

### 7.4 Ручной сбор таблиц

```powershell
python -m src.experiments.collect_results
```

---

## 9. Примеры ручного запуска baseline-экспериментов

### 9.1 Reconstruction, regular-time

```powershell
python -m src.experiments.run_baseline --config configs/experiment/lstm_reconstruction_large.yaml --override-seed 1 --num-trajectories 64 --n-steps 200 --transient-steps 2000 --use-dataset-cache
```

### 9.2 Forecasting, regular-time

```powershell
python -m src.experiments.run_baseline --config configs/experiment/lstm_forecasting_large.yaml --override-seed 1 --num-trajectories 64 --n-steps 200 --transient-steps 2000 --use-dataset-cache
```

При необходимости можно заменить `lstm_*` на `mlp_*` или `cfc_*`.

---

## 10. Построение графиков вручную

### 10.1 Основные результаты: reconstruction

```powershell
python -m src.experiments.plot_results --input outputs/tables/aggregate_results.csv --task reconstruction --regime-train-input noisy --regime-test-input noisy --n-sensors 32 --window 12 --noise-level 0.02 --dt-obs-stride 1 --normalization-enabled on --model-config-names mlp_large lstm_large cfc_matched
```

### 10.2 Основные результаты: forecasting

```powershell
python -m src.experiments.plot_results --input outputs/tables/aggregate_results.csv --task forecasting --regime-train-input noisy --regime-test-input noisy --n-sensors 32 --window 12 --horizon 50 --noise-level 0.05 --dt-obs-stride 1 --normalization-enabled on --model-config-names mlp_large lstm_large cfc_matched
```

### 10.3 Sensor sweep

```powershell
python -m src.experiments.plot_sensor_sweep --input outputs/tables/all_results.csv --task forecasting --noise-level 0.05 --window 12 --horizon 50 --dt-obs-stride 1 --regime-train-input noisy --regime-test-input noisy --model-config-names mlp_large lstm_large cfc_matched
```

### 10.4 Noise sweep

```powershell
python -m src.experiments.plot_noise_sweep --input outputs/tables/all_results.csv --task forecasting --sensors 32 --window 12 --horizon 50 --dt-obs-stride 1 --regime-train-input noisy --regime-test-input noisy --model-config-names mlp_large lstm_large cfc_matched
```

### 10.5 Temporal resolution sweep

```powershell
python -m src.experiments.plot_dtobs_sweep --input outputs/tables/all_results.csv --task forecasting --sensors 32 --window 12 --horizon 50 --noise-level 0.05 --regime-train-input noisy --regime-test-input noisy --model-config-names mlp_large lstm_large cfc_matched
```

---

## 11. Визуализация работы модели по checkpoint

В проекте предусмотрены скрипты для наглядного вывода работы модели по сохранённым checkpoint.

Они используются для построения:

- примеров восстановления состояния,
- примеров прогноза,
- графиков типа `ground truth / observations / prediction`.

Текущий примерный запуск:

```powershell
python -m src.experiments.make_prediction_example --metrics-json outputs/metrics/reconstruction__model=lstm__modelcfg=lstm_large__regime=noisy_noisy__sensors=32__window=12__dtobs=1__noise=0.02__norm=on__seed=1__traj=64__steps=200__transient=2000.json --selection median
```

Для forecasting аналогично используется metrics json соответствующего прогона.

Важно понимать, что стандартный example-график обычно показывает **один пространственный профиль**, а не всю поверхность во времени. Это сделано для удобства визуализации одного предсказания. При необходимости можно дополнительно строить heatmap-представление всей траектории предсказаний.

---

## 12. Что уже реализовано в проекте

В текущем состоянии проекта реализовано:

- кэширование датасетов,
- обучение и тестирование моделей,
- сбор индивидуальных и агрегированных метрик,
- построение основных графиков,
- сравнение моделей по качеству и вычислительной цене,
- визуализация отдельных примеров работы модели,
- отдельный pilot-проект для нерегулярного времени,
- русифицированные подписи графиков в regular-проекте.

---

## 13. Ограничения текущей реализации

### Основной regular-time проект

- Основная экспериментальная часть относится к регулярным по времени наблюдениям.
- Temporal resolution sweep исследует изменение шага наблюдений при регулярной структуре окна.

---

## 14. Практический смысл работы

Работу можно интерпретировать как исследование архитектур наблюдателя состояния и предиктора для частично наблюдаемого распределённого процесса.

Такая постановка полезна для:

- soft sensing,
- цифровых двойников,
- восстановления недоступного полного состояния по ограниченному числу датчиков,
- краткосрочного прогноза распределённых технологических процессов,
- задач мониторинга и потенциально последующего управления.

В прикладной интерпретации это может быть связано с модельными задачами динамики тонких жидких плёнок и аналогичными распределёнными процессами.

---

## 15. Что проверять при работе с проектом

Если что-то не запускается, в первую очередь нужно проверить:

1. Что команды выполняются из корня проекта.
2. Что используется правильный Python-окружение.
3. Что dataset cache ищется в `outputs/datasets/`, а не в `src/outputs/`.
4. Что в PowerShell-скриптах многострочные команды оформлены корректно.
5. Что `run_irregular_test.ps1` подготавливает датасеты по `task/seed`, а не по моделям.

---

## 16. Рекомендуемый сценарий использования

### Для регулярного benchmark

1. Подготовить и обучить модели через `run_main_test.ps1`.
2. Собрать таблицы результатов.
3. Построить основные графики.
4. Сгенерировать example-предсказания по checkpoint.

---

## 17. Краткий итог

Проект реализует методически аккуратное сравнение MLP, LSTM и CfC в задачах восстановления состояния и краткосрочного прогноза распределённого процесса по ограниченному числу шумных измерений.

Regular-time benchmark является основным результатом работы. 
