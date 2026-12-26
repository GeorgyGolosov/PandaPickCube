# Как повторить эксперименты

[К отчёту](README.md) · [Учебный проект](https://sourcecraft.dev/practicum/ap-physicalai-1) · Исходная версия `70ea0fe`

## Поиск параметров

| Параметр | Компонент RL-цикла и роль | Значение по умолчанию | Где найти и как изменить |
|---|---|---|---|
| `num_envs` | Среда. Число параллельных симуляций | 4096 на GPU, 64 на CPU/MPS в учебном скрипте | [device_utils.py](device_utils.py), функция `default_num_envs`. В [train.py](train.py) и Colab есть флаг `--num_envs 4096`. |
| `learning_rate` | Алгоритм PPO. Начальный шаг оптимизатора | 0.001, затем адаптивно | [config.py](config.py) получает конфигурацию из Playground. После `build_runner_cfg(...)` в скрипте обучения можно задать `cfg_dict["algorithm"]["learning_rate"] = 0.0003`. В пяти опытах шаг оставлен исходным. |
| `max_iters` | Алгоритм PPO. Число итераций обучения | 1001 | Аргумент `--max_iters 500` в [train.py](train.py) или [train_exp.py](train_exp.py). |
| `gripper_box` | Среда. Вес поощрения за близость захвата к кубу | 4.0 | В Playground, файл `pick.py`, раздел `reward_config.scales`. До `registry.load(...)` можно задать `env_cfg.reward_config.scales.gripper_box = 8.0` или передать `--reward_scale gripper_box=8.0` в Colab. В пяти опытах вес оставлен исходным. |

Все эксперименты используют одну архитектуру политики и критика. Обе сети имеют скрытые слои 512, 256, 128 с ELU. В [конфигурации baseline](results/baseline/config.json) указаны seed 1, 40 шагов на среду за итерацию, 4 эпохи, 8 мини-батчей, γ = 0.97, λ = 0.95, clip = 0.2 и коэффициент энтропии 0.01. Веса среды записаны в начале каждого `train.log`, отдельно от конфигурации PPO.

## Обучение

Обучение проходило в Google Colab на Tesla T4 с 4096 средами и бэкендом MJX/JAX. Эпизод длится до 150 шагов. [train_exp.py](train_exp.py) извлечён из общей ячейки четырёх ноутбуков модифицированных запусков. В нём объединены конфигурация и обучение, добавлены аргументы для весов и возобновления. Команда для baseline воспроизводит настройки из его лога этим же скриптом.

В новой сессии Colab с GPU загрузите `train_exp.py` и [requirements-colab.txt](requirements-colab.txt) в `/content`. В первой ячейке выполните

```python
%pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt jax-cuda12-plugin jax-cuda12-pjrt
%pip install -q -r /content/requirements-colab.txt
```

Во второй ячейке оставьте команду нужного запуска. Если используете Google Диск, перейдите в каталог для сохранения результатов после его подключения. При возобновлении нужен тот же каталог и те же параметры.

```bash
%%bash
set -eo pipefail
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
python /content/train_exp.py --exp_name baseline --max_iters 1001 --auto_resume 2>&1 | tee -a train_baseline.log
python /content/train_exp.py --exp_name max_iters_500 --max_iters 500 --auto_resume 2>&1 | tee -a train_max_iters_500.log
python /content/train_exp.py --exp_name box_target_strong --max_iters 1001 --reward_scale box_target=40.0 --auto_resume 2>&1 | tee -a train_box_target_strong.log
python /content/train_exp.py --exp_name qpos_strong --max_iters 1001 --reward_scale robot_target_qpos=30.0 --auto_resume 2>&1 | tee -a train_qpos_strong.log
python /content/train_exp.py --exp_name no_floor_collision_x10 --max_iters 1001 --reward_scale no_floor_collision=2.5 --auto_resume 2>&1 | tee -a train_no_floor_collision_x10.log
```

Чекпоинты сохраняются каждые 50 итераций и в конце обучения в `logs/<exp_name>/`. Флаг `--auto_resume` загружает последний из них. В опыте `qpos_strong` обучение продолжилось с [итерации 400](results/qpos_strong/model_400.pt). Для независимого запуска используйте пустой каталог.

Обёртка `_safe_step` заменяет нечисловые и бесконечные значения наблюдений нулями. При некорректной награде или наблюдении она обнуляет награду соответствующей среды и помечает эпизод завершённым. Итоговый счётчик показал по одному такому случаю в baseline и no_floor_collision_x10, по нулю в остальных завершившихся сессиях.

## Инференс и видео

Материалы перенесены из `logs/<exp_name>/` в [results/](results/), чтобы новые запуски не перезаписывали их. В каждом каталоге есть финальная модель, `config.json`, `train.log`, события TensorBoard, `inference.log` и видео. В логах инференса локальный путь к рабочему каталогу заменён на `./`. В таблице приведены средние расстояния по десяти округлённым значениям из каждого лога. При инференсе все модели получают одинаковые исходные веса награды.

| Запуск и лог инференса | Модель | Видео | Захваты | Награда на инференсе | Расстояние, мм |
|---|---|---|---:|---:|---:|
| [baseline](results/baseline/inference.log) | [1000](results/baseline/model_1000.pt) | [MP4](results/baseline/inference.mp4) | 10/10 | 1522.26 | 10.2 |
| [max_iters_500](results/max_iters_500/inference.log) | [499](results/max_iters_500/model_499.pt) | [MP4](results/max_iters_500/inference.mp4) | 10/10 | 1358.75 | 32.8 |
| [box_target_strong](results/box_target_strong/inference.log) | [1000](results/box_target_strong/model_1000.pt) | [MP4](results/box_target_strong/inference.mp4) | 10/10 | 1496.31 | 13.9 |
| [qpos_strong](results/qpos_strong/inference.log) | [1000](results/qpos_strong/model_1000.pt) | [MP4](results/qpos_strong/inference.mp4) | 0/10 | 106.63 | 368.0 |
| [no_floor_collision_x10](results/no_floor_collision_x10/inference.log) | [1000](results/no_floor_collision_x10/model_1000.pt) | [MP4](results/no_floor_collision_x10/inference.mp4) | 10/10 | 1508.47 | 10.2 |

Для проверки на CPU запустите учебный контейнер командой `./scripts/run_container.sh --cpu`. В Bash внутри контейнера выполните из корня проекта

```bash
set -eo pipefail
mkdir -p logs/eval
for name in baseline max_iters_500 box_target_strong qpos_strong no_floor_collision_x10; do
    step=1000
    if [ "$name" = max_iters_500 ]; then step=499; fi
    python3 inference.py --checkpoint "results/$name/model_$step.pt" \
        --episodes 10 --seed 42 --record "logs/eval/$name.mp4" 2>&1 | tee "logs/eval/$name.log"
done
```

## Графики и проверка

Запустите `tensorboard --logdir results` из корня репозитория и откройте локальный адрес из консоли. В разделе Scalars выберите `Training/mean_reward`, оставьте baseline и max_iters_500 и отключите сглаживание. У qpos_strong две сессии, поэтому события на части шагов повторяются.

```bash
python scripts/check_results.py         # проверить логи, архивы моделей и сводку
python scripts/check_results.py --plot  # обновить график, нужен matplotlib
python scripts/check_results.py --write # пересоздать CSV по логам
```

Проверка логов не запускает симуляцию. При повторном обучении случайная инициализация и вычисления на GPU могут изменить траектории и итоговые показатели.
