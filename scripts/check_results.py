"""Проверка результатов Практики 2 по исходным логам, без запуска симулятора."""
import argparse
import csv
import io
import json
import re
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFAULTS = dict(box_target=8.0, gripper_box=4.0, no_floor_collision=0.25, robot_target_qpos=0.3)
RUNS = {
    "baseline": {},
    "max_iters_500": {},
    "box_target_strong": {"box_target": 40.0},
    "qpos_strong": {"robot_target_qpos": 30.0},
    "no_floor_collision_x10": {"no_floor_collision": 2.5},
}
EPISODE = re.compile(
    r"Эпизод (\d+)/10: reward = ([\d.]+), захват: ([✔✘]), успех: ([✔✘]) "
    r"\(расстояние до цели = ([\d.]+) м, threshold = 0\.05 м\)"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def training(name):
    folder = RESULTS / name
    log = (folder / "train.log").read_text(encoding="utf-8")
    config = json.loads((folder / "config.json").read_text())
    reference = json.loads((RESULTS / "baseline/config.json").read_text())
    n = 500 if name == "max_iters_500" else 1001
    reference["max_iterations"] = n
    require(config == reference and config["seed"] == 1, f"{name}: конфигурация PPO")
    require("Параллельных сред: 4096" in log, f"{name}: число сред")
    for scales in log.split("reward_config.scales: ")[1:]:
        for key, weight in {**DEFAULTS, **RUNS[name]}.items():
            require(f"{key}: {weight}" in scales.splitlines()[:4], f"{name}: {key}")
    require("reward_config.scales: " in log, f"{name}: нет весов")

    # После рестарта учитываем только ту ветвь обучения, которая дошла до конца.
    parts = re.split(r"Learning iteration (\d+)/(\d+)", log)
    curve = {}
    seen = []
    for i, total, block in zip(parts[1::3], parts[2::3], parts[3::3]):
        require(int(total) == n, f"{name}: число итераций")
        seen.append(int(i))
        reward = re.search(r"Mean reward:\s*([\d.]+)", block)
        curve[int(i)] = float(reward[1]) if reward else None
    expected = list(range(n))
    if name == "qpos_strong":
        expected = list(range(433)) + list(range(401, n))
        require("Продолжаю с чекпоинта: logs/qpos_strong/model_400.pt" in log, name)
    require(seen == expected and curve[n - 1] is not None, f"{name}: история итераций")
    for index in ([400, n - 1] if name == "qpos_strong" else [n - 1]):
        with ZipFile(folder / f"model_{index}.pt") as checkpoint:
            require(checkpoint.testzip() is None, f"{name}: повреждён чекпоинт {index}")
    return curve


def evaluate(name, last):
    log = (RESULTS / name / "inference.log").read_text(encoding="utf-8")
    require(f"/{name}/model_{last}.pt" in log, f"{name}: неверный чекпоинт")
    rows = EPISODE.findall(log)
    require([int(r[0]) for r in rows] == list(range(1, 11)), f"{name}: нужны эпизоды 1–10")
    for i, _, _, success, distance in rows:
        # Расстояние округлено в логе до миллиметра. На границе верим исходному флагу.
        if float(distance) != 0.05:
            require((float(distance) < 0.05) == (success == "✔"), f"{name}: эпизод {i}")
    grasps = sum(r[2] == "✔" for r in rows)
    sr = sum(r[3] == "✔" for r in rows)
    summary = re.search(r"Итого: захватов (\d+)/10, success rate = (\d+)/10, средняя награда ([\d.]+)", log)
    require(summary and (grasps, sr) == (int(summary[1]), int(summary[2])), f"{name}: итоги")
    require(abs(mean(float(r[1]) for r in rows) - float(summary[3])) < 0.0101, f"{name}: награда")
    return grasps, sr, summary[3], [float(r[4]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="пересоздать summary.csv")
    parser.add_argument("--plot", action="store_true", help="пересоздать график (Matplotlib)")
    args = parser.parse_args()
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(["experiment", "iteration", "mean_reward", "delta_reward", "successes",
                    "delta_successes", "episodes", "grasps", "eval_reward", "mean_distance_m"])
    curves = {}
    distances = {}
    for name in RUNS:
        curve = curves[name] = training(name)
        last = max(curve)
        reward = curve[last]
        grasps, sr, eval_reward, distances[name] = evaluate(name, last)
        if name == "baseline":
            base_reward, base_sr = reward, sr
        table.writerow([name, last, f"{reward:.2f}", f"{reward - base_reward:.2f}", sr,
                        sr - base_sr, 10, grasps, eval_reward, f"{mean(distances[name]):.4f}"])
    path = RESULTS / "summary.csv"
    print(buf.getvalue(), end="")
    if args.write:
        path.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    else:
        require(path.read_text(encoding="utf-8") == buf.getvalue(), "Расхождение с summary.csv")
    if args.plot:
        from plot_results import plot
        plot(curves, distances, RESULTS / "comparison.png")


if __name__ == "__main__":
    main()
