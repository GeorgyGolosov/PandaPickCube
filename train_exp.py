"""Встроенные config.py + train.py для Colab (без внешнего репозитория)."""

import json
import os
import time
from datetime import datetime
from types import SimpleNamespace

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner

jax.config.update("jax_default_matmul_precision", "highest")

import argparse
p = argparse.ArgumentParser()
p.add_argument("--exp_name", required=True)
p.add_argument("--max_iters", type=int, default=1001)
p.add_argument("--num_envs", type=int, default=4096)
p.add_argument("--reward_scale", action="append", default=[])
p.add_argument("--auto_resume", action="store_true")
cli = p.parse_args()
NUM_ENVS = cli.num_envs
MAX_ITERS = cli.max_iters
SAVE_INTERVAL = 50
SEED = 1
EXP_NAME = cli.exp_name
RESUME = None
DEVICE = "cuda:0"

# --- config.py ---
ENV_NAME = "PandaPickCube"

ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0


def build_runner_cfg(obs_size) -> dict:
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    _policy = cfg.pop("policy", {})
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }
    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg


def resolve_log_dir(exp_name, resume) -> str:
    if exp_name:
        name = exp_name
    elif resume:
        name = os.path.basename(os.path.dirname(os.path.abspath(resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{ENV_NAME}_{timestamp}"
    log_dir = os.path.join("logs", name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


args = SimpleNamespace(
    exp_name=EXP_NAME,
    num_envs=NUM_ENVS,
    max_iters=MAX_ITERS,
    device=DEVICE,
    resume=RESUME,
    save_interval=SAVE_INTERVAL,
    seed=SEED,
)

device = args.device
device_rank = int(device.split(":")[-1]) if "cuda" in device else 0

log_dir = resolve_log_dir(args.exp_name, args.resume)

print(f"Среда:            {ENV_NAME}")
print(f"Устройство:       {device}")
print(f"Параллельных сред: {args.num_envs}")
print(f"Итерации:         {args.max_iters}")
print(f"Лог/чекпоинты:    {log_dir}")
print()

env_cfg = registry.get_default_config(ENV_NAME)
with env_cfg.unlocked():
    env_cfg.impl = "jax"  # MJX-бэкенд JAX (как в CPU-ветке device_utils), без зависимости от warp
for item in cli.reward_scale:
    k, v = item.split("=", 1)
    env_cfg.reward_config.scales[k] = float(v)
    print(f"env_cfg.reward_config.scales.{k} = {float(v)}")
print("reward_config.scales:", env_cfg.reward_config.scales)
raw_env = registry.load(ENV_NAME, config=env_cfg)

brax_env = wrapper_torch.RSLRLBraxWrapper(
    raw_env,
    num_actors=args.num_envs,
    seed=args.seed,
    episode_length=env_cfg.episode_length,
    action_repeat=1,
    device_rank=device_rank,
)
brax_env.cfg = {}
brax_env.device = torch.device(device)

# --- Защита от NaN/Inf: MJX на GPU изредка даёт NaN в отдельных средах.
# Такие среды помечаются done (playground сам сбрасывает их по NaN в qpos/qvel),
# а награда/наблюдения заменяются на 0, чтобы обучение не падало.
_orig_step = brax_env.step
NAN_COUNT = [0]
def _safe_step(action):
    obs, reward, done, info = _orig_step(action)
    bad = ~torch.isfinite(reward)
    for k in list(obs.keys()):
        t = obs[k]
        bad = bad | ~torch.isfinite(t).reshape(t.shape[0], -1).all(dim=1)
        obs[k] = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    crit = info.get("observations", {}).get("critic")
    if crit is not None:
        info["observations"]["critic"] = torch.nan_to_num(crit, nan=0.0, posinf=0.0, neginf=0.0)
    if bad.any():
        NAN_COUNT[0] += int(bad.sum())
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        done = torch.where(bad, torch.ones_like(done), done)
    return obs, reward, done, info
brax_env.step = _safe_step

cfg_dict = build_runner_cfg(raw_env.observation_size)
cfg_dict["seed"] = args.seed
cfg_dict["max_iterations"] = args.max_iters
cfg_dict["save_interval"] = args.save_interval
print("learning_rate:", cfg_dict["algorithm"]["learning_rate"])

config_path = os.path.join(log_dir, "config.json")
with open(config_path, "w") as f:
    json.dump(cfg_dict, f, indent=2, default=str)
print(f"Конфиг сохранён: {config_path}")

runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

import glob, re
num_iters = args.max_iters
if cli.auto_resume:
    ckpts = sorted(glob.glob(os.path.join(log_dir, "model_*.pt")),
                   key=lambda s: int(re.findall(r"model_(\d+)\.pt", s)[0]))
    if ckpts:
        last = ckpts[-1]
        it = int(re.findall(r"model_(\d+)\.pt", last)[0])
        print(f"Продолжаю с чекпоинта: {last} (итерация {it})")
        runner.load(last, map_location=device)
        num_iters = args.max_iters - 1 - it
        if num_iters <= 0:
            print("Уже обучено до конца"); raise SystemExit(0)

print("=" * 60)
print("  Начинаю обучение...")
print("=" * 60)
print()

t_start = time.time()
runner.learn(
    num_learning_iterations=num_iters,
    init_at_random_ep_len=False,
)
elapsed = time.time() - t_start

print()
print("=" * 60)
print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
print(f"  Логи и чекпоинты: {log_dir}")
print(f"  Шагов среды с NaN (обнулены): {NAN_COUNT[0]}")
print("=" * 60)
