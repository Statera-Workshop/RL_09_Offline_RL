# -*- coding: utf-8 -*-
"""K03. MAPLE  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : K06  →  MAPLE
바뀐 것   : 적응형 정책(문맥 인코더)으로 모델 불확실성 대응
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/K03_MAPLE.py --seed 10          (예산 --steps = gradient step 수, 결과: runs/MAPLE_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환
           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MAPLE   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : context policy π(a | s, z; θ), critics Q_i(s, z, a), z = f_ψ(last k transitions), dynamics ensemble {p_k}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : MOPO parameters (N, h, R, f, λ) + context length k, context size   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps in ONE member p_k per rollout (k drawn once), z updated from the model transitions   ◀
        r̃ ← r − λ max_k ‖σ_k(s, a)‖   (as MOPO; the policy must infer the member from z)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "MAPLE_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=50000, batch_size=256, gamma=0.99, tau=0.005,
    hidden=256, data_episodes=90, noise_sigma=0.5, eval_interval=5000,
    eval_episodes=5, eval_runs=100, bc_steps=10000, lr_actor=0.0003,
    lr_critic=0.0003, lr_model=0.001, model_n=7, model_hidden=200,
    real_ratio=0.8, rollout_freq=1000, model_retain=5, model_steps=10000,
    rollout_batch=2000, horizon=10, penalty=0.25, ctx_len=4,
    z_dim=16,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 고정 데이터셋 D (의사코드 D): 무작위 정책 · 규칙 정책 · 잡음 섞은 규칙 정책의 episode를 1/3씩
# ======================================================================
_env = make_env()
DISCRETE = isinstance(_env.action_space, gym.spaces.Discrete)
_env.close()


def rule_action(env, s, t):
    """MountainCarContinuous: 속도 방향으로 최대 가속 (WG-RL-08 v_gt0 규칙, 평균 약 92)."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -1, 1).astype(np.float32)


def collect_dataset(n_episodes, seed, cfg):
    """의사코드 D. 반환: transition 배열 + episode별 (시작 위치, 길이, 반환, 종류)."""
    env = make_env()
    env.action_space.seed(seed + 30_000)
    rng = np.random.default_rng(seed + 30_000)
    obs, act, rew, nxt, done, eps = [], [], [], [], [], []
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + 30_000 + k)
        start, ret, t = len(obs), 0.0, 0
        while True:
            a = behavior_action(kind, env, s, t, rng, cfg)
            s2, r, terminated, truncated, _ = env.step(a)
            obs.append(s)
            act.append(a)
            rew.append(float(r))
            nxt.append(s2)
            done.append(float(terminated))
            ret += float(r)
            t += 1
            s = s2
            if terminated or truncated:
                break
        eps.append((start, t, ret, kind))
    env.close()
    data = dict(obs=np.asarray(obs), act=np.asarray(act), rew=np.asarray(rew, dtype=np.float32),
                next_obs=np.asarray(nxt), done=np.asarray(done, dtype=np.float32))
    if not DISCRETE:
        data["act"] = data["act"].astype(np.float32).reshape(len(obs), -1)
    return data, eps


# ======================================================================
# 신경망 정의 (의사코드 Input). 연속 관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1]
# ======================================================================
class DataEncoder(nn.Module):
    def __init__(self, space, data_obs):
        super().__init__()
        self.discrete_obs = isinstance(space, gym.spaces.Discrete)
        if self.discrete_obs:
            self.n = int(space.n)
            self.out_dim = self.n
        else:
            x = torch.as_tensor(data_obs, dtype=torch.float32)
            self.register_buffer("mean", x.mean(0))
            self.register_buffer("std", x.std(0) + 1e-3)
            self.out_dim = int(space.shape[0])

    def forward(self, x):
        if self.discrete_obs:
            return F.one_hot(x.long().view(-1), self.n).float()
        return (x.float() - self.mean) / self.std


def mlp(i, o, h, n_hidden=2):
    layers, d = [], i
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class QNet(nn.Module):
    """연속 행동: Q(s, a) 스칼라.  이산 행동: Q(s, ·) 벡터."""

    def __init__(self, enc, act_dim, hidden, discrete=False):
        super().__init__()
        self.enc, self.discrete = enc, discrete
        self.body = mlp(enc.out_dim + (0 if discrete else act_dim), act_dim if discrete else 1, hidden)

    def forward(self, x, a=None):
        if self.discrete:
            return self.body(self.enc(x))
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)


class GaussianActor(nn.Module):
    """tanh-Gaussian 정책 π(a|s;θ)."""

    def __init__(self, enc, act_dim, hidden):
        super().__init__()
        self.enc = enc
        self.body = mlp(enc.out_dim, 2 * act_dim, hidden)

    def dist(self, x):
        mu, log_std = self.body(self.enc(x)).chunk(2, dim=-1)
        return mu, log_std.clamp(-5, 2)

    def forward(self, x):
        """반환: (표본 a, log π(a|s), 평균 행동 tanh(μ))."""
        mu, log_std = self.dist(x)
        u = mu + log_std.exp() * torch.randn_like(mu)
        return torch.tanh(u), self._logp(mu, log_std, u), torch.tanh(mu)

    def log_prob(self, x, a):
        """데이터셋 행동 a의 log π(a|s) (|a| = 1 근처는 0.999로 자름)."""
        mu, log_std = self.dist(x)
        u = torch.atanh(a.clamp(-0.999, 0.999))
        return self._logp(mu, log_std, u)

    @staticmethod
    def _logp(mu, log_std, u):
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        return logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)      # tanh 보정


class Ensemble(nn.Module):
    """확률적 동역학 앙상블 (s, a) → N(Δs, r): 멤버 N개를 batched 행렬곱으로 한 번에 계산. 출력은 정규화 공간."""

    def __init__(self, enc, obs_dim, act_dim, hidden, n, data):
        super().__init__()
        self.enc, self.n = enc, n
        dims = [enc.out_dim + act_dim, hidden, hidden, hidden, 2 * (obs_dim + 1)]
        self.W = nn.ParameterList([nn.Parameter(torch.randn(n, i, o) / np.sqrt(i)) for i, o in zip(dims[:-1], dims[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, o)) for o in dims[1:]])
        self.max_lv = nn.Parameter(torch.full((1, 1, obs_dim + 1), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, obs_dim + 1), -10.0))
        tgt = torch.cat([data["next_obs"] - data["obs"], data["rew"].unsqueeze(-1)], -1)
        self.register_buffer("t_mean", tgt.mean(0))
        self.register_buffer("t_std", tgt.std(0) + 1e-6)

    def forward(self, x, a):
        h = torch.cat([self.enc(x), a], -1)
        if h.dim() == 2:
            h = h.unsqueeze(0).expand(self.n, -1, -1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if i < len(self.W) - 1:
                h = F.silu(h)
        mean, lv = h.chunk(2, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        return mean, self.min_lv + F.softplus(lv - self.min_lv)

    def target(self, x, a, x2, r):
        return (torch.cat([x2 - x, r.unsqueeze(-1)], -1) - self.t_mean) / self.t_std

    def nll(self, x, a, x2, r):
        """Gaussian 음의 로그우도 (멤버마다 다른 minibatch: x는 (N, B, obs))."""
        mean, lv = self(x, a)
        return (((mean - self.target(x, a, x2, r)) ** 2) * torch.exp(-lv) + lv).mean() + 0.01 * (self.max_lv.sum() - self.min_lv.sum())

    def sample(self, x, a, idx=None):
        """멤버 하나로 다음 상태·보상 표본 (idx가 없으면 무작위). 반환: s', r, 멤버 번호, 멤버별 평균·표준편차(원래 단위)."""
        mean, lv = self(x, a)
        std = (0.5 * lv).exp()
        if idx is None:
            idx = torch.randint(0, self.n, (x.shape[0],), device=x.device)
        ar = torch.arange(x.shape[0], device=x.device)
        z = mean[idx, ar] + std[idx, ar] * torch.randn_like(mean[0])
        out = z * self.t_std + self.t_mean
        return x + out[:, :-1], out[:, -1], idx, mean * self.t_std + self.t_mean, std * self.t_std


class CtxEncoder(nn.Module):
    """MAPLE 입력 [s, 문맥]: 상태는 데이터셋 정규화, 문맥(최근 k개 전이)은 MLP로 z(차원 z_dim)."""

    def __init__(self, base, ctx_dim, z_dim, hidden):
        super().__init__()
        self.base, self.obs_dim = base, base.out_dim
        self.f = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.ReLU(), nn.Linear(hidden, z_dim), nn.Tanh())
        self.out_dim = base.out_dim + z_dim

    def forward(self, x):
        return torch.cat([self.base(x[..., :self.obs_dim]), self.f(x[..., self.obs_dim:])], -1)


def transition_feature(s, a, r, s2):
    return torch.cat([s, a, r.unsqueeze(-1), s2 - s], -1)


class TensorBuffer:
    """모델 rollout 버퍼 D_model (GPU 텐서 원형 버퍼)."""

    def __init__(self, cap, obs_dim, act_dim, device):
        self.cap, self.n, self.i = cap, 0, 0
        self.d = dict(s=torch.zeros(cap, obs_dim, device=device), a=torch.zeros(cap, act_dim, device=device),
                      r=torch.zeros(cap, device=device), s2=torch.zeros(cap, obs_dim, device=device), d=torch.zeros(cap, device=device))

    def add(self, **kw):
        k = len(kw["r"])
        idx = (self.i + torch.arange(k, device=kw["r"].device)) % self.cap
        for key, v in kw.items():
            self.d[key][idx] = v
        self.i, self.n = (self.i + k) % self.cap, min(self.n + k, self.cap)

    def sample(self, k):
        i = torch.randint(0, self.n, (k,), device=self.d["r"].device)
        return tuple(self.d[key][i] for key in ("s", "a", "r", "s2", "d"))


def model_reward(x, u, x2, r_pred):
    """MountainCarContinuous: 보상 식이 알려져 있으므로(목표 도달 +100, 행동 비용 0.1 a²) 그 식을 쓴다.
    학습한 보상은 드문 +100을 맞추지 못해 rollout이 행동 비용만 보게 된다(작업 공간 점검에서 확인)."""
    return 100.0 * model_done(x2) - 0.1 * (u ** 2).sum(-1)


def model_done(s2):
    """종료 함수는 알려진 것으로 둔다 (MBPO·MOPO와 같음)."""
    return ((s2[:, 0] >= 0.45) & (s2[:, 1] >= 0)).float()


class OfflineRecorder(Recorder):
    """summary.json에 관문 값(데이터 수집 정책·BC 기준선·정규화 점수)을 더한다."""
    extra = {}

    def close(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().close()
        path = os.path.join(self.out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(self.extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("[offline] " + ", ".join(f"{k}={v}" for k, v in self.extra.items()), flush=True)
        print(buf.getvalue(), end="", flush=True)


# ======================================================================
# train(): 의사코드 순서 (예산 total_steps = gradient step 수, 환경 step이 아님)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:                                     # 의사코드 밖: smoke 등 짧은 실행은 데이터·평가를 줄인다
        cfg.update(data_episodes=6, eval_runs=2, eval_episodes=1, bc_steps=200, vae_steps=200, eval_interval=1000)
        print("[quick] small budget: dataset, BC baseline and evaluation are reduced", flush=True)
    if quick:
        cfg.update(model_steps=200, rollout_batch=200, rollout_freq=500, adv_freq=500, adv_steps=5)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = OfflineRecorder(out_dir, name, seed)
    B, gamma, tau = cfg["batch_size"], cfg["gamma"], cfg.get("tau", 0.005)
    act_dim = int(env.action_space.n) if DISCRETE else int(env.action_space.shape[0])

    # [PC] D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    N = len(data["rew"])
    kind_ret = [float(np.mean([e[2] for e in eps if e[3] == k])) for k in range(3)]
    print(f"[data] transitions={N} episodes={len(eps)} return random={kind_ret[0]:.2f} rule={kind_ret[1]:.2f} "
          f"noisy={kind_ret[2]:.2f} mean={np.mean([e[2] for e in eps]):.2f}", flush=True)
    T = {k: to_t(v, device, torch.long if (k == "act" and DISCRETE) or (k in ("obs", "next_obs") and v.dtype.kind == "i")
                 else torch.float32) for k, v in data.items()}

    def batch(n=B):
        i = torch.as_tensor(rng.integers(0, N, size=n), device=device)
        return T["obs"][i], T["act"][i], T["rew"][i], T["next_obs"][i], T["done"][i]

    def soft(net, targ):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def copy_of(net):
        import copy
        t = copy.deepcopy(net)
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    enc = DataEncoder(env.observation_space, data["obs"]).to(device)
    H = cfg["hidden"]
    # [PC] Input  : context policy π(a | s, z; θ), critics Q_i(s, z, a), z = f_ψ(last k transitions), dynamics ensemble {p_k}_{k ≤ N}
    k_ctx = cfg["ctx_len"]
    F_dim = 2 * enc.out_dim + act_dim + 1
    feat = transition_feature(T["obs"], T["act"], T["rew"], T["next_obs"])
    ep_first = torch.as_tensor(np.concatenate([[e[0]] * e[1] for e in eps]), device=device)
    ar_n = torch.arange(N, device=device)
    hist = []
    for j in range(k_ctx, 0, -1):                 # 문맥 = 같은 episode 안의 직전 k개 전이 (모자라면 0)
        src = ar_n - j
        hist.append(torch.where((src >= ep_first).unsqueeze(-1), feat[src.clamp(min=0)], torch.zeros_like(feat)))
    ctx = torch.cat(hist, -1)
    ctx2 = torch.cat([ctx[:, F_dim:], feat], -1)
    T["obs_full"], T["next_full"] = torch.cat([T["obs"], ctx], -1), torch.cat([T["next_obs"], ctx2], -1)
    actor = GaussianActor(CtxEncoder(enc, k_ctx * F_dim, cfg["z_dim"], 64), act_dim, H).to(device)
    qs = nn.ModuleList([QNet(CtxEncoder(enc, k_ctx * F_dim, cfg["z_dim"], 64), act_dim, H) for _ in range(2)]).to(device)
    model = Ensemble(enc, enc.out_dim, act_dim, cfg["model_hidden"], cfg["model_n"], T).to(device)
    # [PC] Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
    qs_t = copy_of(qs)
    # [PC] Parameters : MOPO parameters (N, h, R, f, λ) + context length k, context size
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    opt_m = optim.Adam(model.parameters(), lr=cfg["lr_model"], weight_decay=1e-5)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_al = optim.Adam([log_alpha], lr=cfg["lr_actor"])
    h_target = -float(act_dim)
    lam = cfg["penalty"]

    def q_all(nets, x, a):
        return torch.stack([qn(x, a) for qn in nets])

    def make_ctx_policy():
        """실제 환경에서도 직전 k개 전이로 문맥을 만든다 (상태를 가진 정책)."""
        st = dict(c=torch.zeros(1, k_ctx * F_dim, device=device), s=None, a=None)

        @torch.no_grad()
        def act(s, r_prev=None):
            x = to_t([s], device)
            if st["s"] is not None:
                f = transition_feature(st["s"], st["a"], torch.tensor([float(r_prev)], device=device), x)
                st["c"] = torch.cat([st["c"][:, F_dim:], f], -1)
            a = actor(torch.cat([x, st["c"]], -1))[2]
            st["s"], st["a"] = x, a
            return a[0].cpu().numpy()
        return act

    def run_episodes(make_policy, n, start_seed, label=False):
        """정책 실행 (평가만, 데이터에 넣지 않음). make_policy()는 episode마다 새 정책(DT는 상태가 있음)."""
        rets, total = [], 0
        for k in range(n):
            pol = make_policy()
            s, _ = env.reset(seed=start_seed + k)
            ret, length, r = 0.0, 0, None
            while True:
                a = pol(s, r) if method_is_dt else pol(s)
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            rets.append(ret)
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return float(np.mean(rets))
    method_is_dt = True                           # 정책이 (s, 직전 보상)을 받는다
    make_policy = make_ctx_policy

    # [PC] Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)
    for v in range(cfg["model_steps"]):
        i = torch.as_tensor(rng.integers(0, N, size=(cfg["model_n"], B)), device=device)
        loss_m = model.nll(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])
        opt_m.zero_grad()
        loss_m.backward()
        opt_m.step()
    with torch.no_grad():
        i = torch.as_tensor(rng.integers(0, N, size=2048), device=device)
        mean, _ = model(T["obs"][i], T["act"][i])
        mse = ((mean - model.target(T["obs"][i], T["act"][i], T["next_obs"][i], T["rew"][i])) ** 2).mean().item()
    print(f"[model] {cfg['model_steps']} steps nll={loss_m.item():.3f} mse(normalized)={mse:.4f}", flush=True)
    # [PC] D_model ← ∅
    D_model = TensorBuffer(cfg["rollout_batch"] * cfg["horizon"] * cfg["model_retain"], T["obs_full"].shape[1], act_dim, device)

    t0 = time.time()
    # [PC] for g = 1, G do   (gradient steps on the fixed dataset)
    for g in range(1, total_steps + 1):
        # [PC] every R steps: from states of D roll π for h steps in ONE member p_k per rollout (k drawn once), z updated from the model transitions
        if g % cfg["rollout_freq"] == 1 or cfg["rollout_freq"] == 1:
            with torch.no_grad():
                xf = T["obs_full"][torch.as_tensor(rng.integers(0, N, size=cfg["rollout_batch"]), device=device)]
                member = torch.randint(0, cfg["model_n"], (len(xf),), device=device)    # rollout마다 멤버 하나로 고정
                for h in range(cfg["horizon"]):
                    x = xf[:, :enc.out_dim]
                    u = actor(xf)[0]
                    x2, rr, _, m_mean, m_std = model.sample(x, u, member)
                    rr = model_reward(x, u, x2, rr)
                    f_new = transition_feature(x, u, rr, x2)            # 문맥에는 벌점 전 보상
                    # [PC] r̃ ← r − λ max_k ‖σ_k(s, a)‖   (as MOPO; the policy must infer the member from z)
                    rr = rr - lam * m_std.norm(dim=-1).max(0).values
                    dd = model_done(x2)
                    x2f = torch.cat([x2, xf[:, enc.out_dim + F_dim:], f_new], -1)
                    D_model.add(s=xf, a=u, r=rr, s2=x2f, d=dd)
                    keep = dd == 0
                    xf, member = x2f[keep], member[keep]
                    if len(xf) == 0:
                        break
        # [PC] Sample a random minibatch B = {(s, a, r, s', d)} from D
        s, a, r, s2, d = batch()
        i = torch.as_tensor(rng.integers(0, N, size=B), device=device)
        s, a, r, s2, d = T["obs_full"][i], T["act"][i], T["rew"][i], T["next_full"][i], T["done"][i]
        # [PC] B ← fraction f of B from D and 1 − f from D_model
        nr = int(B * cfg["real_ratio"])
        mb = D_model.sample(B - nr)
        s, a, r, s2, d = [torch.cat([x[:nr], y]) for x, y in zip((s, a, r, s2, d), mb)]
        is_model = torch.cat([torch.zeros(nr, device=device), torch.ones(B - nr, device=device)])
        alpha = log_alpha.exp().detach()
        # [PC] ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
        with torch.no_grad():
            a2, logp2, _ = actor(s2)
            y = r + gamma * (1 - d) * (q_all(qs_t, s2, a2).min(0).values - alpha * logp2)
        q_data = q_all(qs, s, a)
        # [PC] Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
        loss_q = ((q_data - y) ** 2).mean(1).sum()
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC] Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
        a_new, logp, _ = actor(s)
        loss_a = (alpha * logp - q_all(qs, s, a_new).min(0).values).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC] Update the temperature on − log α · (log π(ã | s) + H_target)
        loss_al = -(log_alpha * (logp.detach() + h_target)).mean()
        opt_al.zero_grad()
        loss_al.backward()
        opt_al.step()
        # [PC] φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} alpha={alpha.item():.3f} r_model={mb[2].mean().item():.3f}"
        if g % cfg["eval_interval"] == 0 or g == total_steps:
            # [PC] every K steps: run the greedy policy in the environment (evaluation only, not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC] Run the final policy for the evaluation episodes; the judgment uses their mean return
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
        loss_b = F.cross_entropy(out, a) if DISCRETE else ((torch.tanh(out) - a) ** 2).sum(-1).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
        return int(out.argmax()) if DISCRETE else torch.tanh(out).cpu().numpy()
    bc_ret = run_episodes(lambda: bc_policy, cfg["eval_runs"], seed + 10_000)
    norm = lambda x: round(100.0 * (x - kind_ret[0]) / (kind_ret[1] - kind_ret[0]), 2) if kind_ret[1] != kind_ret[0] else None
    rec.extra = dict(data_transitions=N, random_return=round(kind_ret[0], 3), rule_return=round(kind_ret[1], 3),
                     noisy_return=round(kind_ret[2], 3), data_return=round(float(np.mean([e[2] for e in eps])), 3),
                     offline_return=round(final, 3), bc_return=round(bc_ret, 3),
                     normalized=norm(final), bc_normalized=norm(bc_ret))
    env.close()
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

