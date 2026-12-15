# -*- coding: utf-8 -*-
"""K08. LQR-FLM  ·  InvertedPendulum   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  LQR-FLM
바뀐 것   : 국소 선형 모델 적합 + LQR (Guided Policy Search 계열)
게임     : InvertedPendulum-v5 
실행     : python InvertedPendulum/K08_LQR_FLM.py --seed 10          (예산 --steps = 반복 수 × 지평 T, 결과: runs/LQR_FLM_InvertedPendulum/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           학습은 고정 데이터셋 D만 쓰고 환경은 평가에만 쓴다. 판정 = 최종 평가 episode의 평균 반환
           (100개 이상이면 reward_threshold 판정). summary.json에 BC 기준선과 정규화 점수를 함께 저장.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — LQR-FLM   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : time-varying linear-Gaussian controller p(u_t | x_t) = N(K_t x_t + k_t, Σ_t), t < T;
    local linear dynamics p(x_{t+1} | x_t, u_t) = N(F_t [x_t; u_t] + f_t, Σ^d_t)
Parameters : horizon T, KL bound ε per step, prior strength n_0, locality width w, known quadratic cost l(x, u)   (I = budget / T)
Fit a global Gaussian over (x, u, x') on all of D (the prior of every local model)   ◀
Fit the behavior controller p_β(u | x) by linear-Gaussian regression of a on s over D;  p ← p_β   ◀
for i = 1, I do
    Propagate the trajectory distribution p(x_t, u_t) of the controller through the local models (Gaussian forward pass)
    Refit F_t, f_t, Σ^d_t: weight each (s, a, s') of D by its density under p(x_t, u_t) (covariance widened by w),   ◀
        blend the weighted Gaussian with the prior (n_0 pseudo-counts) and condition x' on (x, u)
    Find η by bisection on log η so that Σ_t E_x[KL(p(u_t | x_t) ‖ p_β(u_t | x_t))] ≈ ε T   (anchored to the data's controller)   ◀
        LQR backward pass on l(x, u) / η − log p_β(u | x):  K_t = −Q_uu⁻¹ Q_ux,  k_t = −Q_uu⁻¹ q_u,  Σ_t = Q_uu⁻¹
    every K iterations: run the mean controller u_t = K_t x_t + k_t in the environment (evaluation only, not stored)
end for
Run the final mean controller for the evaluation episodes (step t ≥ T uses the gains of step T − 1); the judgment uses their mean return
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


NAME = "LQR_FLM_InvertedPendulum"
ENV_ID = "InvertedPendulum-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=40000, batch_size=256, gamma=0.99, tau=0.005,
    hidden=256, data_episodes=90, noise_sigma=1.0, eval_interval=5,
    eval_episodes=3, eval_runs=20, bc_steps=10000, kl_step=0.1,
    prior_n0=10.0, local_width=0.1, horizon=1000,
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
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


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
# 규칙 정책 = 손으로 맞춘 선형 안정화 u = clip(K_rule s, ±3): 잡음 없으면 1000, 잡음 σ = 1이면 약 200~300.
RULE_GAIN = np.array([0.5, 8.0, 0.5, 1.0])
ACT_HIGH = 3.0


def rule_action(env, s, t):
    """InvertedPendulum: 선형 안정화 (카트 위치·막대 각도·속도)."""
    return np.array([np.clip(RULE_GAIN @ np.asarray(s, dtype=np.float64), -ACT_HIGH, ACT_HIGH)], dtype=np.float32)


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -ACT_HIGH, ACT_HIGH).astype(np.float32)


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
        cfg.update(horizon=100, eval_interval=10)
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
    # [PC] Input  : time-varying linear-Gaussian controller p(u_t | x_t) = N(K_t x_t + k_t, Σ_t), t < T;
    HZ, n, m = cfg["horizon"], enc.out_dim, act_dim
    lo, hi = env.action_space.low.astype(np.float64), env.action_space.high.astype(np.float64)
    X, U, X2 = (data[k].astype(np.float64).reshape(N, -1) for k in ("obs", "act", "next_obs"))
    Zd = np.hstack([X, U])                                   # (x, u) of every transition
    ZX = np.hstack([Zd, X2])                                 # (x, u, x')
    X0 = np.asarray([data["obs"][e[0]] for e in eps], dtype=np.float64)    # episode start states
    zs = Zd.std(0) + 1e-6
    # [PC] Parameters : horizon T, KL bound ε per step, prior strength n_0, locality width w, known quadratic cost l(x, u)   (I = budget / T)
    XG, QD, RU = np.zeros(4), np.array([0.1, 10.0, 0.01, 0.1]), 0.01    # 막대 수직·카트 가운데, 작은 힘
    Cl = np.zeros((n + m, n + m))
    Cl[:n, :n], Cl[n:, n:] = np.diag(QD), RU * np.eye(m)
    cl = np.concatenate([-np.diag(QD) @ XG, np.zeros(m)])   # l = ½ (x − x_g)ᵀ Q (x − x_g) + ½ R u² (상수 제외)

    def cond(mu, S):
        """(x, u, x')의 Gaussian에서 x' | (x, u) = N(F z + f, Σ)."""
        d = n + m
        Fm = np.linalg.solve(S[:d, :d] + 1e-8 * np.eye(d), S[d:, :d].T).T
        Sg = S[d:, d:] - Fm @ S[:d, :d] @ Fm.T
        return Fm, mu[d:] - Fm @ mu[:d], 0.5 * (Sg + Sg.T) + 1e-8 * np.eye(n)

    def fit_local(mz, Cz):
        """t마다 D의 표본을 궤적 분포 p(x_t, u_t)의 밀도로 가중하고, 전역 prior와 섞어 조건부를 구한다."""
        Fs, fs, Ss, ne_min = [], [], [], np.inf
        for t in range(HZ):
            Ci = np.linalg.inv(Cz[t] + np.diag((cfg["local_width"] * zs) ** 2))
            dz = Zd - mz[t]
            lw = -0.5 * np.einsum("ij,jk,ik->i", dz, Ci, dz)
            w = np.exp(lw - lw.max())
            w /= w.sum()
            ne = 1.0 / float((w ** 2).sum())                  # 유효 표본 수
            mu_e = w @ ZX
            dd = ZX - mu_e
            S_e = (dd * w[:, None]).T @ dd
            n0 = cfg["prior_n0"]
            mu = (ne * mu_e + n0 * mu0) / (ne + n0)
            S = (ne * S_e + n0 * S0 + ne * n0 / (ne + n0) * np.outer(mu_e - mu0, mu_e - mu0)) / (ne + n0)
            Fm, fv, Sg = cond(mu, S)
            Fs.append(Fm)
            fs.append(fv)
            Ss.append(Sg)
            ne_min = min(ne_min, ne)
        return (np.array(Fs), np.array(fs), np.array(Ss)), ne_min

    def forward(ctl, dyn):
        """제어기 + 지역 모델 → p(x_t, u_t)의 평균·공분산 (t < T)."""
        Kc, kc, Sc = ctl
        Fm, fv, Sd = dyn
        mx, Sx = X0.mean(0), np.atleast_2d(np.cov(X0.T)) + 1e-6 * np.eye(n)
        mz, Cz = np.zeros((HZ, n + m)), np.zeros((HZ, n + m, n + m))
        for t in range(HZ):
            Sxu = Sx @ Kc[t].T
            mz[t] = np.concatenate([mx, Kc[t] @ mx + kc[t]])
            Cz[t] = np.block([[Sx, Sxu], [Sxu.T, Kc[t] @ Sx @ Kc[t].T + Sc[t]]])
            mx = Fm[t] @ mz[t] + fv[t]
            Sx = Fm[t] @ Cz[t] @ Fm[t].T + Sd[t]
            Sx = 0.5 * (Sx + Sx.T)
        return mz, Cz

    def backward(eta, dyn):
        """비용 l / η − log p_β(u | x)의 최대 엔트로피 LQR. 반환: (K_t, k_t, Σ_t)."""
        Kb, kb, Sb = beh
        Fm, fv, _ = dyn
        Kc, kc, Sc = np.zeros((HZ, m, n)), np.zeros((HZ, m)), np.zeros((HZ, m, m))
        Vxx, vx = np.zeros((n, n)), np.zeros(n)
        for t in reversed(range(HZ)):
            Pi = np.linalg.inv(Sb[t])
            C = Cl / eta + np.block([[Kb[t].T @ Pi @ Kb[t], -Kb[t].T @ Pi], [-Pi @ Kb[t], Pi]])
            c = cl / eta + np.concatenate([Kb[t].T @ Pi @ kb[t], -Pi @ kb[t]])
            Qzz = C + Fm[t].T @ Vxx @ Fm[t]
            qz = c + Fm[t].T @ (Vxx @ fv[t] + vx)
            Quu = 0.5 * (Qzz[n:, n:] + Qzz[n:, n:].T)
            Qi = np.linalg.inv(Quu)
            Kc[t], kc[t], Sc[t] = -Qi @ Qzz[n:, :n], -Qi @ qz[n:], Qi
            Vxx = Qzz[:n, :n] + Qzz[n:, :n].T @ Kc[t]
            Vxx = 0.5 * (Vxx + Vxx.T)
            vx = qz[:n] + Qzz[n:, :n].T @ kc[t]
        return Kc, kc, Sc

    def kl_to_beh(ctl, mz, Cz):
        """Σ_t E_x[KL(p(u | x) ‖ p_β(u | x))], x ~ p(x_t)."""
        Kc, kc, Sc = ctl
        Kb, kb, Sb = beh
        tot = 0.0
        for t in range(HZ):
            Pi, mx = np.linalg.inv(Sb[t]), mz[t][:n]
            dK, dk = Kc[t] - Kb[t], (Kc[t] - Kb[t]) @ mx + kc[t] - kb[t]
            tot += 0.5 * (np.trace(Pi @ Sc[t]) + dk @ Pi @ dk + np.trace(dK.T @ Pi @ dK @ Cz[t][:n, :n]) - m
                          + np.linalg.slogdet(Sb[t])[1] - np.linalg.slogdet(Sc[t])[1])
        return tot

    def make_lqr_policy():
        """평균 제어기 u_t = K_t x_t + k_t (t ≥ T는 마지막 이득)."""
        step = [0]

        def pol(s):
            j = min(step[0], HZ - 1)
            step[0] += 1
            return np.clip(ctrl[0][j] @ np.asarray(s, dtype=np.float64) + ctrl[1][j], lo, hi).astype(np.float32)
        return pol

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
    method_is_dt = False
    make_policy = make_lqr_policy                 # 제어기는 시간 t에 따라 다르다

    # [PC] Fit a global Gaussian over (x, u, x') on all of D (the prior of every local model)
    mu0, S0 = ZX.mean(0), np.cov(ZX.T) + 1e-6 * np.eye(ZX.shape[1])
    # [PC] Fit the behavior controller p_β(u | x) by linear-Gaussian regression of a on s over D;  p ← p_β
    A1 = np.hstack([X, np.ones((N, 1))])
    Wb = np.linalg.lstsq(A1, U, rcond=None)[0]
    Sb0 = np.atleast_2d(np.cov((U - A1 @ Wb).T)) + 1e-4 * np.eye(m)
    beh = (np.repeat(Wb[:n].T[None], HZ, 0), np.repeat(Wb[n][None], HZ, 0), np.repeat(Sb0[None], HZ, 0))
    ctrl = [v.copy() for v in beh]
    dyn = tuple(np.repeat(v[None], HZ, 0) for v in cond(mu0, S0))
    eps_kl = cfg["kl_step"] * HZ
    print(f"[behavior] K={np.round(Wb[:n].T.ravel(), 3).tolist()} k={np.round(Wb[n], 3).tolist()} "
          f"return={run_episodes(make_policy, cfg['eval_episodes'], seed + 10_000):.2f}", flush=True)
    total_steps = max(1, total_steps // HZ)               # 반복 수 I = 예산 / T

    t0 = time.time()
    # [PC] for i = 1, I do
    for g in range(1, total_steps + 1):
        # [PC] Propagate the trajectory distribution p(x_t, u_t) of the controller through the local models (Gaussian forward pass)
        mz, Cz = forward(ctrl, dyn)
        # [PC] Refit F_t, f_t, Σ^d_t: weight each (s, a, s') of D by its density under p(x_t, u_t) (covariance widened by w),
        dyn, ne_min = fit_local(mz, Cz)
        mz, Cz = forward(ctrl, dyn)
        # [PC] Find η by bisection on log η so that Σ_t E_x[KL(p(u_t | x_t) ‖ p_β(u_t | x_t))] ≈ ε T   (anchored to the data's controller)
        lo_e, hi_e = -8.0, 15.0
        for _ in range(30):
            le = 0.5 * (lo_e + hi_e)
            # [PC] LQR backward pass on l(x, u) / η − log p_β(u | x):  K_t = −Q_uu⁻¹ Q_ux,  k_t = −Q_uu⁻¹ q_u,  Σ_t = Q_uu⁻¹
            new = backward(10.0 ** le, dyn)
            kl = kl_to_beh(new, mz, Cz)
            if kl > eps_kl:
                lo_e = le
            else:
                hi_e = le
            if abs(kl - eps_kl) < 0.1 * eps_kl:
                break
        ctrl[:] = new
        info = f"log10_eta={le:.2f} kl={kl:.1f} (bound {eps_kl:.1f}) n_eff_min={ne_min:.1f}"
        if g % cfg["eval_interval"] == 0 or g == total_steps:
            # [PC] every K iterations: run the mean controller u_t = K_t x_t + k_t in the environment (evaluation only, not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC] Run the final mean controller for the evaluation episodes (step t ≥ T uses the gains of step T − 1); the judgment uses their mean return
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
        loss_b = ((ACT_HIGH * torch.tanh(out) - a) ** 2).sum(-1).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
        return (ACT_HIGH * torch.tanh(out)).cpu().numpy()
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

