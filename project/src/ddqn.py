from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# SRS Ref: FR7 - Train RL Agents (extended: Double DQN requested by project spec)
# Custom part: Double DQN reduces Q overestimation by selecting actions with online net
# but evaluating those actions with the target net.


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DDQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_freq: int = 4
    target_update_interval: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000


class ReplayBuffer:
    def __init__(self, obs_dim: int, size: int) -> None:
        self.size = int(size)
        self.obs = np.zeros((self.size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.size,), dtype=np.int64)
        self.rewards = np.zeros((self.size,), dtype=np.float32)
        self.dones = np.zeros((self.size,), dtype=np.float32)
        self.ptr = 0
        self.full = False

    def add(self, o: np.ndarray, a: int, r: float, no: np.ndarray, done: bool) -> None:
        self.obs[self.ptr] = o
        self.actions[self.ptr] = int(a)
        self.rewards[self.ptr] = float(r)
        self.next_obs[self.ptr] = no
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr += 1
        if self.ptr >= self.size:
            self.ptr = 0
            self.full = True

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        n = len(self)
        idx = np.random.randint(0, n, size=(batch_size,))
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }


class DoubleDQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DDQNConfig, device: str = "cpu") -> None:
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.cfg = cfg
        self.device = torch.device(device)

        self.q = QNetwork(obs_dim, n_actions).to(self.device)
        self.q_target = QNetwork(obs_dim, n_actions).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optim = optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.rb = ReplayBuffer(obs_dim=obs_dim, size=cfg.buffer_size)
        self.steps = 0

    def epsilon(self) -> float:
        if self.steps >= self.cfg.eps_decay_steps:
            return self.cfg.eps_end
        frac = self.steps / max(1, self.cfg.eps_decay_steps)
        return float(self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start))

    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        if (not deterministic) and (np.random.rand() < self.epsilon()):
            return int(np.random.randint(0, self.n_actions))
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.q(o)
            return int(torch.argmax(qvals, dim=1).item())

    def store(self, o: np.ndarray, a: int, r: float, no: np.ndarray, done: bool) -> None:
        self.rb.add(o, a, r, no, done)

    def train_step(self) -> float:
        batch = self.rb.sample(self.cfg.batch_size)
        obs = torch.tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch["actions"], dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch["rewards"], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs = torch.tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch["dones"], dtype=torch.float32, device=self.device).unsqueeze(1)

        q_sa = self.q(obs).gather(1, actions)

        # Double DQN target:
        # a* = argmax_a Q_online(s', a)
        # y  = r + gamma * (1-done) * Q_target(s', a*)
        with torch.no_grad():
            next_actions = torch.argmax(self.q(next_obs), dim=1, keepdim=True)
            next_q = self.q_target(next_obs).gather(1, next_actions)
            target = rewards + self.cfg.gamma * (1.0 - dones) * next_q

        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=10.0)
        self.optim.step()
        return float(loss.item())

    def maybe_update_target(self) -> None:
        if self.steps % self.cfg.target_update_interval == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q.state_dict(), "q_target": self.q_target.state_dict()}, path.with_suffix(".pt"))
        meta = {"obs_dim": self.obs_dim, "n_actions": self.n_actions, "cfg": self.cfg.__dict__}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path, device: str = "cpu") -> "DoubleDQNAgent":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        cfg = DDQNConfig(**meta["cfg"])
        agent = DoubleDQNAgent(meta["obs_dim"], meta["n_actions"], cfg=cfg, device=device)
        ckpt = torch.load(path.with_suffix(".pt"), map_location=device)
        agent.q.load_state_dict(ckpt["q"])
        agent.q_target.load_state_dict(ckpt["q_target"])
        agent.q_target.eval()
        return agent


def train_ddqn(
    env,
    total_timesteps: int,
    cfg: DDQNConfig,
    device: str = "cpu",
    deterministic_eval: bool = False,
) -> Tuple[DoubleDQNAgent, Dict[str, float]]:
    obs, _ = env.reset()
    obs_dim = int(np.asarray(obs).shape[0])
    n_actions = int(env.action_space.n)
    agent = DoubleDQNAgent(obs_dim=obs_dim, n_actions=n_actions, cfg=cfg, device=device)

    ep_return = 0.0
    episodes = 0
    losses = []

    for t in range(int(total_timesteps)):
        agent.steps = t
        action = agent.act(obs, deterministic=False)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        agent.store(obs, action, float(reward), next_obs, done)
        obs = next_obs
        ep_return += float(reward)

        if done:
            obs, _ = env.reset()
            episodes += 1
            ep_return = 0.0

        if t > cfg.learning_starts and (t % cfg.train_freq == 0) and len(agent.rb) >= cfg.batch_size:
            loss = agent.train_step()
            losses.append(loss)
            agent.maybe_update_target()

    metrics = {
        "episodes": float(episodes),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
    }
    if deterministic_eval:
        metrics.update(_eval_policy(env, agent))
    return agent, metrics


def _eval_policy(env, agent: DoubleDQNAgent, n_episodes: int = 3) -> Dict[str, float]:
    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ret = 0.0
        while not done:
            a = agent.act(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(a)
            ret += float(r)
            done = bool(term or trunc)
        returns.append(ret)
    return {"eval_return_mean": float(np.mean(returns))}

