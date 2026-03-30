from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from stable_baselines3 import A2C, DDPG, DQN, PPO

from .ddqn import DoubleDQNAgent


# SRS Ref: FR8 - Ensemble Prediction (weighted voting)
# SRS Ref: Section 3.6 - Ensemble Decision Engine


@dataclass(frozen=True)
class EnsembleWeights:
    ppo: float = 0.30
    dqn: float = 0.20
    ddqn: float = 0.20
    ddpg: float = 0.15
    a2c: float = 0.15

    def as_dict(self) -> Dict[str, float]:
        return {"ppo": self.ppo, "dqn": self.dqn, "ddqn": self.ddqn, "ddpg": self.ddpg, "a2c": self.a2c}


class EnsembleEngine:
    def __init__(
        self,
        ppo: PPO,
        dqn: DQN,
        ddqn: DoubleDQNAgent,
        ddpg: DDPG,
        a2c: A2C,
        weights: EnsembleWeights,
    ) -> None:
        self.models = {"ppo": ppo, "dqn": dqn, "ddqn": ddqn, "ddpg": ddpg, "a2c": a2c}
        self.weights = weights

    @staticmethod
    def load_from_dir(models_dir: str | Path, weights: EnsembleWeights) -> "EnsembleEngine":
        d = Path(models_dir)
        ppo = PPO.load(str(d / "ppo"))
        dqn = DQN.load(str(d / "dqn_sb3"))
        ddpg = DDPG.load(str(d / "ddpg"))
        a2c = A2C.load(str(d / "a2c"))
        ddqn = DoubleDQNAgent.load(d / "ddqn_custom")
        return EnsembleEngine(ppo=ppo, dqn=dqn, ddqn=ddqn, ddpg=ddpg, a2c=a2c, weights=weights)

    def predict_all(self, obs: np.ndarray) -> Dict[str, int]:
        obs = np.asarray(obs, dtype=np.float32)
        acts: Dict[str, int] = {}
        a, _ = self.models["ppo"].predict(obs, deterministic=True)
        acts["ppo"] = int(a)
        a, _ = self.models["dqn"].predict(obs, deterministic=True)
        acts["dqn"] = int(a)
        acts["ddqn"] = int(self.models["ddqn"].act(obs, deterministic=True))

        # DDPG expects continuous action; map to discrete using same thresholds as wrapper.
        a, _ = self.models["ddpg"].predict(obs, deterministic=True)
        cont = float(np.asarray(a).reshape(-1)[0])
        if cont < -1.0 / 3.0:
            acts["ddpg"] = 2
        elif cont < 1.0 / 3.0:
            acts["ddpg"] = 0
        else:
            acts["ddpg"] = 1

        a, _ = self.models["a2c"].predict(obs, deterministic=True)
        acts["a2c"] = int(a)
        return acts

    def ensemble_action(self, obs: np.ndarray) -> Tuple[int, Dict[int, float], Dict[str, int]]:
        acts = self.predict_all(obs)
        vote_scores = {0: 0.0, 1: 0.0, 2: 0.0}
        w = self.weights.as_dict()
        for k, a in acts.items():
            vote_scores[int(a)] += float(w.get(k, 0.0))
        final_action = int(max(vote_scores, key=vote_scores.get))
        return final_action, vote_scores, acts

