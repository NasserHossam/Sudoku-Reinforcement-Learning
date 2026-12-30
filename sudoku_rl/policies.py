"""Policies with a learned *legality skip connection* (used with env version "v2").

In v2 the last 729 observation entries are the rule-legality bits L(a) in {0,1}, the same
information the action mask holds. A plain MLP must discover the 729->729 identity mapping between
those inputs and the action outputs from rare positive rewards, and in practice it never does
(see README). These policies add one learnable scalar alpha per network:

    output(a) = MLP(obs)(a) + alpha * L(a)            (v2)
    output(a) = MLP(obs)(a) + alpha * L(a) + gamma * F(a)   (v3, F = forced-move bits)

alpha starts at 0, so the agent is NOT forced to play legal moves. Unlike a hard mask, it has to
learn from reward that legal moves pay off (alpha grows) and can still pick illegal ones.
"""
import torch as th
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

N_ACT = 729
# alpha = ALPHA_SCALE * beta, with beta the trained parameter. Adam moves a parameter by about one
# learning rate per step whatever the gradient size, so without the scale alpha would need
# millions of steps to reach useful values (measured: alpha ~ 0.2 after 120k PPO steps).
ALPHA_SCALE = 25.0


BOARD = 810  # observation layout: [board one-hot 810 | legality 729 | forced 729 (v3 only)]


def _legal_bits(obs: th.Tensor) -> th.Tensor:
    return obs[:, BOARD:BOARD + N_ACT].float()


def _forced_bits(obs: th.Tensor) -> th.Tensor:
    return obs[:, BOARD + N_ACT:BOARD + 2 * N_ACT].float()


def _has_forced(observation_space) -> bool:
    return observation_space.shape[0] >= BOARD + 2 * N_ACT


def _skip(module, obs):
    out = module.alpha * _legal_bits(obs)
    if hasattr(module, "beta_f"):
        out = out + ALPHA_SCALE * module.beta_f * _forced_bits(obs)
    return out


class LegalitySkipMixin:
    """For actor-critic policies: logits += alpha * legality bits."""

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.beta = nn.Parameter(th.zeros(1))
        if _has_forced(self.observation_space):
            self.beta_f = nn.Parameter(th.zeros(1))
        # re-create the optimizer so it also updates beta
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    @property
    def alpha(self):
        return ALPHA_SCALE * self.beta

    def extract_features(self, obs, *args, **kwargs):
        self._skip_obs = obs  # forward() / evaluate_actions() pass through here
        return super().extract_features(obs, *args, **kwargs)

    def get_distribution(self, obs, *args, **kwargs):
        self._skip_obs = obs  # SB3's get_distribution bypasses extract_features overrides
        return super().get_distribution(obs, *args, **kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi) + _skip(self, self._skip_obs)
        return self.action_dist.proba_distribution(action_logits=logits)


class LegalityPPOPolicy(LegalitySkipMixin, ActorCriticPolicy):
    pass


def legality_maskable_policy():
    """Same skip connection for MaskablePPO (imported lazily: sb3-contrib is optional)."""
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

    class LegalityMaskablePolicy(LegalitySkipMixin, MaskableActorCriticPolicy):
        pass
    return LegalityMaskablePolicy


class LegalityQNetwork(QNetwork):
    """For DQN: Q(s, a) += alpha * legality bits."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = nn.Parameter(th.zeros(1))
        if _has_forced(self.observation_space):
            self.beta_f = nn.Parameter(th.zeros(1))

    @property
    def alpha(self):
        return ALPHA_SCALE * self.beta

    def forward(self, obs):
        q = self.q_net(self.extract_features(obs, self.features_extractor))
        return q + _skip(self, obs)


class LegalityDQNPolicy(DQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return LegalityQNetwork(**net_args).to(self.device)
