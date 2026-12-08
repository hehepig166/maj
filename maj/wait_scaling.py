"""Inference for the wave 27 wait-value checkpoints."""
from copy import copy
from functools import lru_cache
import json

from riichienv import ActionType as T
from .call_policy import POLICIES, value_calls
from .full_discard import FullDiscard, OFFENSE_FEATURES


@lru_cache
def release_calls():
    return value_calls('wait_value.json')


class ScalingPolicy(FullDiscard):
    """Learn discard and declaration scores while keeping the release's call decisions."""

    def act(self, decision):
        if any(a.action_type in (T.Chi, T.Pon) for a in decision.legal):
            return release_calls().act(decision)
        return super().act(decision)

    @classmethod
    @lru_cache
    def _template(cls):
        policy = cls.load('wait_value.json')
        policy.compare_chi_shapes = True
        return policy

    @classmethod
    def from_parameters(cls, params):
        policy = copy(cls._template())
        policy.weights = tuple(params['weights'])
        policy.temperature = params['temperature']
        return policy


@lru_cache
def checkpoints():
    data = json.loads((POLICIES / 'wait_scaling.json').read_text())
    if tuple(data['features']) != OFFENSE_FEATURES:
        raise ValueError('Incompatible tournament checkpoint features')
    return data['models']
