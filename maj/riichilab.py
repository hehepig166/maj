"""Seat-visible four-player MJAI bridge for RiichiLab."""
from collections import Counter
from dataclasses import replace
import json

from riichienv import ActionType, Observation
from riichienv.convert import tid_to_mjai

from .environment import observe

KINDS = {tid_to_mjai(4*k+1): k for k in range(34)}
CLAIMS = ('chi', 'pon', 'daiminkan')


def matches(action, offered):
    if action['type'] != offered['type']:
        return False
    for key in ('actor','target','pai','tsumogiri'):
        if key in action and key in offered and action[key] != offered[key]:
            return False
    if 'consumed' in action or 'consumed' in offered:
        return sorted(action.get('consumed', [])) == sorted(offered.get('consumed', []))
    return True


class ArenaSeat:
    def __init__(self, agent):
        self.agent = agent
        self.seat = None
        self.acks = Counter()
        self.requests = 0
        self.reset_hand()

    def reset_hand(self):
        self.ready = set()
        self.passed = [0]*4
        self.furiten = False
        self.discarder = None

    def event(self, event):
        kind = event.get('type')
        if kind == 'start_game':
            self.seat = event['id']
        elif kind == 'start_kyoku':
            self.reset_hand()
        elif kind == 'reach_accepted':
            self.ready.add(event['actor'])
        elif kind == 'dahai':
            self.discarder = event['actor']
            bit = 1 << KINDS[event['pai'].removesuffix('r')]
            for seat in self.ready:
                self.passed[seat] |= bit
        elif kind == 'action_ack':
            self.acks[event['status']] += 1

    def respond(self, request):
        obs = Observation.deserialize_from_base64(request['observation'])
        if self.seat != obs.player_id:
            raise ValueError('Server seat differs from observation seat')
        decision = replace(observe(obs), passed_since_riichi=tuple(self.passed),
                           passed_ron_after_riichi=self.furiten)
        chosen = decision.legal[self.agent.act(decision)]
        action = json.loads(chosen.to_mjai())
        kind = action['type']
        if kind == 'dahai':
            action['tsumogiri'] = chosen.tile == decision.drawn_tile
        if kind in CLAIMS:
            action['target'] = self.discarder
        offered = next((a for a in request['possible_actions'] if matches(action,a)), None)
        if offered is None:
            raise ValueError(f"Chosen move {action} missing from server menu {request['possible_actions']}")
        response = {**offered, **action}
        if 'request_id' in request:
            response['request_id'] = request['request_id']
        if (decision.riichi[self.seat] and chosen.action_type != ActionType.Ron
                and any(a.action_type == ActionType.Ron for a in decision.legal)):
            self.furiten = True
        self.requests += 1
        return response
