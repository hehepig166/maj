"""Record an offline hanchan and export a portable HTML replay."""
import gzip
import json
import math
import re
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

from riichienv import ActionType

from .environment import Agent, Decision, engine, run_match


def action_label(decision, action):
    event = json.loads(action.to_mjai())
    kind = event['type']
    if action.action_type == ActionType.Discard:
        source = 'draw' if action.tile == decision.drawn_tile else 'hand'
        return f"discard {event['pai']} ({source})"
    label = {'none': 'pass', 'reach': 'riichi', 'hora': 'win'}.get(kind, kind)
    if action.action_type == ActionType.Ron:
        return 'ron'
    if action.action_type == ActionType.Tsumo:
        return 'tsumo'
    return ' '.join([label, *([event['pai']] if 'pai' in event else []), *event.get('consumed', [])])


MELDS = {ActionType.Chi, ActionType.Pon, ActionType.Daiminkan, ActionType.Ankan, ActionType.Kakan}


def meld_shares(labels, values, pick, metric):
    """Give each distinct scored call one share. A rule-only decision takes its AI pick."""
    masses = [0.] * len(labels)
    representatives = {}
    for i, (label, value) in enumerate(zip(labels, values)):
        if value is not None:
            representatives.setdefault((label, value), i)
    if not representatives:
        masses[pick] = 1.
        return 'rule', masses
    direction = -1 if metric == 'Shanten' else 1
    peak = max(direction * v for _, v in representatives)
    for (_, value), i in representatives.items():
        masses[i] = math.exp(direction * value - peak)
    total = sum(masses)
    return 'heuristic', [m / total for m in masses]


def policy_decision(d, chosen, *, conceal_alternatives=False):
    """Preserve raw policy values aligned with the engine's legal actions."""
    trace = d.trace
    labels, values, notes = [], [], []
    for i, action in enumerate(d.legal):
        rep = trace.equivalent.get(i, i)
        values.append(trace.scores.get(rep))
        note = trace.notes.get(rep, '')
        if rep != i and rep in trace.scores:
            note = 'Equivalent copy'
        if not note and action.action_type in MELDS and values[-1] is None:
            note = 'No numerical meld score from this policy'
        notes.append(note)
        labels.append(action_label(d, action))
    result = dict(seat=d.seat, options=labels, chosen=chosen)
    if trace.metric or trace.detail:
        result['analysis'] = dict(metric=trace.metric, detail=trace.detail, values=values, notes=notes)
        if trace.ron_risk:
            result['analysis']['ron_risk'] = [trace.ron_risk.get(trace.equivalent.get(i, i))
                                              for i in range(len(labels))]
        if trace.temperature is not None:
            result['analysis']['temperature'] = trace.temperature
            result['analysis']['probabilities'] = [trace.probabilities.get(i, 0.) for i in range(len(labels))]
        elif any(a.action_type in MELDS for a in d.legal):
            pick = chosen if trace.recommendation is None else trace.recommendation
            source, shares = meld_shares(labels, values, pick, trace.metric)
            result['analysis'].update(share_source=source, probabilities=shares)
        if trace.recommendation is not None:
            result['analysis']['recommendation'] = trace.recommendation
    return public_policy_decision(result) if conceal_alternatives else result


def public_policy_decision(decision):
    """Keep every distinct move's score while concealing unplayed tile names."""
    options = decision['options']
    chosen = decision['chosen']
    analysis = decision.get('analysis')
    # Match the grouping in the score panel before anonymizing the labels.
    moves = list(zip(options, analysis['values'] if analysis else [None] * len(options)))
    probability = dict.fromkeys(moves, 0.)
    if analysis and 'probabilities' in analysis:
        for move, mass in zip(moves, analysis['probabilities']):
            probability[move] += mass
    played = moves[chosen]
    others = [move for move in probability if move != played]
    others.sort(key=lambda m: (m[1] is not None, m[1], probability[m]), reverse=True)
    order = [played, *others]
    public = dict(seat=decision['seat'], chosen=0,
                  options=[options[chosen], *(f'Alternative {i}' for i in range(1, len(order)))])
    if analysis:
        public['analysis'] = dict(metric=analysis['metric'], detail=analysis['detail'],
                                  values=[m[1] for m in order], notes=[''] * len(order))
        if 'probabilities' in analysis:
            public['analysis']['probabilities'] = [probability[m] for m in order]
            for key in ('temperature', 'share_source'):
                if key in analysis:
                    public['analysis'][key] = analysis[key]
    return public


def record(seed: int, agents: Sequence[Agent]) -> dict:
    """Record all seats for offline review. Each agent receives its usual Decision."""
    game = engine(seed)
    choices = {}

    def capture(decision: Decision, index: int):
        # The bundled viewer counts applied MJAI events excluding start_game/end_game.
        # At decision time the log starts with start_game and has no end_game yet.
        step = len(game.mjai_log) - 1
        choices.setdefault(step, []).append(policy_decision(decision, index))

    result = run_match(game, seed, agents, capture, trace_scores=True)
    log = game.mjai_log
    names = [type(agent).__name__ for agent in agents]
    log[0]['names'] = [f"{seat + 1} · {name}" for seat, name in enumerate(names)]
    return dict(log=log, choices=choices, agents=names, result=result)


def write_html(replay: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(replay_html(replay), encoding='utf-8')


def viewer_bundle() -> bytes:
    return files('riichienv.visualizer').joinpath('assets/viewer.js.gz').read_bytes()


def replay_html(replay: dict) -> str:
    """Bundle the locked RiichiEnv renderer and its notices into one local document."""
    bundle = gzip.decompress(viewer_bundle()).decode()
    # A literal end tag in an embedded script would terminate the element.
    bundle = re.sub(r'</script', r'<\\/script', bundle, flags=re.IGNORECASE)
    browser_data = {**replay, 'result': {**replay['result'], 'seed': str(replay['result']['seed'])}}
    payload = json.dumps(browser_data, separators=(',', ':')).replace('<', r'\u003c')
    assets = files('maj')
    template = assets.joinpath('replay.html').read_text(encoding='utf-8')
    return (template.replace('/* POLICY_STYLE */', assets.joinpath('policy_scores.css').read_text())
            .replace('/* WINNING_DISCARD_STYLE */', assets.joinpath('winning_discard.css').read_text())
            .replace('/* POLICY_SCRIPT */', assets.joinpath('policy_scores.js').read_text())
            .replace('/* VIEWER_BUNDLE */', bundle).replace('<!-- MATCH_DATA -->', payload))
