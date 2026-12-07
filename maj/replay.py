"""Record an offline hanchan and export a portable HTML replay."""
import gzip
import json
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


def policy_decision(d, chosen, *, conceal_alternatives=False):
    """Serialize the actual decision. Unscored actions keep an empty numeric value."""
    trace = d.trace
    indices = list(range(len(d.legal)))
    if conceal_alternatives:
        # Only the move that appeared in the public log may have a tile label.
        indices = [chosen, *sorted((i for i in trace.scores if i != chosen),
                                   key=trace.scores.get, reverse=True)]
    labels, values, notes = [], [], []
    for position, i in enumerate(indices):
        rep = trace.equivalent.get(i, i)
        values.append(trace.scores.get(rep))
        note = trace.notes.get(rep, '')
        if rep != i and rep in trace.scores:
            note = 'Equivalent copy'
        notes.append('' if conceal_alternatives else note)
        labels.append(f'Alternative {position}' if conceal_alternatives and i != chosen
                      else action_label(d, d.legal[i]))
    result = dict(seat=d.seat, options=labels, chosen=indices.index(chosen))
    if trace.metric or trace.detail:
        result['analysis'] = dict(metric=trace.metric, detail=trace.detail, values=values, notes=notes)
        if trace.recommendation is not None:
            result['analysis']['recommendation'] = trace.recommendation
    return result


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
            .replace('/* POLICY_SCRIPT */', assets.joinpath('policy_scores.js').read_text())
            .replace('/* VIEWER_BUNDLE */', bundle).replace('<!-- MATCH_DATA -->', payload))
