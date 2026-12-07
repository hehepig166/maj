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


def record(seed: int, agents: Sequence[Agent]) -> dict:
    """Record all seats for offline review. Each agent receives its usual Decision."""
    game = engine(seed)
    choices = {}

    def capture(decision: Decision, index: int):
        # The bundled viewer counts applied MJAI events excluding start_game/end_game.
        # At decision time the log starts with start_game and has no end_game yet.
        step = len(game.mjai_log) - 1
        options = [action_label(decision, action) for action in decision.legal]
        choices.setdefault(step, []).append(dict(seat=decision.seat, options=options, chosen=index))

    result = run_match(game, seed, agents, capture)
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
    template = files('maj').joinpath('replay.html').read_text(encoding='utf-8')
    return template.replace('/* VIEWER_BUNDLE */', bundle).replace('<!-- MATCH_DATA -->', payload)
