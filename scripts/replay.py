"""Generate a match replay for offline browser viewing."""
import argparse
import json
import math
import webbrowser
from pathlib import Path

from maj.agents import DrawDiscard, Shanten
from maj.call_policy import DEFAULT_OPPONENT, MATCH_POLICIES
from maj.linear import LinearAgent
from maj.efficiency import DiscardModel, PushFold, Ukeire
from maj.replay import record, write_html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--agents', nargs=4, choices=['shanten', 'draw-discard', 'linear', 'ukeire', 'discard-v1', 'push-fold', *MATCH_POLICIES],
                        default=[DEFAULT_OPPONENT] * 4, help='Policies in initial East, South, West, North order')
    parser.add_argument('--weights', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'data/scores/rank-gradient.json',
                        help='Training output JSON for linear seats')
    parser.add_argument('--output', type=Path, help='HTML file (default: data/replays/match-SEED.html)')
    parser.add_argument('--start-event', type=int, help='open the replay at this recorded decision')
    parser.add_argument('--open', action='store_true', help='Open the result in your default browser')
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64:
        parser.error('--seed must be an unsigned 64-bit integer')
    policies = Path(__file__).resolve().parents[1] / 'data/policies'
    factories = {
        'draw-discard': DrawDiscard, 'shanten': Shanten, 'ukeire': Ukeire,
        **MATCH_POLICIES,
        'discard-v1': lambda: DiscardModel.from_checkpoint(policies / 'discard_v1.json'),
        'push-fold': lambda: PushFold.from_checkpoint(policies / 'push_fold.json'),
    }
    if 'linear' in args.agents:
        try:
            weights = json.loads(args.weights.read_text(encoding='utf-8'))['weights']
            if not isinstance(weights, list) or len(weights) != 5 or not all(
                type(w) in (float, int) and math.isfinite(w) for w in weights
            ):
                raise ValueError('expected five finite numeric weights')
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f'Cannot load linear policy from {args.weights}: {exc}')
        factories['linear'] = lambda: LinearAgent(weights)
    path = (args.output or Path('data/replays') / f'match-{args.seed}.html').resolve()
    if path.suffix.lower() != '.html':
        parser.error('--output must name an .html file')
    replay = record(args.seed, [factories[a]() for a in args.agents])
    replay['agents'] = list(args.agents)
    if args.start_event is not None:
        if args.start_event not in replay['choices']:
            parser.error('--start-event must identify a recorded decision')
        replay['start_event'] = args.start_event
    write_html(replay, path)
    print(path)
    if args.open:
        webbrowser.open(path.as_uri())


if __name__ == '__main__':
    main()
