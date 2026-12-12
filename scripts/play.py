"""Serve a human-versus-AI table on localhost. Refreshing resumes the same match."""

import argparse
import json
import secrets
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import webbrowser

from maj.call_policy import DEFAULT_OPPONENT, MATCH_POLICIES
from maj.replay import replay_html, viewer_bundle
from maj.table import Table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--save', type=Path, default=Path('data/local/table.json'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        '--policy',
        choices=MATCH_POLICIES,
        default=DEFAULT_OPPONENT,
        help='Initial opponent for a fresh table. Resumed games use the saved model.',
    )
    selection.add_argument('--arena-checkpoint', type=Path, metavar='FILE',
                           help='Load a trained arena discard checkpoint as the initial opponent.')
    selection.add_argument('--push-checkpoint', type=Path, metavar='FILE',
                           help='Load a trained push and wait-value JSON checkpoint.')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if args.push_checkpoint:
        from maj.push_value import PushValue
        checkpoint = args.push_checkpoint
        if not checkpoint.is_file():
            parser.error(f'Checkpoint does not exist: {checkpoint}')
        args.policy = 'push-' + checkpoint.stem
        MATCH_POLICIES[args.policy] = partial(PushValue, json.loads(checkpoint.read_text()))
    if args.arena_checkpoint:
        checkpoint = args.arena_checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f'Checkpoint does not exist: {checkpoint}')
        try:
            import torch
            from maj.arena_discard import ArenaDiscard
        except ImportError as exc:
            parser.error(f'Arena checkpoint dependencies are unavailable: {exc}')
        torch.set_num_threads(1)
        args.policy = 'arena-' + checkpoint.stem
        MATCH_POLICIES[args.policy] = partial(ArenaDiscard, checkpoint)
    table = (
        Table.load(args.save) if args.save.exists() else Table(secrets.randbits(64), args.policy)
    )
    table_lock = Lock()
    package = files('maj')
    assets = {
        '/': ('table.html', 'text/html; charset=utf-8'),
        '/table.css': ('table.css', 'text/css; charset=utf-8'),
        '/winning_discard.css': ('winning_discard.css', 'text/css; charset=utf-8'),
        '/table.js': ('table.js', 'text/javascript; charset=utf-8'),
        '/policy_scores.js': ('policy_scores.js', 'text/javascript; charset=utf-8'),
        '/policy_scores.css': ('policy_scores.css', 'text/css; charset=utf-8'),
        '/tiles.png': ('assets/tiles.png', 'image/png'),
        '/tile-art.txt': ('assets/tile-art.txt', 'text/plain; charset=utf-8'),
    }

    def apply_move(path, data):
        nonlocal table
        if data['id'] != table.id or data['revision'] != table.revision:
            return 409, {'error': 'The table has moved. Refresh to resume.'}
        ai_frames = []
        if path == '/new':
            if not table.game.done() or table.review is not None:
                raise ValueError('Finish the current match first.')
            table = Table(secrets.randbits(64), table.policy)
        elif path == '/model':
            table.switch_policy(data['policy'])
        elif path == '/next':
            table.next_hand(ai_frames=ai_frames)
        else:
            table.choose(data['action'], ai_frames=ai_frames)
        table.save(args.save)
        return 200, {**table.state(), 'ai_frames': ai_frames}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, content='application/json', encoding=None):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', content)
            if encoding:
                self.send_header('Content-Encoding', encoding)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/viewer.js':
                self.reply(200, viewer_bundle(), 'text/javascript', 'gzip')
            elif self.path in assets:
                filename, mime = assets[self.path]
                self.reply(200, package.joinpath(filename).read_bytes(), mime)
            elif self.path == '/replay':
                with table_lock:
                    replay = table.finished_replay() if table.game.done() else None
                if replay is None:
                    return self.reply(409, {'error': 'Finish the match to open its replay.'})
                self.reply(200, replay_html(replay).encode(), 'text/html; charset=utf-8')
            elif self.path == '/state':
                with table_lock:
                    state = table.state()
                self.reply(200, dict(state, models=list(MATCH_POLICIES)))
            elif urlsplit(self.path).path == '/policy-choices':
                query = parse_qs(urlsplit(self.path).query)
                requested = query.get('event', [])
                if len(requested) > 3 or any(not key.isascii() or not key.isdigit() or len(key) > 9
                                             for key in requested):
                    return self.reply(400, {'error': 'Invalid decision.'})
                with table_lock:
                    choices = {key: table.policy_history[int(key)] for key in requested
                               if int(key) in table.policy_history} if query.get('id') == [table.id] else None
                if choices is None:
                    return self.reply(409, {'error': 'The match has changed.'})
                self.reply(200, choices)
            else:
                self.reply(404, {})

        def do_POST(self):
            if (
                self.headers.get('Origin', address) != address
                or self.headers.get('Host') != address[7:]
            ):
                return self.reply(403, {})
            if (
                self.path not in ('/move', '/next', '/new', '/model')
                or self.headers.get_content_type() != 'application/json'
            ):
                return self.reply(400, {})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size < 1024:
                    raise ValueError('Invalid move request.')
                data = json.loads(self.rfile.read(size))
                with table_lock:
                    status, result = apply_move(self.path, data)
            except (KeyError, ValueError, TypeError) as exc:
                return self.reply(400, {'error': str(exc)})
            self.reply(status, result)

        def log_message(self, fmt, *values):
            pass

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        address = f'http://127.0.0.1:{server.server_port}'
        table.save(args.save)
        print(address, flush=True)
        if args.open:
            webbrowser.open(address)
        server.serve_forever()


if __name__ == '__main__':
    main()
