"""Serve the v0.4.0 game under /mahjong/ behind a buffering reverse proxy."""
import argparse
from functools import lru_cache
from hashlib import sha256
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from importlib.resources import files
import json
from pathlib import Path
import re
import secrets
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

from maj.call_policy import MATCH_POLICIES
from maj.replay import replay_html, viewer_bundle
from record_table import RecordingTable

PREFIX = "/mahjong/"
DEFAULT_POLICY = "situational-riichi"
ASSETS = {
    "": ("table.html", "text/html; charset=utf-8"),
    **{name: (name, "text/css") for name in
       ("table.css", "policy_scores.css", "winning_discard.css")},
    **{name: (name, "text/javascript") for name in ("table.js", "policy_scores.js")},
    "tiles.png": ("assets/tiles.png", "image/png"),
    "tile-art.txt": ("assets/tile-art.txt", "text/plain; charset=utf-8"),
}


@lru_cache(maxsize=None)
def asset(name):
    if name == "viewer.js":
        return viewer_bundle(), [("Content-Type", "text/javascript"), ("Content-Encoding", "gzip")]
    filename, mime = ASSETS[name]
    data = files("maj").joinpath(filename).read_bytes()
    if filename == "table.html":
        data = data.replace(b'href="/', b'href="').replace(b'src="/', b'src="')
        data = data.replace(b'</select>', '</select><button type="button" class="control" id="abandon" hidden>Start a new match</button>'.encode())
        data = data.replace(b'<footer>', '<footer><span>This site records moves and completed matches. Return in the same browser to resume.</span>'.encode())
    elif filename == "table.js":
        data = data.replace(b"post('/", b"post('").replace(b"fetch('/", b"fetch('")
        data = data.replace(b'displayedState = s;', b"displayedState = s; el('abandon').hidden = s.done;")
        data += """
el('abandon').onclick = () => {
  if (busy || !state || state.done) return;
  if (!window.confirm('Leave this match and start a new one against situational-riichi? Your moves so far will be saved.')) return;
  if (playing) finishPlayback();
  post('new', {abandon: true});
};
""".encode()
    elif filename == "table.css":
        data = data.replace(b"url('/tiles.png')", b"url('tiles.png')")
    return data, [("Content-Type", mime)]


def browser_key(raw):
    cookie = SimpleCookie()
    try:
        cookie.load(raw)
    except CookieError:
        return None
    entry = cookie.get("maj_table")
    if entry and re.fullmatch(r"[0-9a-f]{64}", entry.value):
        return entry.value


def table_request(table, save, name, env):
    method = env["REQUEST_METHOD"]
    if method == "GET" and name == "state":
        return 200, dict(table.state(), models=list(MATCH_POLICIES))
    if method == "GET" and name == "replay":
        if not table.game.done():
            return 409, {"error": "Finish the match to open its replay."}
        return 200, replay_html(table.finished_replay()).encode()
    if method == "GET" and name == "policy-choices":
        q = parse_qs(env.get("QUERY_STRING", ""), max_num_fields=8)
        if q.get("id") != [table.id]:
            return 409, {"error": "The match has changed."}
        events = q.get("event", [])
        if len(events) > 3 or any(not re.fullmatch(r"[0-9]{1,9}", x) for x in events):
            raise ValueError("Invalid decision.")
        return 200, {x: table.policy_history[int(x)] for x in events if int(x) in table.policy_history}
    if method != "POST" or name not in ("move", "next", "model", "new"):
        return 404, {}
    size = int(env.get("CONTENT_LENGTH") or "0")
    if not 0 < size < 1024 or env.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
        return 400, {"error": "Expected a small JSON move request."}
    data = json.loads(env["wsgi.input"].read(size))
    if not isinstance(data, dict) or data.get("id") != table.id or data.get("revision") != table.revision:
        return 409, {"error": "The table has moved. Refresh to resume."}
    frames = []
    if name == "new":
        if not table.game.done() and data.get("abandon") is not True:
            raise ValueError("Confirm abandoning the current match first.")
        if table.game.done() and table.review is not None:
            raise ValueError("View the final standings first.")
        # Each accepted action already has a match-specific save. Starting a
        # fresh table only changes which save this browser resumes.
        table = RecordingTable(secrets.randbits(64), DEFAULT_POLICY)
    elif name == "model":
        table.switch_policy(data["policy"])
    elif name == "next":
        table.next_hand(ai_frames=frames)
    else:
        table.choose(data["action"], ai_frames=frames)
    table.save(save)
    return 200, dict(table.state(), ai_frames=frames)


def application(root, origin):
    # One WSGI worker serializes moves. Evicted tables are restored from disk.
    @lru_cache(maxsize=3)
    def load(save):
        return RecordingTable.load(save)

    def dispatch(env):
        path = env["PATH_INFO"]
        method = env["REQUEST_METHOD"]
        if not path.startswith(PREFIX):
            return 404, {}, []
        name = path[len(PREFIX):]
        if method == "GET" and (name in ASSETS or name == "viewer.js"):
            body, headers = asset(name)
            return 200, body, headers
        if method == "POST" and env.get("HTTP_ORIGIN") != origin:
            return 403, {}, []
        if name not in ("state", "policy-choices", "replay", "new", "model", "next", "move"):
            return 404, {}, []
        key = browser_key(env.get("HTTP_COOKIE", ""))
        def path_for(token):
            return root / sha256(token.encode()).hexdigest() / "current.json"
        save = path_for(key) if key else None
        headers = []
        if save is None or not save.is_file():
            if (method, name) != ("GET", "state"):
                return 409, {"error": "Open the table to start a session."}, []
            key = secrets.token_hex(32)
            save = path_for(key)
            RecordingTable(secrets.randbits(64), DEFAULT_POLICY).save(save)
            secure = "; Secure" if origin.startswith("https://") else ""
            headers.append(("Set-Cookie", f"maj_table={key}; Path={PREFIX}; HttpOnly; SameSite=Strict; Max-Age=31536000{secure}"))
        try:
            status, body = table_request(load(save), save, name, env)
        except (ValueError, KeyError, TypeError) as exc:
            return 400, {"error": str(exc)}, headers
        except Exception:
            load.cache_clear()
            raise
        if name == "new" and status == 200:
            load.cache_clear()
        if name == "replay" and isinstance(body, bytes):
            headers.append(("Content-Type", "text/html; charset=utf-8"))
        return status, body, headers

    def app(env, start_response):
        status, body, headers = dispatch(env)
        if not isinstance(body, bytes):
            body = json.dumps(body, separators=(",", ":")).encode()
            headers = [*headers, ("Content-Type", "application/json")]
        start_response(f"{status} {HTTPStatus(status).phrase}", [*headers, ("Cache-Control", "no-store"),
                       ("Content-Length", str(len(body)))])
        return [body]
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--origin", required=True)
    p.add_argument("--port", type=int, default=18765)
    args = p.parse_args()
    with make_server("127.0.0.1", args.port, application(args.records, args.origin)) as server:
        server.serve_forever()
