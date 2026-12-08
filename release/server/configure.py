"""Generate an invite-only site and a private table for each named player."""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain")
    parser.add_argument("players", nargs="+")
    args = parser.parse_args()
    if len(args.domain) > 253 or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                                         for label in args.domain.split(".")) or "." not in args.domain:
        parser.error("use a lowercase DNS name without a scheme or port")
    if len(set(args.players)) != len(args.players) or len(args.players) > 100 or any(
            not re.fullmatch(r"[a-z][a-z0-9-]{0,30}", p) for p in args.players):
        parser.error("supply distinct lowercase player IDs, e.g. alice bob (up to 100)")
    uid = os.getuid() or 65532
    gid = os.getgid() or 65532
    os.umask(0o077)
    services = {"gateway": {"image": "caddy:2-alpine", "restart": "unless-stopped",
                            "ports": ["80:80", "443:443"],
                            "volumes": ["./Caddyfile:/etc/caddy/Caddyfile:ro",
                                        "tls:/data", "caddy_config:/config"]}}
    users, routes = [], []
    for i, player in enumerate(args.players, 1):
        password = getpass.getpass(f"Set the site password for {player}: ")
        if not password or password != getpass.getpass("Confirm: "):
            parser.error("empty or mismatched password")
        hashed = subprocess.run(["docker", "run", "--rm", "-i", "caddy:2-alpine", "caddy",
                                 "hash-password"], input=password, text=True,
                                check=True, stdout=subprocess.PIPE).stdout.strip()
        if not re.fullmatch(r"\$2[aby]\$\d\d\$[./A-Za-z0-9]{53}", hashed):
            parser.error("unexpected password hash from Caddy")
        port = 9100 + i
        records = Path("records", player)
        records.mkdir(parents=True, exist_ok=True)
        if os.getuid() == 0:
            os.chown(records, uid, gid)
        users.append(f"            {player} {hashed}")
        routes.extend([f"        @user{i} vars {{http.auth.user.id}} {player}",
                       f"        reverse_proxy @user{i} 127.0.0.1:{port} {{",
                       f"            header_up Host 127.0.0.1:{port}",
                       f"            header_up Origin http://127.0.0.1:{port}",
                       "            header_up -Authorization", "        }"])
        services[f"table-{player}"] = {
            "image": "maj-recording:v0.3.0", "restart": "unless-stopped",
            "network_mode": "service:gateway", "user": f"{uid}:{gid}",
            "volumes": [f"./records/{player}:/records"],
            "command": ["--port", str(port), "--save", "/records/current.json",
                        "--policy", "situational-riichi"]}
    caddy = [f"{args.domain} {{", "    route {", "        @wrongOrigin {", "            method POST",
             f"            not header Origin https://{args.domain}", "        }",
             "        respond @wrongOrigin 403", "        basic_auth {", *users, "        }",
             *routes, "        respond 403", "    }", "}"]
    for filename, data in [("Caddyfile", "\n".join(caddy)),
                           ("compose.yaml", json.dumps({"name": "maj-server", "services": services, "volumes": {
                               "tls": {}, "caddy_config": {}}}, indent=2))]:
        tmp = Path(filename + ".tmp")
        tmp.write_text(data + "\n", encoding="utf-8")
        tmp.replace(filename)
    print("Created Caddyfile and compose.yaml. Player records live in ./records/.")


if __name__ == "__main__":
    main()
