#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
    echo 'Usage: bash release/server/setup.sh DOMAIN PLAYER [PLAYER ...]' >&2
    exit 2
fi

server_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
release_dir=$(dirname "$server_dir")
repo_dir=$(dirname "$release_dir")
release_archive() {
    [ "$#" -eq 1 ] && [ -f "$1" ] && basename "$1"
}
archive=$(release_archive "$release_dir"/maj-v0.4.0-g*.zip)

# Use the exact published source and model files even as main evolves.
(cd "$release_dir" && sha256sum -c "$archive.sha256")
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
unzip -q "$release_dir/$archive" -d "$build_dir"
mv "$build_dir/maj-v0.4.0" "$build_dir/src"
cp "$server_dir/Dockerfile" "$server_dir/record_table.py" "$build_dir/"

docker compose version
docker build -t maj-recording:v0.4.0 "$build_dir"

runtime="$repo_dir/data/local/server"
mkdir -p "$runtime"
cd "$runtime"
python3 "$server_dir/configure.py" "$@"
docker compose config -q
docker compose run --rm --no-deps --entrypoint caddy gateway validate --config /etc/caddy/Caddyfile --adapter caddyfile
docker compose up -d --force-recreate --remove-orphans
docker compose ps
