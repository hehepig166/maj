# Release archives

Each ZIP contains a tagged source snapshot, the full set of policy and predictor files in `data/policies/`, the dependency lockfile, configuration, tests and deployment instructions. [Deployment quick start](STARTUP.md).

## v0.4.0

Choose **arena-scale-64** in **Opponent model** to play the Transformer with a learned discard-value correction. The archive includes its CPU weights and NumPy runtime dependency. New public tables start with **situational-riichi**. You can switch all three opponents and the advisor during play. Refreshing restores your selection.

## v0.3.0

New public tables start with **situational-riichi**, which builds on B0 and learns when to declare riichi or keep a quiet wait. Resumed tables use the model recorded in the save.

## v0.2.0

Play wait-value or any of the nine frozen RL opponents in a live hanchan and in offline replays. The archive includes the checkpoints, shared predictors, resumable trainer and fixed-lineup evaluator. [Playing and replay commands](../STARTUP.md)

## Naming

Use `maj-vMAJOR.MINOR.PATCH-gCOMMIT.zip`. The version matches `pyproject.toml` and the Git tag `vMAJOR.MINOR.PATCH`. `COMMIT` is the first 12 lowercase hexadecimal characters of the tagged commit. The ZIP extracts into `maj-vMAJOR.MINOR.PATCH/`.

Increment the patch for compatible fixes, the minor version for new features or models, and the major version for breaking changes. Give each published version one tag and one archive. Append `.sha256` to the full ZIP filename for its checksum file.

## Build from a tag

From the repository root on macOS or Linux, substitute the release tag in the first line. The explicit paths select the distributable files and keep local saves and earlier archives out of the ZIP.

```sh
tag=v0.4.0
commit=$(git rev-parse --verify "refs/tags/$tag^{commit}")
zip="maj-$tag-g$(printf '%.12s' "$commit").zip"
TZ=UTC git archive --format=zip --prefix="maj-$tag/" -o "release/$zip" "$commit" -- \
  README.md STARTUP.md pyproject.toml uv.lock configs data/policies data/scores maj scripts tests \
  release/README.md release/STARTUP.md release/server
(cd release && shasum -a 256 "$zip" > "$zip.sha256")
```

To verify after copying, run `shasum -a 256 -c <filename>.zip.sha256` in the directory containing both files. On Linux, `sha256sum` also supports `-c`. On Windows, compare `Get-FileHash <filename>.zip -Algorithm SHA256` with the value in the sidecar.
