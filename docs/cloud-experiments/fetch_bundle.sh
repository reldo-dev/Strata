#!/bin/sh
# Download the validation bundle from the fork's release, check every checksum, unpack it, and make the server's venv.
#
#   sh fetch_bundle.sh [TAG] [DEST]          default TAG validation-3c18849, DEST ~/strata-validation
#
# Needs: gh, logged in with access to reldo-dev/Strata (`gh auth login`; a draft release is visible to the fork's
# collaborators only), sha256sum, tar, xz, python3 and python3-venv (`sudo apt install python3-venv` on Ubuntu 24.04).
set -eu
REPO=reldo-dev/Strata
TAG=${1:-validation-3c18849}
DEST=${2:-$HOME/strata-validation}
mkdir -p "$DEST/dist"
cd "$DEST/dist"
ids=$(gh api "repos/$REPO/releases?per_page=100" --jq ".[] | select(.tag_name==\"$TAG\") | .assets[] | \"\(.id) \(.name)\"")
[ -n "$ids" ] || { echo "fetch_bundle: no release $TAG with assets on $REPO (logged in to gh?)" >&2; exit 1; }
echo "$ids" | while read -r id name; do
  echo "fetch_bundle: $name"
  gh api -H "Accept: application/octet-stream" "repos/$REPO/releases/assets/$id" > "$name"
done
sha256sum -c SHA256SUMS
for f in *.tar.xz; do tar -xJf "$f" -C "$DEST"; done
B=$(ls -d "$DEST"/strata-validation-*/ | head -n 1)
B=${B%/}
(cd "$B" && sha256sum --quiet -c SHA256SUMS) && echo "fetch_bundle: every file in $B matches SHA256SUMS"
python3 -m venv "$DEST/venv"
"$DEST/venv/bin/pip" install --quiet -r "$B/src/base/terminal/requirements.txt"
for e in "$B"/*/strata; do printf '%s: ' "$e"; "$e" --geometry 2>&1 | tail -n 1; done
echo "fetch_bundle: done. Next: sh $B/tools/run_validation.sh PROD_CONFIG.json CONCTEST2.py"
