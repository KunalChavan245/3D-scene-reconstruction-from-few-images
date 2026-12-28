#!/usr/bin/env bash
# Build the anonymised code archive for the double-blind supplementary material.
# Takes the committed tree (git archive, so no .git history, no untracked files), drops
# paper/ (submitted separately), replaces the author's name, account and repository URL,
# then fails if any identifying string is left.
# Usage (from the repo root): bash paper/scripts/make_anon_code_zip.sh [out.zip]
set -euo pipefail
out="$(realpath -m "${1:-paper/build/anon-code.zip}")"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
git archive --format=tar --prefix=code/ HEAD | tar -x -C "$tmp"
rm -rf "$tmp/code/paper"
grep -rIlE -i "kunal|chavan|umass|amherst|KunalChavan245|kunal-laptop" "$tmp/code" | while read -r f; do
  sed -i -E \
    -e 's#https?://github\.com/KunalChavan245/3D-scene-reconstruction-from-few-images(\.git)?#ANONYMOUS_REPO_URL#g' \
    -e 's#KunalChavan245#anonymous#g' \
    -e "s#kunal-laptop#your#g" \
    -e "s#[Kk]unal Chavan#the authors#g" \
    -e "s#[Kk]unal's#the authors'#g" \
    -e "s#\b[Kk]unal\b#the authors#g" \
    -e 's#University of Massachusetts Amherst#[anonymous institution]#g' \
    -e 's#[A-Za-z0-9._%+-]+@umass\.edu#[anonymous email]#g' "$f"
done
if grep -rIn -i -E "kunal|chavan|umass|amherst" "$tmp/code"; then
  echo "identifying strings left (above); not writing $out" >&2; exit 1
fi
mkdir -p "$(dirname "$out")"; rm -f "$out"
(cd "$tmp" && zip -qr -X "$out" code)
echo "wrote $out ($(du -h "$out" | cut -f1))"
