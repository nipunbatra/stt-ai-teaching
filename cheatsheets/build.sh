#!/usr/bin/env bash
# Build every cheatsheet to cheatsheets/pdf/ and report page counts (target: 2-4 A4 pages).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p cheatsheets/pdf
for src in cheatsheets/week*.typ; do
  out="cheatsheets/pdf/$(basename "$src" .typ).pdf"
  typst compile --root . "$src" "$out"
  printf '%-55s %s pages\n' "$out" "$(pdfinfo "$out" | awk '/^Pages/{print $2}')"
done
