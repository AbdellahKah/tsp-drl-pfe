#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
OUT="$(mktemp -d "$ROOT/build-v1.3.XXXXXX")"
# Keep the original submitted PDF and archived bibliography untouched.
cp main.tex main.bbl references.bib "$OUT/"
cp -a images logos "$OUT/"
cd "$OUT"
command -v pdflatex >/dev/null
command -v makeindex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.log
if [[ "${1:-}" == "--bibtex" ]]; then
    command -v bibtex >/dev/null
    bibtex main > bibtex-build.log
fi
if [[ -s main.nlo ]]; then
    makeindex main.nlo -s nomencl.ist -o main.nls > nomenclature-build.log 2>&1
fi
for pass in 2 3 4; do
    pdflatex -interaction=nonstopmode -halt-on-error main.tex > "pass${pass}.log"
done
if grep -E 'undefined (references|citations)|Citation .*undefined|Reference .*undefined|There were undefined|^!' main.log; then
    echo "Unresolved compilation diagnostics: $OUT/main.log" >&2
    exit 1
fi
printf 'Compiled PDF: %s\nOriginal submitted PDF unchanged: %s\n' "$OUT/main.pdf" "$ROOT/main.pdf"
