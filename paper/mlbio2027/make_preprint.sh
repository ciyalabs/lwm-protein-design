#!/bin/sh
# Build the public preprint (arXiv / bioRxiv) from the same source as the
# anonymous submission. Writes preprint.pdf; paper.pdf is left untouched.
set -e
cd "$(dirname "$0")"
for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode -jobname=preprint \
        '\def\preprintbuild{}\input{paper.tex}' >/dev/null
    [ "$pass" = 1 ] && bibtex preprint >/dev/null
done
echo "preprint.pdf written"
