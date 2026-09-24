#!/usr/bin/env bash
# Build main.pdf, then a downsampled main_review.pdf small enough to email.
#
# -dAutoRotatePages=/None is required, not optional: without it Ghostscript
# rotated the landscape suitability map to portrait on a previous run.
set -euo pipefail
cd "$(dirname "$0")"

latexmk -pdf -interaction=nonstopmode main.tex

gs -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
   -dPDFSETTINGS=/ebook \
   -dAutoRotatePages=/None \
   -dNOPAUSE -dQUIET -dBATCH \
   -sOutputFile=main_review.pdf main.pdf

printf '%-16s %s\n' "main.pdf" "$(du -h main.pdf | cut -f1)" \
                    "main_review.pdf" "$(du -h main_review.pdf | cut -f1)"
