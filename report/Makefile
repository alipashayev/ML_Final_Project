# Build report.pdf from report.tex.
#   make          generate tables/numbers from results/tables/*.csv, then build the PDF
#   make check    verify that every number in the report matches the result files
#   make clean    remove LaTeX build files
# Requires pdflatex (texlive) and the project venv (../venv) with results already produced
# by `python -m src.run_all`.

PY ?= ../venv/bin/python
LATEX = pdflatex -interaction=nonstopmode -halt-on-error

all: report.pdf

generated: FORCE
	cd .. && $(abspath $(PY)) -m src.report_assets

report.pdf: report.tex generated
	$(LATEX) report.tex > /dev/null
	$(LATEX) report.tex > /dev/null
	@pdfinfo report.pdf 2>/dev/null | grep Pages || true

check:
	cd .. && $(abspath $(PY)) -m src.check_report_numbers

clean:
	rm -f *.aux *.log *.out *.toc

FORCE:
.PHONY: all generated check clean FORCE
