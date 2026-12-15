# Who Pays for Slow Learning? -- reproduce everything from the repository root.
#   make quickstart   closed-form result, a few seconds
#   make check        numerical checks of every proposition (a few minutes)
#   make experiments  re-run E1-E7 (about 35 minutes on a laptop)
#   make figures      paper figures + README assets from saved results
#   make paper        compile paper/main.tex (needs pdflatex)

PY ?= python3

.PHONY: all quickstart check experiments figures paper clean

all: check figures

quickstart:
	cd code && $(PY) quickstart.py

check:
	cd code && $(PY) checks.py

experiments:
	cd code && $(PY) run_e1.py && $(PY) run_e2.py && $(PY) run_e3.py && $(PY) run_e4.py \
	  && $(PY) run_e5.py && $(PY) run_e6b.py 0.25 && $(PY) run_e7.py

figures:
	cd code && $(PY) figures.py && $(PY) make_numbers.py && $(PY) make_readme_assets.py && $(PY) make_animation.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null \
	  && echo "paper/main.pdf"

clean:
	rm -rf code/__pycache__ paper/*.aux paper/*.log paper/*.out
