# Reproduce all results.  Outputs go to results/, report/ and figures/ (see README).
PY ?= python

SYN  = scripts/synthetic
GHCN = scripts/ghcn

.PHONY: all synthetic ghcn data clean

all: synthetic ghcn

synthetic:
	$(PY) $(SYN)/1_experiments.py
	$(PY) $(SYN)/2_validate.py
	$(PY) $(SYN)/3_tables.py
	$(PY) $(SYN)/4_figures.py
	$(PY) $(SYN)/5_seeds.py

ghcn:
	$(PY) $(GHCN)/1_experiments.py
	$(PY) $(GHCN)/2_adaptive_amplitude.py
	$(PY) $(GHCN)/3_adaptive_amplitude_context.py
	$(PY) $(GHCN)/4_tables.py
	$(PY) $(GHCN)/5_validate.py
	$(PY) $(GHCN)/6_seeds.py
	$(PY) $(GHCN)/7_figures.py

# Download and extract the latest GHCN-M v4 TAVG release into data/ghcn
data:
	mkdir -p data/ghcn
	curl -L -o data/ghcn/qcu.tar.gz https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcu.tar.gz
	curl -L -o data/ghcn/qcf.tar.gz https://www.ncei.noaa.gov/pub/data/ghcn/v4/ghcnm.tavg.latest.qcf.tar.gz
	tar -xzf data/ghcn/qcu.tar.gz -C data/ghcn
	tar -xzf data/ghcn/qcf.tar.gz -C data/ghcn

clean:
	rm -rf results figures report
