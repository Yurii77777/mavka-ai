CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3 -march=native -Wall -Wno-misleading-indentation
.PHONY: all check check-kernels clean
all: build/vec build/libvs.dylib build/libmavka.dylib
build/vec: kb/vec.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
build/libvs.dylib: kb/vs.c ; @mkdir -p build ; $(CC) $(CFLAGS) -shared -o $@ $<
build/libmavka.dylib: kb/kernels.c
	@mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -fPIC -shared -o $@ $<
check: check-kernels build/libvs.dylib
	$(PYTHON) -I lang/guard.py
	@set -e; for test in kb/session.py kb/own.py kb/talk.py lang/uk/utter.py kb/compose.py \
	    kb/alignment_test.py kb/dynamics_test.py kb/game_test.py kb/portrait_test.py; do \
	    $(PYTHON) -I "$$test"; \
	done
	$(PYTHON) -I -m unittest discover -s teacher -p '*_test.py'
	$(PYTHON) -I serve/serve_test.py
check-kernels: build/libmavka.dylib
	@set -e; for mode in python c check; do \
	    echo "MAVKA_KERNELS=$$mode"; \
	    MAVKA_KERNELS=$$mode $(PYTHON) -I kb/kernels_test.py; \
	done
	$(PYTHON) -I kb/vec_test.py
	$(PYTHON) -I kb/turn_test.py
clean: ; rm -rf build
