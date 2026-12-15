CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O3 -march=native -Wall -Wno-misleading-indentation
.PHONY: all check-kernels clean
all: build/vec build/libvs.dylib build/libmavka.dylib
build/vec: kb/vec.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
build/libvs.dylib: kb/vs.c ; @mkdir -p build ; $(CC) $(CFLAGS) -shared -o $@ $<
build/libmavka.dylib: kb/kernels.c
	@mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -fPIC -shared -o $@ $<
check-kernels: build/libmavka.dylib
	@set -e; for mode in python c check; do \
	    echo "MAVKA_KERNELS=$$mode"; \
	    MAVKA_KERNELS=$$mode $(PYTHON) -I kb/kernels_test.py; \
	done
	$(PYTHON) -I kb/vec_test.py
	$(PYTHON) -I kb/turn_test.py
clean: ; rm -rf build
