CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wno-misleading-indentation
all: build/cm build/cm2 build/prep
build/cm: src/cm.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm
build/cm2: src/cm2.c src/tok.h ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm
build/prep: src/prep.c src/tok.h ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
clean: ; rm -rf build
