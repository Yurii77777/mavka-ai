CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wno-misleading-indentation
all: build/vec build/libvs.dylib
build/vec: kb/vec.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
build/libvs.dylib: kb/vs.c ; @mkdir -p build ; $(CC) $(CFLAGS) -shared -o $@ $<
clean: ; rm -rf build
