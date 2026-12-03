CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wno-misleading-indentation
all: build/cm build/cm2 build/prep build/sa build/libmem.dylib build/vec build/libvs.dylib
build/cm: src/cm.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm
build/cm2: src/cm2.c src/tok.h ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm
build/prep: src/prep.c src/tok.h ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
build/sa: kb/sa.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lpthread
build/libmem.dylib: kb/mem.c ; @mkdir -p build ; $(CC) $(CFLAGS) -shared -o $@ $<
build/vec: kb/vec.c ; @mkdir -p build ; $(CC) $(CFLAGS) -o $@ $< -lm -lpthread
build/libvs.dylib: kb/vs.c ; @mkdir -p build ; $(CC) $(CFLAGS) -shared -o $@ $<
clean: ; rm -rf build
