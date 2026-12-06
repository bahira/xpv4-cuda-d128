NVCC    ?= nvcc
ARCH    ?= -arch=sm_75
CFLAGS  ?= -O3

xp_d128: xp_d128.cu
	$(NVCC) $(CFLAGS) $(ARCH) $< -o $@

run: xp_d128
	./xp_d128

clean:
	rm -f xp_d128 xp_d128.exe

.PHONY: run clean
