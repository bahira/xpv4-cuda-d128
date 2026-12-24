NVCC    ?= nvcc
# DGX Spark (GB10, Blackwell) is sm_121 and needs CUDA >= 13.0.
# Turing/T4-era GPUs: make ARCH=-arch=sm_75
ARCH    ?= -gencode arch=compute_121,code=sm_121
CFLAGS  ?= -O3
# Chunk granularity (must divide PAGE=256); CHUNK=1 is the finest search.
CHUNK   ?= 16

xp_d128: xp_d128.cu
	$(NVCC) $(CFLAGS) $(ARCH) -DCHUNK=$(CHUNK) $< -o $@

run: xp_d128
	./xp_d128

clean:
	rm -f xp_d128 xp_d128.exe

.PHONY: run clean
