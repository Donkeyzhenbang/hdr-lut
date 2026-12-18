NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_87
liblut_accel.so: lut_accel.cu
	$(NVCC) -O3 -arch=$(ARCH) --fmad=false -Xcompiler=-fPIC,-fopenmp -shared $< -o $@
