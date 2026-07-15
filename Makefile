OPENCV_PKG ?= opencv4
OPENCV_PREFIX ?= ./.deps/opencv-local

ifeq ($(shell pkg-config --exists $(OPENCV_PKG) >/dev/null 2>&1 && echo yes),yes)
OPENCV_CFLAGS := $(shell pkg-config --cflags $(OPENCV_PKG))
OPENCV_LIBS := $(shell pkg-config --libs $(OPENCV_PKG))
else
OPENCV_CFLAGS := -I$(OPENCV_PREFIX)/include/opencv4
OPENCV_LIBS := -L$(OPENCV_PREFIX)/lib64 -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
endif

CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17
NVCCFLAGS ?= -O3 -std=c++17 -x cu

RUNTIME_LD_PATH ?= $(OPENCV_PREFIX)/lib64
ARGS ?=

BINS = \
	add_noise \
	seq \
	seq_opencv \
	cuda \
	cuda_opencv \
	cuda_shared_mem \
	cuda_shared_streams \
	cuda_shared_streams_combined

.PHONY: all rgb run_add_noise run_seq run_seq_opencv run_cuda run_cuda_opencv run_cuda_shared_mem run_cuda_shared_streams run_cuda_shared_streams_combined clean

all: rgb

rgb: $(BINS)

add_noise: add_noise.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

seq: seq.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

seq_opencv: seq_opencv.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

cuda: cuda.cpp
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

cuda_opencv: cuda_opencv.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

cuda_shared_mem: cuda_shared_mem.cpp
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

cuda_shared_streams: cuda_shared_streams.cpp
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

cuda_shared_streams_combined: cuda_shared_streams_combined.cpp
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp $< -o $@ $(OPENCV_CFLAGS) $(OPENCV_LIBS)

run_add_noise: add_noise
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./add_noise $(ARGS)

run_seq: seq
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./seq $(ARGS)

run_seq_opencv: seq_opencv
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./seq_opencv $(ARGS)

run_cuda: cuda
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./cuda $(ARGS)

run_cuda_opencv: cuda_opencv
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./cuda_opencv $(ARGS)

run_cuda_shared_mem: cuda_shared_mem
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./cuda_shared_mem $(ARGS)

run_cuda_shared_streams: cuda_shared_streams
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./cuda_shared_streams $(ARGS)

run_cuda_shared_streams_combined: cuda_shared_streams_combined
	LD_LIBRARY_PATH=$(RUNTIME_LD_PATH):$$LD_LIBRARY_PATH ./cuda_shared_streams_combined $(ARGS)

clean:
	rm -f $(BINS) *~ *.x
