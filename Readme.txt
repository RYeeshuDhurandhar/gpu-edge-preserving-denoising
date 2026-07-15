Fast Edge-Preserving Image Denoising on GPU
============================================

A study of image denoising implementations ranging from sequential CPU
baselines to optimized CUDA GPU versions with shared memory and streams.

Image Dataset
------------

Please download the dataset from the following link, and store it in a folder called img/original with the folder name as 4k_100.
https://www.kaggle.com/datasets/evgeniumakov/images4k
Note that we only downloaded the first 100 in this dataset, and subsequently only used the first 50.
This is what add_noise uses as input to create the noised images which we apply the filtering on.

REQUIREMENTS
------------
- g++ with C++17 support
- NVIDIA CUDA Toolkit (nvcc)
- OpenCV 4
- OpenMP (for stream-based CUDA variants)


BUILDING
--------
Build all binaries:
    make

Build a specific variant:
    make cuda_shared_streams_combined

Clean all binaries:
    make clean


VARIANTS
--------
add_noise                        - Code to just read in images and add noise. Does not do any filtering at all.

seq                         - Sequential CPU denoising (g++)
seq_opencv                  - Sequential CPU with OpenCV (g++)
cuda                        - Basic CUDA implementation (nvcc)
cuda_opencv                 - CUDA with OpenCV I/O (g++)
cuda_shared_mem             - CUDA with shared memory (nvcc)
cuda_shared_streams         - CUDA shared memory + streams (nvcc + OpenMP)


RUNNING
-------
Use the run_* targets to run a binary with the correct library path:

    make run_cuda_shared_streams ARGS="input.png output.png"

Available run targets:
    run_add_noise

    run_seq
    run_seq_opencv
    run_cuda
    run_cuda_opencv
    run_cuda_shared_mem
    run_cuda_shared_streams
    run_cuda_shared_streams_combined


OPENCV SETUP
------------
OpenCV is auto-detected via pkg-config. If not found system-wide, it falls
back to a local install at ./.deps/opencv-local. You can override this:

    make OPENCV_PREFIX=/path/to/opencv-local


COMPILER FLAG OVERRIDES
-----------------------
CXX         C++ compiler          (default: g++)
NVCC        CUDA compiler         (default: nvcc)
CXXFLAGS    C++ flags             (default: -O3 -std=c++17)
NVCCFLAGS   CUDA flags            (default: -O3 -std=c++17 -x cu)

Example:
    make CXXFLAGS="-O2 -std=c++17 -g"