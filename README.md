# Fast Edge-Preserving Image Denoising on GPU

An optimized CUDA implementation of **bilateral filtering** for edge-preserving image denoising, built up incrementally from a sequential CPU baseline to a shared-memory, multi-stream, heterogeneous GPU pipeline. On a Tesla T4, the fastest variant here is **~2.5× faster than OpenCV's GPU (OpenCL) bilateral filter**, evaluated on 50 4K images from the [Kaggle Images4K dataset](https://www.kaggle.com/datasets/evgeniumakov/images4k).

This was originally a course project (Carnegie Mellon University); the full writeup — algorithm derivation, parallelism analysis, and benchmarks — is in [`report.pdf`](./report.pdf). This README summarizes that report and documents how to build and run the code.

**Authors:** R Yeeshu Dhurandhar, Naren Vilva, Rahul Krishna Veerapandian

---

## What is bilateral filtering?

Bilateral filtering denoises an image while keeping edges sharp. Unlike a plain averaging/Gaussian blur, each neighboring pixel `q` contributes to the output at pixel `p` based on **two** factors instead of one:

- **Spatial closeness** — how near `q` is to `p`
- **Range similarity** — how similar `q`'s intensity/color is to `p`'s

$$I_{out}(p) = \frac{1}{W_p} \sum_{q \in \Omega} I(q)\, f_s(\lVert p-q \rVert)\, f_r(\lVert I(p) - I(q) \rVert)$$

$$W_p = \sum_{q \in \Omega} f_s(\lVert p-q \rVert)\, f_r(\lVert I(p) - I(q) \rVert)$$

$$f_s(\lVert p-q \rVert) = \exp\left(-\frac{\lVert p-q \rVert^2}{2\sigma_s^2}\right), \qquad f_r(\lVert I(p)-I(q) \rVert) = \exp\left(-\frac{\lVert I(p)-I(q) \rVert^2}{2\sigma_r^2}\right)$$

Because pixels on opposite sides of an edge usually have very different intensities, the range term `f_r` down-weights them, so edges don't get smeared together the way they would with a plain blur. `σ_s` controls the spatial extent of the filter, `σ_r` controls how much intensity difference is tolerated. See `report.pdf` (Section I / Appendix A) for the full derivation, including the RGB distance term.

---

## Implementations

Each variant below is a standalone binary that reads noised images, denoises them, and reports timing + quality metrics (MSE, PSNR, SSIM) against the clean originals.

| Binary | Source | Description |
|---|---|---|
| `add_noise` | `add_noise.cpp` | Adds Gaussian noise (σ=15) to the clean dataset to produce the noised inputs used by every other binary. Does no filtering. |
| `seq` | `seq.cpp` | Hand-written sequential CPU bilateral filter (naive triple loop). |
| `seq_opencv` | `seq_opencv.cpp` | Sequential CPU baseline using `cv::bilateralFilter` directly. |
| `cuda_opencv` | `cuda_opencv.cpp` | OpenCV's bilateral filter run through the OpenCL/GPU path (`cv::UMat`). Used as the GPU baseline to beat. |
| `cuda` | `cuda.cpp` | Custom CUDA kernel, one thread per output pixel, precomputed spatial kernel in `__constant__` memory, global-memory reads for neighbors. |
| `cuda_shared_mem` | `cuda_shared_mem.cpp` | Adds shared-memory tiling: each thread block cooperatively loads its 16×16 tile plus halo region into shared memory before filtering, cutting redundant global memory reads. |
| `cuda_shared_streams` | `cuda_shared_streams.cpp` | The full optimized pipeline: shared-memory tiled kernel + one CUDA stream per RGB channel (overlapping H2D/kernel/D2H across channels) + CPU-side metric computation offloaded to OpenMP tasks so it overlaps with GPU work on the next image. This is the **"GPU (Shared Memory + Heterogeneous Compute)"** variant that the report benchmarks as the fastest. |

### Key optimizations (see `report.pdf` for full analysis)

- **Spatial-kernel precomputation** — the spatial term `f_s` only depends on relative pixel distance, so it's computed once on the CPU and uploaded to GPU `__constant__` memory, leaving only the range term `f_r` to be computed per pixel pair at filter time.
- **One thread per output pixel** — output pixels are independent, so a 1:1 thread-to-pixel mapping is used; multi-pixel-per-thread was found to increase shared-memory bank conflicts.
- **16×16 thread blocks** — square blocks minimize the input pixels needed per output pixel (vs. rectangular blocks); 16×16 was chosen empirically over 24×24 and 32×32 after register-pressure vs. spatial-locality tradeoffs turned out to roughly cancel out (~220 ms/image across all three, see report Table III).
- **Shared-memory tiling with halo pixels** — each block loads a `(16+2R)×(16+2R)` tile (where `R` is the filter radius) into shared memory once, reused by every thread in the block, avoiding redundant global memory traffic.
- **Per-channel CUDA streams** — R, G, B channels are filtered on independent streams so H2D transfer, kernel execution, and D2H transfer for one channel overlap with another channel's work, instead of running the three channels back-to-back.
- **Heterogeneous compute (CPU/GPU overlap)** — MSE/PSNR/SSIM computation for a finished image is dispatched as an OpenMP task on the CPU so it runs concurrently with GPU filtering of the *next* image, instead of blocking the pipeline.

### Measured results (Tesla T4, 50× 4K images, σ_noise=15)

- The shared-memory + heterogeneous-compute variant (`cuda_shared_streams`) is the fastest of all implementations tested, and is **~2.5× faster** than `cv::bilateralFilter` running on OpenCV's OpenCL/GPU path (`cuda_opencv`).
- Achieved throughput is ~347.6 GFLOP/s vs. a theoretical peak of 8.1 TFLOP/s on the T4 (~4.3% of peak) — the report's "Next Steps" section discusses using Nsight Compute to chase down the remaining bottleneck (likely memory access patterns / occupancy / the per-pixel `exp()` calls in the range kernel).
- Full timing charts, the block-size sensitivity study, and the H2D/kernel/D2H time breakdown are in `report.pdf` (Section III).

---

## Repository structure

```
.
├── add_noise.cpp             # Generates noised dataset from clean images
├── seq.cpp                   # Sequential CPU bilateral filter (custom)
├── seq_opencv.cpp            # Sequential CPU bilateral filter (OpenCV)
├── cuda.cpp                  # Basic CUDA bilateral filter
├── cuda_opencv.cpp           # OpenCV bilateral filter on OpenCL/GPU (baseline to beat)
├── cuda_shared_mem.cpp       # CUDA + shared memory tiling
├── cuda_shared_streams.cpp   # CUDA + shared memory + streams + heterogeneous compute (fastest)
├── Makefile                  # Build/run targets for all variants
├── report.pdf                # Full writeup: algorithm, parallelism analysis, benchmarks
└── img/                      # Not included — see Dataset setup below
    ├── original/4k_100/      # Clean input images (you provide)
    ├── noised/4k_100/        # Generated by `add_noise`
    └── output/4k_100/        # Denoised output, generated by each filter binary
```

---

## Requirements

- `g++` with C++17 support
- NVIDIA CUDA Toolkit (`nvcc`) — CUDA 11.2+ recommended (`cuda_shared_streams.cpp` uses `cudaMallocAsync`/`cudaFreeAsync`)
- An NVIDIA GPU (the report's benchmarks were collected on a Tesla T4; the CUDA binaries won't run without a CUDA-capable GPU)
- OpenCV 4 (with OpenCL support enabled, for the `cuda_opencv` baseline)
- OpenMP (for `cuda_shared_streams`, used to overlap CPU metric computation with GPU work)

## Dataset setup

1. Download the first 100 images from [Kaggle: Images4K](https://www.kaggle.com/datasets/evgeniumakov/images4k) (only the first 50 are actually used).
2. Place them at `img/original/4k_100/`.
3. Generate the noised versions (additive Gaussian noise, σ=15) that every filtering binary reads as input:

   ```bash
   make run_add_noise
   ```

   This creates `img/noised/4k_100/` from `img/original/4k_100/`.

## Building

Build every binary:

```bash
make
```

Build one variant only:

```bash
make cuda_shared_streams
```

Clean binaries:

```bash
make clean
```

**OpenCV detection:** OpenCV is located via `pkg-config` (`opencv4`) automatically. If it's not found system-wide, the Makefile falls back to `./.deps/opencv-local`. You can point it elsewhere explicitly:

```bash
make OPENCV_PREFIX=/path/to/opencv-local
```

**Compiler/flag overrides:**

| Variable | Default | Purpose |
|---|---|---|
| `CXX` | `g++` | C++ compiler |
| `NVCC` | `nvcc` | CUDA compiler |
| `CXXFLAGS` | `-O3 -std=c++17` | C++ compile flags |
| `NVCCFLAGS` | `-O3 -std=c++17 -x cu` | CUDA compile flags |

```bash
make CXXFLAGS="-O2 -std=c++17 -g"
```

## Running

Each binary optionally takes `kernel_radius sigma_spatial sigma_range` (defaults: `5 3.0 30.0`), and reads from/writes to the `img/{noised,original,output}/4k_100/` folders described above. Use the `run_*` targets so the OpenCV shared library path is set correctly:

```bash
make run_cuda_shared_streams
make run_cuda_shared_streams ARGS="7 4.0 25.0"   # custom kernel_radius, sigma_spatial, sigma_range
```

Available run targets:

```
run_add_noise
run_seq
run_seq_opencv
run_cuda
run_cuda_opencv
run_cuda_shared_mem
run_cuda_shared_streams
```

Each run prints, across all processed images: total program time, and average MSE/PSNR/SSIM for both the noisy input and the filtered output (so you can see the denoising improvement directly), plus a filter-time breakdown where applicable.

**Runtime library path override:**

```
RUNTIME_LD_PATH   Default: $(OPENCV_PREFIX)/lib64
```

---

## Test machine (from `report.pdf`, Appendix B)

| | |
|---|---|
| Hostname | `ece020.ece.local.cmu.edu` |
| GPU | NVIDIA Tesla T4 (Turing, TU104-based data-center variant) |
| SMs | 40 |
| CUDA cores | 2560 (40 SMs × 64 FP32 cores/SM) |
| Tensor cores | 320 |
| Peak FP32 | 8.141 TFLOPS |
| GPU memory | 16 GB GDDR6 (15,360 MiB usable) |

## Next steps (from the report)

- Profile with Nsight Compute to find the remaining gap to peak FLOPS (memory access patterns, occupancy, register pressure, or the per-pixel `exp()` calls in the range kernel).
- Explore approximate bilateral filtering (range-kernel lookup tables, quantized intensity differences) to cut compute while preserving quality.
- Multi-image-concurrent processing didn't help at 4K resolution (GPU is compute-bound, not transfer-bound at that image size), but may help for smaller images or smaller filter kernels where memory transfer dominates.

## Team contributions

All three authors contributed equally across algorithm design, kernel implementation, and analysis, developed collaboratively through joint brainstorming sessions.