/**
 * @file cuda_shared_streams.cpp
 * @brief Performs bilateral image denoising using CUDA shared memory,
 *        CUDA streams, and OpenMP tasks.
 *
 * The program reads noisy color images and their corresponding clean reference
 * images from separate directories. Each image channel is filtered on the GPU
 * using a shared-memory bilateral-filter kernel.
 *
 * For multichannel images, separate CUDA streams process the color channels,
 * allowing their memory operations and kernel executions to be scheduled
 * independently. CPU-based image-quality calculations are submitted as OpenMP
 * tasks so that metric computation can overlap with the processing of later
 * images.
 *
 * The program reports:
 *
 * - Mean Squared Error (MSE)
 * - Peak Signal-to-Noise Ratio (PSNR)
 * - Structural Similarity Index Measure (SSIM)
 * - Average bilateral-filter time
 * - Image-processing pipeline time
 * - Remaining metric-computation time
 * - Total program execution time
 *
 * Optional command-line arguments:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * When all three arguments are supplied, they replace the default bilateral
 * filter parameters.
 */

#include <vector>
#include <cmath>
#include <iostream>
#include <string>
#include <algorithm>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;

/**
 * Alias used for OpenCV images stored in host memory.
 */
using Image = cv::Mat;

// Constant memory for the spatial kernel to speed up access across threads
#define MAX_KERNEL_DIM 25

/**
 * Spatial Gaussian weights used by the bilateral-filter CUDA kernel.
 *
 * The spatial kernel is computed once on the host and stored in CUDA constant
 * memory. Threads repeatedly access these read-only weights while processing
 * different pixels and image channels.
 */
__constant__ float c_spatial_kernel[MAX_KERNEL_DIM * MAX_KERNEL_DIM];

// ------------------------------
// CUDA error checking helper
// ------------------------------

/**
 * Executes a CUDA Runtime API expression and checks the returned error code.
 *
 * The macro forwards the source filename and line number to gpuAssert() so
 * failures can be reported with their original call location.
 *
 * @param ans CUDA Runtime API expression returning cudaError_t.
 */
#define CUDA_CHECK(ans)                       \
    {                                         \
        gpuAssert((ans), __FILE__, __LINE__); \
    }

/**
 * @brief Checks the result of a CUDA Runtime API call.
 *
 * If the supplied CUDA status represents an error, the function prints the
 * CUDA error description and the source location from which the operation was
 * invoked. It then terminates the program.
 *
 * @param code CUDA status returned by a CUDA Runtime API operation.
 * @param file Source filename containing the checked CUDA operation.
 * @param line Source line number containing the checked CUDA operation.
 *
 * @return This function does not return a value. The process is terminated
 *         when @p code is not cudaSuccess.
 */
inline void gpuAssert(cudaError_t code, const char *file, int line)
{
    if (code != cudaSuccess)
    {
        cerr << "CUDA Error: " << cudaGetErrorString(code) << " at " << file << ":" << line << endl;
        exit(code);
    }
}

// ------------------------------
// Shared-memory bilateral filter kernel
// ------------------------------

/**
 * @brief Applies a bilateral filter to one floating-point image channel.
 *
 * Each CUDA thread computes one output pixel. Before filtering begins, all
 * threads in a block cooperatively load an image tile and its surrounding halo
 * into dynamically allocated shared memory.
 *
 * Each neighboring pixel contributes according to two weights:
 *
 * - A spatial Gaussian weight read from c_spatial_kernel.
 * - A range Gaussian weight based on the intensity difference between the
 *   neighboring pixel and the center pixel.
 *
 * Image locations outside the valid boundaries are loaded into shared memory
 * as zero.
 *
 * @param input Device pointer to a single-channel floating-point input image
 *        stored in row-major order.
 * @param output Device pointer that receives the filtered image.
 * @param width Number of pixels in each image row.
 * @param height Number of rows in the image.
 * @param kernel_radius Radius of the bilateral-filter neighborhood. The full
 *        kernel dimension is `2 * kernel_radius + 1`.
 * @param sigma_range Standard deviation of the range Gaussian. Smaller values
 *        reduce the influence of neighbors whose intensities differ from the
 *        center pixel.
 *
 * @return CUDA kernels do not return a value. Filtered pixels are written to
 *         @p output.
 */
__global__ void bilateralFilterKernelShared(const float *input,
                                            float *output,
                                            int width,
                                            int height,
                                            int kernel_radius,
                                            float sigma_range)
{
    // Dynamically allocated shared memory holds the image tile and its halo.
    extern __shared__ float shared_tile[];

    // Add a kernel-radius halo on every side of the block's central tile.
    int tile_width = blockDim.x + 2 * kernel_radius;
    int tile_height = blockDim.y + 2 * kernel_radius;
    int tile_elements = tile_width * tile_height;

    // Shared-memory coordinates corresponding to this thread's output pixel.
    int local_x = threadIdx.x + kernel_radius;
    int local_y = threadIdx.y + kernel_radius;
    int shared_index = local_y * tile_width + local_x;

    // Global image coordinates assigned to this thread.
    int global_x = blockIdx.x * blockDim.x + threadIdx.x;
    int global_y = blockIdx.y * blockDim.y + threadIdx.y;

    // Linear thread information used to distribute shared-memory loads.
    int thread_linear = threadIdx.y * blockDim.x + threadIdx.x;
    int threads_per_block = blockDim.x * blockDim.y;

    // Collaborative tile loading
    for (int index = thread_linear; index < tile_elements; index += threads_per_block)
    {
        // Convert the linear shared-memory index into tile coordinates.
        int tx = index % tile_width;
        int ty = index / tile_width;

        // Map the tile coordinates back to the corresponding image location.
        int gx = blockIdx.x * blockDim.x + tx - kernel_radius;
        int gy = blockIdx.y * blockDim.y + ty - kernel_radius;

        // Use zero-valued padding for locations outside the image boundaries.
        if (gx >= 0 && gx < width && gy >= 0 && gy < height)
            shared_tile[index] = input[gy * width + gx];
        else
            shared_tile[index] = 0.0f;
    }

    // Ensure the complete tile is loaded before any thread reads its neighbors.
    __syncthreads();

    // Threads in partially occupied edge blocks may not map to valid pixels.
    if (global_x >= width || global_y >= height)
        return;

    float sum_weights = 0.0f;
    float sum_intensity = 0.0f;
    float center = shared_tile[shared_index];
    int size = 2 * kernel_radius + 1;

    // Accumulate weighted values from the complete bilateral-filter window.
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            float neighbor = shared_tile[(local_y + dy) * tile_width + (local_x + dx)];

            // The spatial weight depends only on the neighbor's relative offset.
            float w_spatial = c_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)];

            // The range weight decreases as the intensity difference increases.
            float w_range = expf(-(neighbor - center) * (neighbor - center) / (2.0f * sigma_range * sigma_range));

            float weight = w_spatial * w_range;
            sum_weights += weight;
            sum_intensity += weight * neighbor;
        }
    }

    // Normalize the weighted intensity sum to obtain the output pixel.
    output[global_y * width + global_x] = sum_intensity / sum_weights;
}

// ------------------------------
// Internal Host Processor (Asynchronous)
// ------------------------------

/**
 * @brief Enqueues bilateral filtering of one image channel on a CUDA stream.
 *
 * The function asynchronously allocates device buffers, copies the input
 * channel to the GPU, launches the bilateral-filter kernel, copies the result
 * back to the output matrix, and schedules the device buffers for release.
 *
 * All operations are issued to the supplied stream and therefore execute in
 * stream order. The function itself does not synchronize the stream before
 * returning; the caller must synchronize before reading or reusing the output.
 *
 * A fixed block size of 16 by 16 threads is used. Dynamic shared memory stores
 * the block's image tile together with its bilateral-filter halo.
 *
 * @param input Single-channel CV_32F input image in host memory.
 * @param output Preallocated single-channel CV_32F output image. It must have
 *        the same dimensions as @p input.
 * @param kernel_radius Radius of the bilateral-filter neighborhood.
 * @param sigma_range Standard deviation used for range-based weighting.
 * @param stream CUDA stream on which allocation, transfer, kernel execution,
 *        output transfer, and deallocation are enqueued.
 *
 * @return This function does not return a value. The result is asynchronously
 *         copied into @p output.
 *
 * @note CUDA errors detected by CUDA_CHECK terminate the process.
 * @note Actual host-device transfer overlap may depend on the CUDA runtime,
 *       hardware, and host-memory allocation characteristics.
 */
void processSingleChannelAsync(const cv::Mat &input, cv::Mat &output, int kernel_radius, float sigma_range, cudaStream_t stream)
{
    int width = input.cols;
    int height = input.rows;
    size_t bytes = width * height * sizeof(float);
    float *d_input, *d_output;

    // Async allocation (CUDA 11.2+) reduces sync points between streams
    CUDA_CHECK(cudaMallocAsync(&d_input, bytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_output, bytes, stream));

    // Enqueue the host-to-device transfer before the kernel in this stream.
    CUDA_CHECK(cudaMemcpyAsync(d_input, input.ptr<float>(), bytes, cudaMemcpyHostToDevice, stream));

    // Assign one CUDA thread to each output pixel.
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);

    // Reserve shared memory for the central tile and its surrounding halo.
    size_t shared_mem_bytes = (blockDim.x + 2 * kernel_radius) * (blockDim.y + 2 * kernel_radius) * sizeof(float);

    // Launch the kernel on the caller-provided CUDA stream.
    bilateralFilterKernelShared<<<gridDim, blockDim, shared_mem_bytes, stream>>>(d_input, d_output, width, height, kernel_radius, sigma_range);

    // Enqueue transfer of the filtered channel back to the host output matrix.
    CUDA_CHECK(cudaMemcpyAsync(output.ptr<float>(), d_output, bytes, cudaMemcpyDeviceToHost, stream));

    // Release device buffers after all earlier operations in the stream finish.
    CUDA_CHECK(cudaFreeAsync(d_input, stream));
    CUDA_CHECK(cudaFreeAsync(d_output, stream));
}

/**
 * @brief Computes and uploads the spatial Gaussian kernel.
 *
 * Spatial weights depend only on pixel offsets and sigma_spatial. They are
 * therefore computed once on the CPU and copied into CUDA constant memory
 * before any images are processed.
 *
 * @param kernel_radius Radius of the spatial kernel. The resulting dimension
 *        is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation of the spatial Gaussian. Larger
 *        values allow more distant pixels to contribute more strongly.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If the requested kernel dimension exceeds
 *         MAX_KERNEL_DIM.
 *
 * @note CUDA copy errors detected by CUDA_CHECK terminate the process.
 */
void uploadSpatialKernel(int kernel_radius, float sigma_spatial)
{
    int size = 2 * kernel_radius + 1;

    // Ensure the requested kernel fits in the fixed constant-memory array.
    if (size > MAX_KERNEL_DIM)
        throw runtime_error("Kernel radius exceeds MAX_KERNEL_DIM");

    // Construct the spatial Gaussian weights in host memory.
    vector<float> h_spatial(size * size);
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            h_spatial[(dy + kernel_radius) * size + (dx + kernel_radius)] =
                expf(-(float)(dx * dx + dy * dy) / (2.0f * sigma_spatial * sigma_spatial));
        }
    }

    // Upload only the portion of constant memory used by this kernel size.
    CUDA_CHECK(cudaMemcpyToSymbol(c_spatial_kernel, h_spatial.data(), size * size * sizeof(float)));
}

// ------------------------------
// Filter Wrapper (Stream-Parallel RGB)
// ------------------------------

/**
 * @brief Applies the CUDA bilateral filter to an image.
 *
 * Single-channel images are processed on CUDA's default stream. Multichannel
 * images are split into independent channels, and one CUDA stream is created
 * for each channel. This allows the channel operations to be scheduled
 * concurrently.
 *
 * The function synchronizes all participating streams before merging and
 * returning the output, so the returned image is fully available to the
 * caller.
 *
 * The channels are filtered independently. Consequently, the range Gaussian
 * for a color image is based on each channel's scalar intensity difference
 * rather than a combined color-vector distance.
 *
 * @param input Input floating-point image. It may contain one or more channels.
 * @param kernel_radius Radius of the bilateral-filter neighborhood.
 * @param sigma_spatial Spatial Gaussian standard deviation. The corresponding
 *        spatial kernel has already been uploaded by uploadSpatialKernel(), so
 *        this wrapper explicitly marks the parameter as unused.
 * @param sigma_range Standard deviation of the range Gaussian.
 *
 * @return Filtered floating-point image with the same size and channel count
 *         as @p input.
 *
 * @note CUDA failures detected by CUDA_CHECK terminate the process.
 */
Image bilateralFilterCUDA(const Image &input, int kernel_radius, float sigma_spatial, float sigma_range)
{
    // The spatial weights are precomputed and stored in constant memory.
    (void)sigma_spatial;

    int num_channels = input.channels();
    Image result;

    if (num_channels == 1)
    {
        // Process a single-channel image on CUDA's default stream.
        result = cv::Mat(input.size(), CV_32F);
        processSingleChannelAsync(input, result, kernel_radius, sigma_range, 0);

        // Wait until the result has been copied back into host memory.
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    else
    {
        // Maintain separate input/output matrices and CUDA streams per channel.
        vector<cv::Mat> in_channels(num_channels);
        vector<cv::Mat> out_channels(num_channels);
        vector<cudaStream_t> streams(num_channels);

        // Separate the image so each channel can be processed independently.
        cv::split(input, in_channels);

        for (int i = 0; i < num_channels; ++i)
        {
            out_channels[i] = cv::Mat(input.size(), CV_32F);

            // Create a dedicated stream and enqueue this channel's work.
            CUDA_CHECK(cudaStreamCreate(&streams[i]));
            processSingleChannelAsync(in_channels[i], out_channels[i], kernel_radius, sigma_range, streams[i]);
        }

        // Ensure every channel has completed before destroying its stream.
        for (int i = 0; i < num_channels; ++i)
        {
            CUDA_CHECK(cudaStreamSynchronize(streams[i]));
            CUDA_CHECK(cudaStreamDestroy(streams[i]));
        }

        // Reassemble the independently filtered channels into one image.
        cv::merge(out_channels, result);
    }

    return result;
}

// ------------------------------
// Restored Utility Functions
// ------------------------------

/**
 * @brief Loads an image as a three-channel floating-point color image.
 *
 * The image is loaded using OpenCV's BGR color mode and converted to CV_32FC3
 * for bilateral filtering and metric computation.
 *
 * @param path Filesystem path of the image to load.
 *
 * @return Loaded image represented as a CV_32FC3 cv::Mat.
 *
 * @throws std::runtime_error If OpenCV cannot load the image.
 */
Image loadImage(const string &path)
{
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty())
        throw runtime_error("Failed to load image: " + path);

    // Use floating-point values throughout filtering and metric evaluation.
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

/**
 * @brief Converts a floating-point image to 8-bit color and saves it.
 *
 * @param img Three-channel floating-point image to save.
 * @param path Destination path, including the filename and image extension.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If OpenCV fails to write the image.
 */
void saveImage(const Image &img, const string &path)
{
    cv::Mat mat;

    // Convert the processing representation into a standard storage format.
    img.convertTo(mat, CV_8UC3);

    if (!cv::imwrite(path, mat))
        throw runtime_error("Failed to save image: " + path);
}

/**
 * @brief Checks whether a filename has a supported image extension.
 *
 * The final extension is converted to lowercase before comparison, making the
 * check case-insensitive. The function checks only the filename and does not
 * validate the file's contents.
 *
 * @param filename Filename or path whose extension should be checked.
 *
 * @return true for PNG, JPG, JPEG, BMP, TIF, or TIFF extensions.
 * @return false when no extension is present or the extension is unsupported.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');

    if (pos != string::npos)
    {
        // Extract and normalize the final extension.
        ext = filename.substr(pos);
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory when its path cannot be found.
 *
 * The directory is created with permissions 0755. Parent directories are not
 * created recursively, and mkdir() failures are not reported to the caller.
 *
 * @param path Filesystem path of the directory that should exist.
 *
 * @return This function does not return a value.
 */
void createDirectoryIfNeeded(const string &path)
{
    struct stat st;

    if (stat(path.c_str(), &st) != 0)
        mkdir(path.c_str(), 0755);
}

/**
 * @brief Estimates image sharpness using the variance of the Laplacian.
 *
 * The Laplacian emphasizes rapid spatial intensity changes. Its variance is
 * commonly used as a simple measure of image sharpness, with larger values
 * generally indicating stronger high-frequency detail.
 *
 * For a multichannel image, this implementation returns the variance associated
 * with the first component of the cv::Scalar returned by cv::meanStdDev().
 *
 * @param img Input image whose sharpness should be estimated.
 *
 * @return Squared Laplacian standard deviation for the first image channel.
 */
float varianceOfLaplacian(const Image &img)
{
    cv::Mat lap;

    // Compute the image's second spatial derivative.
    cv::Laplacian(img, lap, CV_32F);

    cv::Scalar meanVal, stddevVal;
    cv::meanStdDev(lap, meanVal, stddevVal);

    return stddevVal[0] * stddevVal[0];
}

/**
 * @brief Computes the mean gradient magnitude of an image.
 *
 * Horizontal and vertical derivatives are calculated using 3-by-3 Sobel
 * operators. Their element-wise magnitudes are then combined.
 *
 * For a multichannel image, this implementation returns the first component of
 * the scalar produced by cv::mean().
 *
 * @param img Input image whose gradient strength should be measured.
 *
 * @return Mean gradient magnitude for the first image channel.
 */
float meanGradientMagnitude(const Image &img)
{
    cv::Mat grad_x, grad_y, magnitude;

    // Estimate horizontal and vertical first-order derivatives.
    cv::Sobel(img, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(img, grad_y, CV_32F, 0, 1, 3);

    // Combine both derivative components into gradient magnitudes.
    cv::magnitude(grad_x, grad_y, magnitude);

    return cv::mean(magnitude)[0];
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The squared difference is accumulated for every pixel component and divided
 * by the total number of pixels and channels.
 *
 * The images are expected to have identical dimensions, channel counts, and
 * floating-point data layouts.
 *
 * @param img1 First image in the comparison.
 * @param img2 Second image in the comparison.
 *
 * @return Mean squared difference across all pixels and channels. Lower values
 *         indicate greater pixel-wise similarity.
 */
float computeMSE(const Image &img1, const Image &img2)
{
    int height = img1.rows, width = img1.cols, channels = img1.channels();
    float mse = 0.0f;

    // Process the images one row at a time.
    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);

        // Each row contains width multiplied by channel-count components.
        for (int x = 0; x < width * channels; ++x)
        {
            float diff = row1[x] - row2[x];
            mse += diff * diff;
        }
    }

    return mse / (float)(height * width * channels);
}

/**
 * @brief Computes the Peak Signal-to-Noise Ratio between two images.
 *
 * PSNR is derived from MSE using an assumed maximum pixel value of 255. Higher
 * values generally indicate that the compared image more closely resembles
 * the reference image.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return PSNR in decibels.
 * @return Positive infinity when the images have zero MSE.
 */
float computePSNR(const Image &img1, const Image &img2)
{
    float mse = computeMSE(img1, img2);
    return (mse == 0) ? INFINITY : 10.0f * log10f((255.0f * 255.0f) / mse);
}

/**
 * @brief Computes the Structural Similarity Index between two images.
 *
 * Local means, variances, and covariance are estimated with an 11-by-11
 * Gaussian window using a standard deviation of 1.5. The constants C1 and C2
 * stabilize the SSIM expression in low-variance image regions.
 *
 * OpenCV applies the operations independently to every channel. This function
 * returns the first component of the cv::Scalar produced by cv::mean().
 *
 * The images are expected to have matching dimensions, channel counts, and
 * floating-point representations.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return Mean SSIM value for the first image channel. Values closer to one
 *         generally indicate greater structural similarity.
 */
float computeSSIM(const Image &img1, const Image &img2)
{
    // Standard SSIM stabilization constants for an intensity range of 255.
    float C1 = 6.5025f, C2 = 58.5225f;

    // Estimate local means using a Gaussian window.
    cv::Mat mu1, mu2;
    cv::GaussianBlur(img1, mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(img2, mu2, cv::Size(11, 11), 1.5);

    // Precompute products of the local means.
    cv::Mat mu1_sq = mu1.mul(mu1), mu2_sq = mu2.mul(mu2), mu1_mu2 = mu1.mul(mu2);

    cv::Mat sigma1_sq, sigma2_sq, sigma12;

    // Local variance of the first image: E[x^2] - E[x]^2.
    cv::GaussianBlur(img1.mul(img1), sigma1_sq, cv::Size(11, 11), 1.5);
    sigma1_sq -= mu1_sq;

    // Local variance of the second image: E[y^2] - E[y]^2.
    cv::GaussianBlur(img2.mul(img2), sigma2_sq, cv::Size(11, 11), 1.5);
    sigma2_sq -= mu2_sq;

    // Local covariance: E[xy] - E[x]E[y].
    cv::GaussianBlur(img1.mul(img2), sigma12, cv::Size(11, 11), 1.5);
    sigma12 -= mu1_mu2;

    // Evaluate the SSIM equation at every pixel location.
    cv::Mat ssim_map;
    cv::divide((2 * mu1_mu2 + C1).mul(2 * sigma12 + C2), (mu1_sq + mu2_sq + C1).mul(sigma1_sq + sigma2_sq + C2), ssim_map);

    return cv::mean(ssim_map)[0];
}

// ------------------------------
// Main Logic
// ------------------------------

/**
 * @brief Program entry point.
 *
 * The program performs the following operations:
 *
 * 1. Creates the output directory hierarchy.
 * 2. Reads optional bilateral-filter parameters.
 * 3. Computes and uploads the spatial Gaussian kernel.
 * 4. Processes up to 50 noisy images.
 * 5. Uses separate CUDA streams to filter color channels.
 * 6. Saves each filtered image.
 * 7. Creates OpenMP tasks for image-quality metric computation.
 * 8. Reports average metrics and execution-time measurements.
 *
 * The OpenMP single thread performs image loading, GPU filtering, saving, and
 * task creation. Other OpenMP threads execute the submitted metric tasks. This
 * permits CPU metric calculations for earlier images to overlap with later
 * image-processing work.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * Filter values are parsed only when argc is exactly four. Otherwise, the
 * default values remain unchanged.
 *
 * @param argc Number of command-line arguments, including the executable name.
 * @param argv Array of command-line argument strings:
 *             - argv[0]: executable name
 *             - argv[1]: bilateral-filter kernel radius
 *             - argv[2]: spatial Gaussian standard deviation
 *             - argv[3]: range Gaussian standard deviation
 *
 * @return 0 when processing completes normally.
 * @return 1 if the input directory cannot be opened or a standard exception is
 *         caught.
 *
 * @note CUDA failures handled by CUDA_CHECK terminate the process directly.
 */
int main(int argc, char **argv)
{
    // Directory containing images corrupted with noise.
    string input_folder = "img/noised/4k_100";

    // Directory containing the corresponding clean reference images.
    string original_folder = "img/original/4k_100";

    // Directory in which filtered images are saved.
    string output_folder = "img/output/4k_100";

    // Create the required output hierarchy one level at a time.
    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    // Default bilateral-filter parameters.
    int kernel_radius = 5;
    float sigma_spatial = 3.0f;
    float sigma_range = 30.0f;

    // Override all filter parameters when all three values are supplied.
    if (argc == 4)
    {
        kernel_radius = stoi(argv[1]);
        sigma_spatial = stof(argv[2]);
        sigma_range = stof(argv[3]);
    }

    // Precompute/upload spatial kernel once for the entire run.
    uploadSpatialKernel(kernel_radius, sigma_spatial);

    // Open the noisy-image directory for POSIX directory iteration.
    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder" << endl;
        return 1;
    }

    // Total timing begins before image loading and pipeline execution.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        /**
         * Holds the images required by a deferred metric-computation task.
         *
         * This local type documents the three image versions associated with
         * one metric job: clean reference, noisy input, and filtered output.
         */
        struct MetricJob
        {
            Image original;
            Image input;
            Image output;
        };

        struct dirent *entry;

        // Restrict the run to at most 50 supported image files.
        const int max_images = 50;

        // Accumulate input/output quality metrics and measured filter time.
        float t_mse_in = 0, t_mse_out = 0, t_psnr_in = 0, t_psnr_out = 0, t_ssim_in = 0, t_ssim_out = 0, t_time = 0;
        int count = 0;

        // pipeline_end records when filtering and saving finish. metrics_end
        // records when all deferred metric tasks also finish.
        auto pipeline_end = program_start;
        auto metrics_end = program_start;

        // Four threads are intended for metric tasks, while one additional
        // thread performs the main image-processing pipeline.
        int metric_threads = 4;

#pragma omp parallel num_threads(metric_threads + 1)
        {
#pragma omp single
            {
                // The single thread loads, filters, and saves images while
                // creating metric tasks for execution by the OpenMP team.
                while ((entry = readdir(dir)) != nullptr && count < max_images)
                {
                    string filename = entry->d_name;

                    // Ignore special directory entries and unsupported files.
                    if (filename == "." || filename == ".." || !hasValidImageExtension(filename))
                        continue;

                    // Match noisy and clean images using the same filename.
                    Image input = loadImage(input_folder + "/" + filename);
                    Image original = loadImage(original_folder + "/" + filename);

                    // Measure the complete filter wrapper, including channel
                    // splitting, stream work, synchronization, and merging.
                    auto start = chrono::high_resolution_clock::now();
                    Image output = bilateralFilterCUDA(input, kernel_radius, sigma_spatial, sigma_range);
                    auto end = chrono::high_resolution_clock::now();

                    // Save the filtered image before processing the next file.
                    saveImage(output, output_folder + "/" + filename);

                    t_time += chrono::duration<float, milli>(end - start).count();
                    count++;

                    // Copy the cv::Mat headers into the task so their underlying
                    // reference-counted data remains available during execution.
#pragma omp task firstprivate(original, input, output)
                    {
                        // Compute input and output quality relative to the clean
                        // reference image.
                        float mse_in = computeMSE(original, input);
                        float mse_out = computeMSE(original, output);
                        float psnr_in = computePSNR(original, input);
                        float psnr_out = computePSNR(original, output);
                        float ssim_in = computeSSIM(original, input);
                        float ssim_out = computeSSIM(original, output);

                        // Atomically add task-local results to shared totals.
#pragma omp atomic
                        t_mse_in += mse_in;
#pragma omp atomic
                        t_mse_out += mse_out;
#pragma omp atomic
                        t_psnr_in += psnr_in;
#pragma omp atomic
                        t_psnr_out += psnr_out;
#pragma omp atomic
                        t_ssim_in += ssim_in;
#pragma omp atomic
                        t_ssim_out += ssim_out;
                    }
                }

                // Directory iteration and the filter/save pipeline are complete.
                closedir(dir);
                pipeline_end = chrono::high_resolution_clock::now();

                // Wait for all submitted metric tasks before reading totals.
#pragma omp taskwait
                metrics_end = chrono::high_resolution_clock::now();
            }
        }

        // Avoid division by zero if no supported images were processed.
        if (count > 0)
        {
            // Pipeline time ends after filtering and saving. Metrics tail time
            // measures only work that remains after the pipeline has completed.
            float pipeline_time = chrono::duration<float, milli>(pipeline_end - program_start).count();
            float metrics_time = chrono::duration<float, milli>(metrics_end - pipeline_end).count();
            float total_time = chrono::duration<float, milli>(metrics_end - program_start).count();

            cout << "\nOverall Metrics (Images: " << count << ")\n";
            cout << "Avg MSE  - In: " << t_mse_in / count << ", Out: " << t_mse_out / count << endl;
            cout << "Avg PSNR - In: " << t_psnr_in / count << ", Out: " << t_psnr_out / count << endl;
            cout << "Avg SSIM - In: " << t_ssim_in / count << ", Out: " << t_ssim_out / count << endl;
            cout << "Avg Filter Time: " << t_time / count << " ms" << endl;
            cout << "Pipeline Time (Filter+Save): " << pipeline_time << " ms" << endl;
            cout << "Metrics Tail Time: " << metrics_time << " ms" << endl;
            cout << "Total Program Time: " << total_time << " ms" << endl;
        }
    }
    catch (const exception &e)
    {
        // Report exceptions raised during argument conversion, kernel setup,
        // image loading, image saving, or OpenCV processing.
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
