/**
 * @file cuda_shared_mem.cpp
 * @brief Performs edge-preserving image denoising with a CUDA bilateral filter
 *        that uses shared memory and constant memory.
 *
 * The program reads noisy color images and their corresponding clean reference
 * images from separate directories. Each color channel is filtered independently
 * on the GPU using a bilateral filter.
 *
 * The CUDA implementation uses:
 *
 * - Shared memory to cache an image tile and its surrounding halo.
 * - Constant memory to store the spatial Gaussian kernel.
 * - A two-dimensional CUDA grid in which one thread computes one output pixel.
 *
 * After filtering, the program saves each denoised image and reports average
 * MSE, PSNR, and SSIM values relative to the clean reference images. It also
 * reports the average filtering time and total program execution time.
 *
 * Optional command-line arguments:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * When exactly three filter arguments are supplied, they replace the default
 * parameter values.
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
 * Spatial Gaussian weights used by the CUDA bilateral-filter kernel.
 *
 * CUDA constant memory is appropriate here because every thread reads the same
 * small, read-only spatial kernel. Only the first
 * `(2 * kernel_radius + 1)^2` elements are populated for a particular run.
 */
__constant__ float c_spatial_kernel[MAX_KERNEL_DIM * MAX_KERNEL_DIM];

// ------------------------------
// CUDA error checking helper
// ------------------------------

/**
 * Executes a CUDA Runtime API call and checks its returned error code.
 *
 * The source filename and line number at which the macro is used are forwarded
 * to gpuAssert() to provide more useful failure messages.
 *
 * @param ans CUDA Runtime API expression that returns a cudaError_t value.
 */
#define CUDA_CHECK(ans)                       \
    {                                         \
        gpuAssert((ans), __FILE__, __LINE__); \
    }

/**
 * @brief Verifies that a CUDA Runtime API operation completed successfully.
 *
 * If @p code represents a CUDA failure, the function prints the corresponding
 * CUDA error message together with the source filename and line number, then
 * terminates the process.
 *
 * @param code CUDA error code returned by a CUDA Runtime API function.
 * @param file Source filename from which the CUDA operation was invoked.
 * @param line Source line number from which the CUDA operation was invoked.
 *
 * @return This function does not return a value. If @p code is not
 *         cudaSuccess, the process is terminated by exit().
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
 * Each CUDA thread is responsible for one output pixel. Before filtering,
 * threads cooperatively load a block-sized image tile and its surrounding halo
 * into dynamically allocated shared memory. Threads may load multiple shared
 * memory elements when the complete tile contains more elements than the
 * number of threads in the block.
 *
 * The filter combines two Gaussian weights:
 *
 * - A spatial weight obtained from c_spatial_kernel.
 * - A range weight based on the intensity difference between the neighboring
 *   pixel and the center pixel.
 *
 * Pixels outside the image boundaries are represented as zero when loading the
 * shared-memory halo.
 *
 * @param input Device pointer to a single-channel CV_32F input image stored in
 *        row-major order.
 * @param output Device pointer that receives the filtered single-channel image.
 * @param width Number of pixels in each image row.
 * @param height Number of rows in the image.
 * @param kernel_radius Radius of the bilateral-filter neighborhood. The full
 *        kernel size is `2 * kernel_radius + 1`.
 * @param sigma_range Standard deviation of the range Gaussian. It controls how
 *        strongly intensity differences affect neighboring-pixel weights.
 *
 * @return CUDA kernels do not return a value. The filtered pixels are written
 *         to @p output.
 */
__global__ void bilateralFilterKernelShared(const float *input,
                                            float *output,
                                            int width,
                                            int height,
                                            int kernel_radius,
                                            float sigma_range)
{
    // Dynamically allocated shared memory stores the block tile and its halo.
    extern __shared__ float shared_tile[];

    // Include a halo of kernel_radius pixels on all four sides of the block.
    int tile_width = blockDim.x + 2 * kernel_radius;
    int tile_height = blockDim.y + 2 * kernel_radius;
    int tile_elements = tile_width * tile_height;

    // Coordinates of this thread's center pixel within the shared-memory tile.
    int local_x = threadIdx.x + kernel_radius;
    int local_y = threadIdx.y + kernel_radius;
    int shared_index = local_y * tile_width + local_x;

    // Coordinates of the output pixel assigned to this thread.
    int global_x = blockIdx.x * blockDim.x + threadIdx.x;
    int global_y = blockIdx.y * blockDim.y + threadIdx.y;

    // Linearized thread information used for cooperative tile loading.
    int thread_linear = threadIdx.y * blockDim.x + threadIdx.x;
    int threads_per_block = blockDim.x * blockDim.y;

    // Cooperatively load the block's image region and halo into shared memory.
    for (int index = thread_linear; index < tile_elements; index += threads_per_block)
    {
        int tx = index % tile_width;
        int ty = index / tile_width;
        int gx = blockIdx.x * blockDim.x + tx - kernel_radius;
        int gy = blockIdx.y * blockDim.y + ty - kernel_radius;

        // Use zero for halo locations that fall outside the image boundaries.
        if (gx >= 0 && gx < width && gy >= 0 && gy < height)
            shared_tile[index] = input[gy * width + gx];
        else
            shared_tile[index] = 0.0f;
    }

    // Ensure the entire tile is available before any thread begins filtering.
    __syncthreads();

    // Threads belonging to a partially filled edge block may not map to valid
    // output pixels.
    if (global_x >= width || global_y >= height)
        return;

    float sum_weights = 0.0f;
    float sum_intensity = 0.0f;
    float center = shared_tile[shared_index];
    int size = 2 * kernel_radius + 1;

    // Accumulate the weighted intensity values in the filter neighborhood.
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            float neighbor = shared_tile[(local_y + dy) * tile_width + (local_x + dx)];

            // Spatial weights are precomputed once and stored in constant memory.
            float w_spatial = c_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)];

            // The range weight decreases as the intensity difference increases.
            float w_range = expf(-(neighbor - center) * (neighbor - center) / (2.0f * sigma_range * sigma_range));

            float weight = w_spatial * w_range;
            sum_weights += weight;
            sum_intensity += weight * neighbor;
        }
    }

    // Normalize the weighted sum to produce the filtered output intensity.
    output[global_y * width + global_x] = sum_intensity / sum_weights;
}

// ------------------------------
// Internal Host Processor
// ------------------------------

/**
 * @brief Filters one floating-point image channel using the CUDA kernel.
 *
 * The function allocates device buffers, copies the input channel from host
 * memory to device memory, configures and launches the shared-memory bilateral
 * filter, copies the result back to the supplied output matrix, and releases
 * the device allocations.
 *
 * A fixed CUDA block size of 16 by 16 threads is used. The required dynamic
 * shared-memory size depends on the block dimensions and filter radius.
 *
 * @param input Single-channel CV_32F image stored in host memory.
 * @param output Preallocated single-channel CV_32F image that receives the
 *        filtered result. It must have the same dimensions as @p input.
 * @param kernel_radius Radius of the filter neighborhood.
 * @param sigma_range Standard deviation used by the range Gaussian.
 *
 * @return This function does not return a value. The result is written to
 *         @p output.
 *
 * @note A CUDA failure detected by CUDA_CHECK terminates the process through
 *       gpuAssert().
 */
void processSingleChannel(const cv::Mat &input, cv::Mat &output, int kernel_radius, float sigma_range)
{
    int width = input.cols;
    int height = input.rows;
    size_t bytes = width * height * sizeof(float);
    float *d_input, *d_output;

    // Allocate device storage for the input and output channels.
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));

    // Transfer the input channel from host memory to device memory.
    CUDA_CHECK(cudaMemcpy(d_input, input.ptr<float>(), bytes, cudaMemcpyHostToDevice));

    // Assign one CUDA thread to each output pixel.
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);

    // Shared memory stores the block region plus a halo on every side.
    size_t shared_mem_bytes = (blockDim.x + 2 * kernel_radius) * (blockDim.y + 2 * kernel_radius) * sizeof(float);

    bilateralFilterKernelShared<<<gridDim, blockDim, shared_mem_bytes>>>(d_input, d_output, width, height, kernel_radius, sigma_range);

    // Wait for the filter to complete and surface asynchronous kernel errors.
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy the filtered channel back into the caller-provided output matrix.
    CUDA_CHECK(cudaMemcpy(output.ptr<float>(), d_output, bytes, cudaMemcpyDeviceToHost));

    // Release temporary GPU allocations.
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

/**
 * @brief Computes the spatial Gaussian kernel and uploads it to constant memory.
 *
 * The spatial kernel depends only on the pixel offsets and sigma_spatial, so it
 * is computed once on the host rather than recomputed by every CUDA thread.
 * The resulting weights are copied into c_spatial_kernel for use by subsequent
 * kernel launches.
 *
 * @param kernel_radius Radius of the spatial Gaussian kernel. The resulting
 *        kernel dimension is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation of the spatial Gaussian. It controls
 *        how quickly the weight decreases with geometric distance.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If the requested kernel dimension exceeds
 *         MAX_KERNEL_DIM.
 *
 * @note A CUDA copy failure detected by CUDA_CHECK terminates the process.
 */
void uploadSpatialKernel(int kernel_radius, float sigma_spatial)
{
    int size = 2 * kernel_radius + 1;

    // The complete spatial kernel must fit in the fixed constant-memory array.
    if (size > MAX_KERNEL_DIM)
        throw runtime_error("Kernel radius exceeds MAX_KERNEL_DIM");

    // Construct the spatial Gaussian kernel in host memory.
    vector<float> h_spatial(size * size);
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            h_spatial[(dy + kernel_radius) * size + (dx + kernel_radius)] =
                expf(-(float)(dx * dx + dy * dy) / (2.0f * sigma_spatial * sigma_spatial));
        }
    }

    // Upload only the portion of constant memory used by the current kernel.
    CUDA_CHECK(cudaMemcpyToSymbol(c_spatial_kernel, h_spatial.data(), size * size * sizeof(float)));
}

// ------------------------------
// Filter Wrapper (Fix for RGB)
// ------------------------------

/**
 * @brief Applies the CUDA bilateral filter to a grayscale or multichannel image.
 *
 * A single-channel image is sent directly to processSingleChannel(). For a
 * multichannel image, OpenCV first splits the image into independent channels.
 * Each channel is filtered separately and the results are merged back into one
 * output image.
 *
 * Because channels are processed independently, the range weight for a color
 * image is based on one channel's intensity difference rather than a combined
 * color-vector distance.
 *
 * @param input Input floating-point image. It may contain one or multiple
 *        channels.
 * @param kernel_radius Radius of the bilateral-filter neighborhood.
 * @param sigma_spatial Spatial Gaussian standard deviation. This parameter is
 *        unused inside this wrapper because the spatial kernel has already
 *        been generated and uploaded by uploadSpatialKernel().
 * @param sigma_range Standard deviation of the range Gaussian.
 *
 * @return A floating-point image with the same dimensions and channel count as
 *         @p input containing the filtered result.
 */
Image bilateralFilterCUDA(const Image &input, int kernel_radius, float /*sigma_spatial*/, float sigma_range)
{
    if (input.channels() == 1)
    {
        // A single-channel image can be filtered directly.
        Image output = cv::Mat(input.size(), CV_32F);
        processSingleChannel(input, output, kernel_radius, sigma_range);
        return output;
    }
    else
    {
        // Split a color or multichannel image so each channel can be passed to
        // the single-channel CUDA implementation.
        vector<cv::Mat> in_channels, out_channels(input.channels());
        cv::split(input, in_channels);

        for (int i = 0; i < input.channels(); ++i)
        {
            out_channels[i] = cv::Mat(input.size(), CV_32F);
            processSingleChannel(in_channels[i], out_channels[i], kernel_radius, sigma_range);
        }

        // Reassemble the independently filtered channels.
        Image output;
        cv::merge(out_channels, output);
        return output;
    }
}

// ------------------------------
// Restored Utility Functions
// ------------------------------

/**
 * @brief Loads an image as a three-channel floating-point color image.
 *
 * OpenCV loads the image in BGR color format. The loaded data is converted to
 * CV_32FC3 for CUDA filtering and image-quality calculations.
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

    // Floating-point storage is used throughout filtering and metric evaluation.
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

/**
 * @brief Converts a floating-point image to 8-bit color and saves it.
 *
 * @param img Floating-point three-channel image to save.
 * @param path Destination path, including the output filename and extension.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If OpenCV fails to write the output image.
 */
void saveImage(const Image &img, const string &path)
{
    cv::Mat mat;

    // Convert the processing representation into a standard 8-bit image type.
    img.convertTo(mat, CV_8UC3);

    if (!cv::imwrite(path, mat))
        throw runtime_error("Failed to save image: " + path);
}

/**
 * @brief Checks whether a filename has a supported image extension.
 *
 * The extension beginning at the final period is converted to lowercase before
 * comparison, making the check case-insensitive. This function checks only the
 * filename and does not validate the file contents.
 *
 * @param filename Filename or path whose final extension should be inspected.
 *
 * @return true if the extension is PNG, JPG, JPEG, BMP, TIF, or TIFF.
 * @return false if the filename has no extension or uses another extension.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');
    if (pos != string::npos)
    {
        // Extract and normalize the final filename extension.
        ext = filename.substr(pos);
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory if its path cannot be found by stat().
 *
 * The new directory is created with permissions 0755. Parent directories are
 * not created recursively, and mkdir() failures are not reported to the caller.
 *
 * @param path Filesystem path of the directory to create.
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
 * A Laplacian operator emphasizes rapid intensity changes. The variance of the
 * resulting values can therefore serve as a simple sharpness measure, with
 * larger values generally indicating stronger high-frequency detail.
 *
 * For a multichannel image, this implementation returns the variance of the
 * first component produced by cv::meanStdDev().
 *
 * @param img Input image for which sharpness should be estimated.
 *
 * @return Squared standard deviation of the first Laplacian channel.
 */
float varianceOfLaplacian(const Image &img)
{
    cv::Mat lap;

    // Compute the second spatial derivative of the image.
    cv::Laplacian(img, lap, CV_32F);

    cv::Scalar meanVal, stddevVal;
    cv::meanStdDev(lap, meanVal, stddevVal);

    return stddevVal[0] * stddevVal[0];
}

/**
 * @brief Computes the mean image-gradient magnitude.
 *
 * Horizontal and vertical derivatives are estimated using 3-by-3 Sobel
 * operators. Their magnitudes are then combined at each pixel.
 *
 * For a multichannel image, this implementation returns the first component of
 * the scalar produced by cv::mean().
 *
 * @param img Input image whose gradient strength should be measured.
 *
 * @return Mean gradient magnitude of the first image channel.
 */
float meanGradientMagnitude(const Image &img)
{
    cv::Mat grad_x, grad_y, magnitude;

    // Estimate horizontal and vertical first-order derivatives.
    cv::Sobel(img, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(img, grad_y, CV_32F, 0, 1, 3);

    // Combine the two derivatives into an element-wise gradient magnitude.
    cv::magnitude(grad_x, grad_y, magnitude);

    return cv::mean(magnitude)[0];
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The function iterates over every pixel component, accumulates the squared
 * difference, and divides the result by the total number of pixel components.
 *
 * The images are expected to have identical dimensions, channel counts, and
 * floating-point representations.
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

    // Process one image row at a time.
    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);

        // Each row contains width multiplied by channel-count float values.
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
 * PSNR is calculated from MSE using an assumed maximum pixel value of 255.
 * Higher PSNR values generally indicate better agreement with the reference
 * image.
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
 * The implementation estimates local means, variances, and covariance using an
 * 11-by-11 Gaussian window with a standard deviation of 1.5. Stabilization
 * constants C1 and C2 correspond to the conventional SSIM parameters for a
 * pixel range of 255.
 *
 * OpenCV performs the matrix operations independently for every channel.
 * However, the returned cv::Scalar is indexed at zero, so this function returns
 * the mean SSIM value for the first channel.
 *
 * The images are expected to have identical dimensions, channel counts, and
 * floating-point representations.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return Mean SSIM value for the first image channel. Values closer to one
 *         generally represent greater structural similarity.
 */
float computeSSIM(const Image &img1, const Image &img2)
{
    // SSIM stabilization constants for K1 = 0.01, K2 = 0.03, and L = 255.
    float C1 = 6.5025f, C2 = 58.5225f;

    // Compute local mean values using a Gaussian window.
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

    // Local covariance between the images: E[xy] - E[x]E[y].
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
 * The program:
 *
 * 1. Creates the required output directories.
 * 2. Uses default filter parameters or reads three command-line parameters.
 * 3. Computes and uploads the spatial Gaussian kernel.
 * 4. Processes up to 50 supported images from the noisy-image directory.
 * 5. Filters each color channel on the GPU using shared memory.
 * 6. Saves the denoised images.
 * 7. Compares noisy and denoised images with their clean references.
 * 8. Reports average MSE, PSNR, SSIM, filtering time, and total program time.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * Parameter values are parsed only when argc is exactly four. With any other
 * argument count, the default values remain in use.
 *
 * @param argc Number of command-line arguments, including the executable name.
 * @param argv Array of command-line strings:
 *             - argv[0]: executable name
 *             - argv[1]: kernel radius
 *             - argv[2]: spatial Gaussian standard deviation
 *             - argv[3]: range Gaussian standard deviation
 *
 * @return 0 when the program completes normally.
 * @return 1 if the input directory cannot be opened or a caught standard
 *         exception occurs.
 *
 * @note CUDA Runtime API failures handled by CUDA_CHECK terminate the process
 *       directly through gpuAssert().
 */
int main(int argc, char **argv)
{
    // Directory containing images corrupted with noise.
    string input_folder = "img/noised/4k_100";

    // Directory containing the corresponding clean reference images.
    string original_folder = "img/original/4k_100";

    // Directory in which denoised images will be written.
    string output_folder = "img/output/4k_100";

    // Create the output hierarchy one directory level at a time.
    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    // Default bilateral-filter parameters.
    int kernel_radius = 5;
    float sigma_spatial = 3.0f;
    float sigma_range = 30.0f;

    // Override all defaults only when all three values are supplied.
    if (argc == 4)
    {
        kernel_radius = stoi(argv[1]);
        sigma_spatial = stof(argv[2]);
        sigma_range = stof(argv[3]);
    }

    // Generate the spatial weights once before processing any image channels.
    uploadSpatialKernel(kernel_radius, sigma_spatial);

    // Open the noisy-image directory for POSIX directory iteration.
    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder" << endl;
        return 1;
    }

    // Total timing includes directory iteration, loading, filtering, saving,
    // and metric calculation.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        struct dirent *entry;

        // Limit the benchmark to the first 50 valid image files encountered.
        const int max_images = 50;

        // Dataset-wide metric and filtering-time accumulators.
        float t_mse_in = 0, t_mse_out = 0, t_psnr_in = 0, t_psnr_out = 0, t_ssim_in = 0, t_ssim_out = 0, t_time = 0;
        int count = 0;

        while ((entry = readdir(dir)) != nullptr && count < max_images)
        {
            string filename = entry->d_name;

            // Skip special directory entries and files without supported image
            // extensions.
            if (filename == "." || filename == ".." || !hasValidImageExtension(filename))
                continue;

            // The noisy and original images are matched by filename.
            Image input = loadImage(input_folder + "/" + filename);
            Image original = loadImage(original_folder + "/" + filename);

            // Measure only the bilateral-filter wrapper for per-image filter time.
            auto start = chrono::high_resolution_clock::now();
            Image output = bilateralFilterCUDA(input, kernel_radius, sigma_spatial, sigma_range);
            auto end = chrono::high_resolution_clock::now();

            // Save the denoised image using the original filename.
            saveImage(output, output_folder + "/" + filename);

            // Accumulate filtering time and quality metrics before and after
            // denoising.
            t_time += chrono::duration<float, milli>(end - start).count();
            t_mse_in += computeMSE(original, input);
            t_mse_out += computeMSE(original, output);
            t_psnr_in += computePSNR(original, input);
            t_psnr_out += computePSNR(original, output);
            t_ssim_in += computeSSIM(original, input);
            t_ssim_out += computeSSIM(original, output);
            count++;
        }

        // Release the directory stream after processing is complete.
        closedir(dir);

        // Print averages only when at least one valid image was processed.
        if (count > 0)
        {
            auto program_end = chrono::high_resolution_clock::now();
            float total_time = chrono::duration<float, milli>(program_end - program_start).count();

            cout << "\nOverall Metrics (Images: " << count << ")\n";
            cout << "Avg MSE  - In: " << t_mse_in / count << ", Out: " << t_mse_out / count << endl;
            cout << "Avg PSNR - In: " << t_psnr_in / count << ", Out: " << t_psnr_out / count << endl;
            cout << "Avg SSIM - In: " << t_ssim_in / count << ", Out: " << t_ssim_out / count << endl;
            cout << "Avg Filter Time: " << t_time / count << " ms" << endl;
            cout << "Total Program Time: " << total_time << " ms" << endl;
        }
    }
    catch (const exception &e)
    {
        // Report standard exceptions raised during parameter parsing, spatial
        // kernel generation, image loading, filtering, or image saving.
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
