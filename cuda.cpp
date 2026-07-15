/**
 * @file cuda.cpp
 * @brief Applies a CUDA-accelerated bilateral filter to noisy images and
 *        evaluates the resulting image quality.
 *
 * The program loads noisy color images and matching clean reference images,
 * filters each color channel independently using a CUDA bilateral-filter
 * kernel, saves the denoised images, and reports aggregate quality metrics.
 *
 * The implementation uses:
 *
 * - CUDA global memory for input and output image channels.
 * - CUDA constant memory for the precomputed spatial Gaussian kernel.
 * - One CUDA thread per output pixel.
 * - OpenCV for image loading, saving, channel splitting, channel merging,
 *   and SSIM support operations.
 *
 * The following image-quality metrics are calculated relative to the clean
 * reference images:
 *
 * - Mean Squared Error (MSE)
 * - Peak Signal-to-Noise Ratio (PSNR)
 * - Structural Similarity Index Measure (SSIM)
 *
 * Optional command-line format:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * If no filter arguments are provided, the default parameters are used.
 */

#include <vector>
#include <cmath>
#include <iostream>
#include <string>
#include <algorithm>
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

/**
 * Maximum supported width and height of the spatial Gaussian kernel.
 *
 * The constant-memory array can hold at most a MAX_KERNEL_DIM by
 * MAX_KERNEL_DIM spatial kernel.
 */
#define MAX_KERNEL_DIM 25

/**
 * Precomputed spatial Gaussian kernel stored in CUDA constant memory.
 *
 * Every CUDA thread uses the same spatial weights. Constant memory is suitable
 * for this read-only data because accesses can be efficiently broadcast when
 * threads read the same locations.
 *
 * Only the first `(2 * kernel_radius + 1)^2` entries are populated for a
 * particular execution.
 */
__constant__ float c_spatial_kernel[MAX_KERNEL_DIM * MAX_KERNEL_DIM];

// ------------------------------
// CUDA error checking helper
// ------------------------------

/**
 * Executes a CUDA Runtime API expression and verifies its return status.
 *
 * The macro forwards the CUDA error code, source filename, and source line
 * number to gpuAssert().
 *
 * @param ans CUDA Runtime API expression returning cudaError_t.
 */
#define CUDA_CHECK(ans)                       \
    {                                         \
        gpuAssert((ans), __FILE__, __LINE__); \
    }

/**
 * @brief Checks whether a CUDA Runtime API call completed successfully.
 *
 * If @p code is not cudaSuccess, the function prints the corresponding CUDA
 * error message and the source location of the failed operation. The process
 * is then terminated.
 *
 * @param code CUDA status returned by a CUDA Runtime API operation.
 * @param file Source filename in which the CUDA operation was invoked.
 * @param line Source line number at which the CUDA operation was invoked.
 *
 * @return This function does not return a value. It terminates the process
 *         when a CUDA error is detected.
 */
inline void gpuAssert(cudaError_t code, const char *file, int line)
{
    if (code != cudaSuccess)
    {
        std::cerr << "CUDA Error: " << cudaGetErrorString(code)
                  << " at " << file << ":" << line << std::endl;
        exit(code);
    }
}

// ------------------------------
// Device Gaussian function
// ------------------------------

/**
 * @brief Evaluates a zero-mean Gaussian function on the GPU.
 *
 * This function computes:
 *
 *     exp(-(x^2) / (2 * sigma^2))
 *
 * In the bilateral filter, it is used to calculate the range weight associated
 * with the intensity difference between a neighboring pixel and the center
 * pixel.
 *
 * @param x Distance from the Gaussian mean. For range filtering, this is the
 *        difference between neighboring and center-pixel intensities.
 * @param sigma Standard deviation controlling how rapidly the Gaussian weight
 *        decreases as the magnitude of @p x increases.
 *
 * @return Gaussian weight corresponding to @p x and @p sigma.
 */
__device__ float gaussian_device(float x, float sigma)
{
    return expf(-(x * x) / (2.0f * sigma * sigma));
}

// ------------------------------
// Bilateral filter kernel
// ------------------------------

/**
 * @brief Applies a bilateral filter to one floating-point image channel.
 *
 * Each CUDA thread computes one output pixel. The thread visits all valid
 * neighboring pixels within the configured kernel radius and combines them
 * using spatial and range Gaussian weights.
 *
 * The spatial weight is read from the precomputed constant-memory kernel. The
 * range weight is calculated from the intensity difference between the
 * neighboring pixel and the center pixel.
 *
 * Neighbors outside the image boundaries are skipped, so the effective filter
 * window becomes smaller near image edges.
 *
 * @param input Device pointer to a single-channel floating-point input image
 *        stored in row-major order.
 * @param output Device pointer that receives the filtered image.
 * @param width Number of columns in the image.
 * @param height Number of rows in the image.
 * @param kernel_radius Radius of the bilateral-filter window. The complete
 *        kernel dimension is `2 * kernel_radius + 1`.
 * @param sigma_range Standard deviation of the range Gaussian. Lower values
 *        reduce the contribution of neighbors whose intensities differ from
 *        the center pixel.
 *
 * @return CUDA kernels do not return values. The filtered pixel values are
 *         written to @p output.
 */
__global__ void bilateralFilterKernel(const float *input,
                                      float *output,
                                      int width,
                                      int height,
                                      int kernel_radius,
                                      float sigma_range)
{
    // Determine the image coordinate handled by this CUDA thread.
    int x = blockIdx.x * blockDim.x + threadIdx.x; // column
    int y = blockIdx.y * blockDim.y + threadIdx.y; // row

    // Threads in partially filled edge blocks may lie outside the image.
    if (x >= width || y >= height)
        return;

    float sum_weights = 0.0f;
    float sum_intensity = 0.0f;

    // Retrieve the center-pixel intensity for range-weight calculation.
    float center = input[y * width + x];

    // Width and height of the square bilateral-filter window.
    int size = 2 * kernel_radius + 1;

    // Visit every relative position in the filter neighborhood.
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            int nx = x + dx;
            int ny = y + dy;

            // Ignore neighboring coordinates outside the image boundaries.
            if (nx < 0 || nx >= width || ny < 0 || ny >= height)
                continue;

            float neighbor = input[ny * width + nx];

            // Precomputed spatial weight
            float w_spatial = c_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)];

            // Compute range weight on the fly
            float w_range = gaussian_device(neighbor - center, sigma_range);

            // The bilateral weight combines spatial proximity and intensity
            // similarity.
            float weight = w_spatial * w_range;

            sum_weights += weight;
            sum_intensity += weight * neighbor;
        }
    }

    // Normalize the accumulated weighted intensity.
    output[y * width + x] = sum_intensity / sum_weights;
}

// ------------------------------
// Host Gaussian
// ------------------------------

/**
 * @brief Evaluates a zero-mean Gaussian function on the host.
 *
 * This host-side implementation is used while constructing the spatial
 * Gaussian kernel before it is uploaded to CUDA constant memory.
 *
 * @param x Distance from the Gaussian mean.
 * @param sigma Standard deviation controlling the Gaussian falloff.
 *
 * @return Gaussian weight corresponding to @p x and @p sigma.
 */
float gaussian_host(float x, float sigma)
{
    return std::exp(-(x * x) / (2.0f * sigma * sigma));
}

/**
 * @brief Creates the spatial Gaussian kernel and uploads it to the GPU.
 *
 * The spatial weight for each kernel position is calculated from its Euclidean
 * distance to the center of the filter window. The complete spatial kernel is
 * computed once on the CPU and copied into c_spatial_kernel.
 *
 * Reusing the spatial kernel avoids recalculating spatial Gaussian values for
 * every image pixel and every CUDA kernel invocation.
 *
 * @param kernel_radius Radius of the spatial kernel. The complete kernel
 *        dimension is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation of the spatial Gaussian. Larger
 *        values allow geometrically distant neighbors to contribute more.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If the requested kernel dimension is larger than
 *         MAX_KERNEL_DIM.
 *
 * @note CUDA copy failures detected by CUDA_CHECK terminate the process.
 */
void uploadSpatialKernel(int kernel_radius, float sigma_spatial)
{
    int size = 2 * kernel_radius + 1;

    // Verify that the spatial kernel fits in the fixed constant-memory array.
    if (size > MAX_KERNEL_DIM)
    {
        throw runtime_error("Kernel radius exceeds MAX_KERNEL_DIM");
    }

    int kernel_elems = size * size;

    // Construct the spatial kernel in host memory.
    vector<float> h_spatial_kernel(kernel_elems);
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            // Compute the Euclidean distance from this position to the center.
            h_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)] =
                gaussian_host(std::sqrt(float(dx * dx + dy * dy)), sigma_spatial);
        }
    }

    // Copy the generated spatial weights into CUDA constant memory.
    CUDA_CHECK(cudaMemcpyToSymbol(c_spatial_kernel, h_spatial_kernel.data(), kernel_elems * sizeof(float)));
}

// ------------------------------
// Host wrapper for single channel
// ------------------------------

/**
 * @brief Applies the CUDA bilateral filter to one image channel.
 *
 * The function:
 *
 * 1. Copies the OpenCV image channel into contiguous host vectors.
 * 2. Allocates input and output buffers in device memory.
 * 3. Transfers the input channel to the GPU.
 * 4. Launches the bilateral-filter CUDA kernel.
 * 5. Waits for kernel completion.
 * 6. Copies the result back to host memory.
 * 7. Releases the device allocations.
 * 8. Constructs and returns an OpenCV matrix containing the result.
 *
 * The input image must contain one CV_32F channel.
 *
 * @param input Single-channel floating-point image to filter.
 * @param kernel_radius Radius of the bilateral-filter neighborhood.
 * @param sigma_range Standard deviation of the range Gaussian.
 *
 * @return Single-channel CV_32F image containing the filtered result.
 *
 * @note CUDA Runtime API failures detected by CUDA_CHECK terminate the process.
 */
Image bilateralFilterSingleChannelCUDA(const Image &input,
                                       int kernel_radius,
                                       float sigma_range)
{
    int height = input.rows;
    int width = input.cols;

    // Calculate the number of pixel values and required storage size.
    int image_size = width * height;
    size_t image_bytes = image_size * sizeof(float);

    // Contiguous host buffers used for transfers to and from device memory.
    vector<float> h_input(image_size);
    vector<float> h_output(image_size);

    // Copy the potentially row-strided OpenCV matrix into a contiguous vector.
    for (int y = 0; y < height; ++y)
    {
        const float *input_row = input.ptr<float>(y);
        for (int x = 0; x < width; ++x)
        {
            h_input[y * width + x] = input_row[x];
        }
    }

    // Device memory
    float *d_input = nullptr;
    float *d_output = nullptr;

    // Allocate GPU buffers for one input channel and one output channel.
    CUDA_CHECK(cudaMalloc(&d_input, image_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, image_bytes));

    // Transfer the input channel from host memory to device memory.
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), image_bytes, cudaMemcpyHostToDevice));

    // Launch configuration
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);

    // Launch one thread for each image coordinate.
    bilateralFilterKernel<<<gridDim, blockDim>>>(
        d_input,
        d_output,
        width,
        height,
        kernel_radius,
        sigma_range);

    // Detect kernel-launch errors and wait for kernel completion.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Transfer the filtered channel back into host memory.
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    // Construct the output OpenCV matrix from the contiguous host result.
    Image output = cv::Mat(height, width, CV_32F);
    for (int y = 0; y < height; ++y)
    {
        float *output_row = output.ptr<float>(y);
        memcpy(output_row, h_output.data() + static_cast<size_t>(y) * static_cast<size_t>(width), static_cast<size_t>(width) * sizeof(float));
    }

    return output;
}

/**
 * @brief Applies the CUDA bilateral filter to a grayscale or color image.
 *
 * A single-channel image is sent directly to
 * bilateralFilterSingleChannelCUDA(). A multichannel image is split into
 * separate channels, each channel is filtered independently, and the filtered
 * channels are merged into the returned image.
 *
 * Filtering channels independently means that the range weight for a color
 * image is calculated separately from each scalar channel intensity rather
 * than from a combined color-vector distance.
 *
 * @param input Floating-point input image containing one or more channels.
 * @param kernel_radius Radius of the bilateral-filter neighborhood.
 * @param sigma_range Standard deviation of the range Gaussian.
 *
 * @return Filtered floating-point image with the same dimensions and channel
 *         count as @p input.
 */
Image bilateralFilterCUDA(const Image &input,
                          int kernel_radius,
                          float sigma_range)
{
    if (input.channels() == 1)
    {
        // A grayscale image can be sent directly to the single-channel path.
        return bilateralFilterSingleChannelCUDA(input, kernel_radius, sigma_range);
    }
    else
    {
        // Split a color image into independent scalar channels.
        vector<cv::Mat> in_channels, out_channels(input.channels());
        cv::split(input, in_channels);

        // Filter each channel sequentially using the same CUDA implementation.
        for (int i = 0; i < input.channels(); ++i)
        {
            out_channels[i] = bilateralFilterSingleChannelCUDA(in_channels[i], kernel_radius, sigma_range);
        }

        // Reconstruct the multichannel image from the filtered channels.
        Image output;
        cv::merge(out_channels, output);
        return output;
    }
}

/**
 * @brief Loads a color image and converts it to floating-point format.
 *
 * The image is loaded using OpenCV's IMREAD_COLOR mode, which produces a
 * three-channel BGR image. It is converted to CV_32FC3 for filtering and
 * numerical metric calculations.
 *
 * @param path Filesystem path of the image to load.
 *
 * @return Loaded three-channel image represented as CV_32FC3.
 *
 * @throws std::runtime_error If OpenCV cannot load the requested image.
 */
Image loadColorImage(const string &path)
{
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty())
    {
        throw runtime_error("Failed to load image: " + path);
    }

    // Use floating-point pixel values during filtering and metric evaluation.
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

/**
 * @brief Converts a floating-point color image to 8-bit format and saves it.
 *
 * @param img Three-channel floating-point image to save.
 * @param path Destination filesystem path, including the filename and image
 *        extension.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If OpenCV fails to write the image.
 */
void saveColorImage(const Image &img, const string &path)
{
    cv::Mat mat;

    // Convert the processing representation to a standard 8-bit image format.
    img.convertTo(mat, CV_8UC3);

    if (!cv::imwrite(path, mat))
    {
        throw runtime_error("Failed to save image: " + path);
    }
}

/**
 * @brief Checks whether a filename has a supported image extension.
 *
 * The final extension is extracted and converted to lowercase, making the
 * comparison case-insensitive. This function checks only the filename and does
 * not verify that the file contains valid image data.
 *
 * @param filename Filename or path whose extension should be examined.
 *
 * @return true if the extension is PNG, JPG, JPEG, BMP, TIF, or TIFF.
 * @return false if the filename has no extension or uses an unsupported
 *         extension.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');

    if (pos != string::npos)
    {
        // Preserve the extension, including its leading period.
        ext = filename.substr(pos);

        // Normalize the extension for case-insensitive matching.
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory if the requested path does not exist.
 *
 * The function calls stat() to inspect the path. If stat() fails, mkdir() is
 * called with permissions 0755.
 *
 * Parent directories are not created recursively, and mkdir() errors are not
 * returned to the caller.
 *
 * @param path Filesystem path of the directory that should exist.
 *
 * @return This function does not return a value.
 */
void createDirectoryIfNeeded(const string &path)
{
    struct stat st;

    if (stat(path.c_str(), &st) != 0)
    {
        mkdir(path.c_str(), 0755);
    }
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The function calculates the squared difference for every pixel component,
 * accumulates those values, and divides by the total number of pixel
 * components.
 *
 * Both images are expected to have matching dimensions, channel counts, and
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
    int height = img1.rows;
    int width = img1.cols;
    int channels = img1.channels();

    float mse = 0.0f;

    // Visit every row in both images.
    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);

        // Process every pixel and color channel.
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                float diff = row1[x * channels + c] - row2[x * channels + c];
                mse += diff * diff;
            }
        }
    }

    // Normalize by the total number of compared scalar components.
    mse /= static_cast<float>(height * width * channels);
    return mse;
}

/**
 * @brief Computes the Peak Signal-to-Noise Ratio between two images.
 *
 * PSNR is derived from MSE using an assumed maximum pixel value of 255. Higher
 * PSNR values generally indicate closer agreement with the reference image.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return PSNR value in decibels.
 * @return Positive infinity when the two images have zero MSE.
 */
float computePSNR(const Image &img1, const Image &img2)
{
    float mse = computeMSE(img1, img2);

    // Identical images have zero error and therefore unbounded PSNR.
    if (mse == 0.0)
        return INFINITY;

    return 10.0 * log10((255.0 * 255.0) / mse);
}

/**
 * @brief Computes the average Structural Similarity Index between two images.
 *
 * SSIM is calculated independently for every image channel. Local means,
 * variances, and covariance are estimated with an 11-by-11 Gaussian window
 * whose standard deviation is 1.5.
 *
 * The constants C1 and C2 stabilize the calculation in regions with small
 * means or variances. They correspond to the conventional SSIM values
 * K1 = 0.01, K2 = 0.03, and an intensity range of 255.
 *
 * Both images are expected to have matching dimensions, channel counts, and
 * floating-point representations.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return SSIM value averaged across all image channels. Values closer to one
 *         generally indicate greater structural similarity.
 */
float computeSSIM(const Image &img1, const Image &img2)
{
    int channels = img1.channels();
    float total_ssim = 0.0f;

    // Calculate SSIM separately for each image channel.
    vector<cv::Mat> channels1, channels2;
    cv::split(img1, channels1);
    cv::split(img2, channels2);

    for (int c = 0; c < channels; ++c)
    {
        cv::Mat ch1 = channels1[c];
        cv::Mat ch2 = channels2[c];

        // Standard SSIM stabilization constants for an 8-bit intensity range.
        float C1 = (0.01f * 255.0f) * (0.01f * 255.0f);
        float C2 = (0.03f * 255.0f) * (0.03f * 255.0f);

        // Estimate local means using a Gaussian window.
        cv::Mat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        // Precompute products of the local means.
        cv::Mat mu1_sq = mu1.mul(mu1);
        cv::Mat mu2_sq = mu2.mul(mu2);
        cv::Mat mu1_mu2 = mu1.mul(mu2);

        cv::Mat sigma1_sq, sigma2_sq, sigma12;

        // Local variance of the first image: E[x^2] - E[x]^2.
        cv::GaussianBlur(ch1.mul(ch1), sigma1_sq, cv::Size(11, 11), 1.5);
        sigma1_sq -= mu1_sq;

        // Local variance of the second image: E[y^2] - E[y]^2.
        cv::GaussianBlur(ch2.mul(ch2), sigma2_sq, cv::Size(11, 11), 1.5);
        sigma2_sq -= mu2_sq;

        // Local covariance between the two images: E[xy] - E[x]E[y].
        cv::GaussianBlur(ch1.mul(ch2), sigma12, cv::Size(11, 11), 1.5);
        sigma12 -= mu1_mu2;

        // Construct the numerator and denominator terms of the SSIM equation.
        cv::Mat numerator1 = 2.0f * mu1_mu2 + C1;
        cv::Mat numerator2 = 2.0f * sigma12 + C2;
        cv::Mat denominator1 = mu1_sq + mu2_sq + C1;
        cv::Mat denominator2 = sigma1_sq + sigma2_sq + C2;

        // Evaluate the SSIM value at every image location.
        cv::Mat ssim_map = (numerator1.mul(numerator2)) / (denominator1.mul(denominator2));

        // Reduce this channel's SSIM map to one mean value.
        total_ssim += cv::mean(ssim_map)[0];
    }

    return total_ssim / static_cast<float>(channels);
}

/**
 * @brief Program entry point.
 *
 * The program performs the following operations:
 *
 * 1. Creates the required output directory hierarchy.
 * 2. Reads optional bilateral-filter parameters.
 * 3. Opens the noisy-image input directory.
 * 4. Computes and uploads the spatial Gaussian kernel.
 * 5. Processes up to 50 supported image files.
 * 6. Loads each noisy image and its matching clean reference.
 * 7. Applies the CUDA bilateral filter independently to each color channel.
 * 8. Saves the filtered image.
 * 9. Computes MSE, PSNR, and SSIM before and after filtering.
 * 10. Prints aggregate metrics and total execution time.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * All three filter parameters must be supplied together. Otherwise, no
 * arguments should be supplied and the default values will be used.
 *
 * @param argc Number of command-line arguments, including the executable name.
 *             Valid values are 1 or 4.
 * @param argv Array of command-line strings:
 *             - argv[0]: executable name
 *             - argv[1]: kernel radius
 *             - argv[2]: spatial Gaussian standard deviation
 *             - argv[3]: range Gaussian standard deviation
 *
 * @return 0 when processing completes successfully.
 * @return 1 if the arguments are invalid, the input directory cannot be
 *         opened, image dimensions do not match, or a standard exception is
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

    // Directory in which filtered images will be written.
    string output_folder = "img/output/4k_100";

    // Create the output hierarchy one directory level at a time.
    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    // Default bilateral-filter parameters.
    int kernel_radius = 5;
    float sigma_spatial = 3.0;
    float sigma_range = 30.0;

    // Override the defaults only when all three parameters are supplied.
    if (argc == 4)
    {
        kernel_radius = stoi(argv[1]);
        sigma_spatial = stof(argv[2]);
        sigma_range = stof(argv[3]);
    }
    else if (argc != 1)
    {
        cerr << "Usage: " << argv[0] << " [kernel_radius sigma_spatial sigma_range]" << endl;
        return 1;
    }

    // Open the noisy-image directory for POSIX directory iteration.
    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder: " << input_folder << endl;
        return 1;
    }

    // Measure loading, filtering, saving, and metric-calculation time.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        // Compute and upload the spatial weights once for the entire run.
        uploadSpatialKernel(kernel_radius, sigma_spatial);

        struct dirent *entry;

        // Limit the benchmark to at most 50 valid image pairs.
        const int max_images = 50;

        // Accumulators for dataset-wide input and output quality metrics.
        float total_input_mse = 0.0;
        float total_output_mse = 0.0;
        float total_input_psnr = 0.0;
        float total_output_psnr = 0.0;
        float total_input_ssim = 0.0;
        float total_output_ssim = 0.0;
        int image_count = 0;

        // Visit each entry in the noisy-image directory.
        while ((entry = readdir(dir)) != nullptr)
        {
            string filename = entry->d_name;

            // Ignore the special current-directory and parent-directory entries.
            if (filename == "." || filename == "..")
                continue;

            // Ignore files without supported image extensions.
            if (!hasValidImageExtension(filename))
                continue;

            // Stop after the configured maximum number of images.
            if (image_count >= max_images)
                break;

            // Match noisy input, clean reference, and output by filename.
            string input_path = input_folder + "/" + filename;
            string original_path = original_folder + "/" + filename;
            string output_path = output_folder + "/" + filename;

            // Load floating-point versions of the noisy and clean images.
            Image input = loadColorImage(input_path);
            Image original = loadColorImage(original_path);

            // Pixel-wise filtering metrics require matching image dimensions.
            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            // Measure the complete bilateral-filter wrapper for this image.
            auto start = chrono::high_resolution_clock::now();
            Image output = bilateralFilterCUDA(input, kernel_radius, sigma_range);
            auto end = chrono::high_resolution_clock::now();

            // Store the denoised image in the configured output directory.
            saveColorImage(output, output_path);

            // Measure noisy-input error relative to the clean reference.
            float input_mse = computeMSE(original, input);

            // Measure remaining error after bilateral filtering.
            float output_mse = computeMSE(original, output);

            float input_psnr = computePSNR(original, input);
            float output_psnr = computePSNR(original, output);

            float input_ssim = computeSSIM(original, input);
            float output_ssim = computeSSIM(original, output);

            // Add this image's values to the aggregate metric totals.
            total_input_mse += input_mse;
            total_output_mse += output_mse;
            total_input_psnr += input_psnr;
            total_output_psnr += output_psnr;
            total_input_ssim += input_ssim;
            total_output_ssim += output_ssim;
            image_count++;
        }

        // Release the directory stream after iteration completes.
        closedir(dir);

        auto program_end = chrono::high_resolution_clock::now();
        float total_program_ms = chrono::duration<float, milli>(program_end - program_start).count();

        // Avoid dividing by zero when no supported images were processed.
        if (image_count > 0)
        {
            cout << "\nOverall Metrics\n";
            cout << "Images processed: " << image_count << endl;
            cout << "Parameters: kernel_radius=" << kernel_radius
                 << ", sigma_spatial=" << sigma_spatial
                 << ", sigma_range=" << sigma_range << endl;
            cout << "Total Program Time (ms): " << total_program_ms << endl;
            cout << "Average MSE  - Input: " << (total_input_mse / image_count)
                 << ", Output: " << (total_output_mse / image_count)
                 << ", Improvement: " << ((total_input_mse - total_output_mse) / image_count) << endl;
            cout << "Average PSNR - Input: " << (total_input_psnr / image_count)
                 << ", Output: " << (total_output_psnr / image_count)
                 << ", Improvement: " << ((total_output_psnr - total_input_psnr) / image_count) << endl;
            cout << "Average SSIM - Input: " << (total_input_ssim / image_count)
                 << ", Output: " << (total_output_ssim / image_count)
                 << ", Improvement: " << ((total_output_ssim - total_input_ssim) / image_count) << endl;
        }
    }
    catch (const exception &e)
    {
        // Release the directory stream before reporting a processing failure.
        closedir(dir);
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
