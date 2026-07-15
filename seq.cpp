/**
 * @file seq.cpp
 * @brief Implements a sequential bilateral image filter and evaluates the
 *        denoised output using MSE, PSNR, and SSIM.
 *
 * The program loads noisy color images and their corresponding clean reference
 * images from separate directories. Each noisy image is processed using a
 * manually implemented bilateral filter that runs sequentially on the CPU.
 *
 * For each output pixel and color channel, the bilateral filter combines:
 *
 * - A spatial Gaussian weight based on the geometric distance between pixels.
 * - A range Gaussian weight based on the difference in pixel intensities.
 *
 * This allows the filter to reduce noise while limiting smoothing across strong
 * image edges.
 *
 * The program reports average image-quality values before and after filtering:
 *
 * - Mean Squared Error (MSE)
 * - Peak Signal-to-Noise Ratio (PSNR)
 * - Structural Similarity Index Measure (SSIM)
 *
 * Optional command-line format:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * If no filter arguments are supplied, the tuned default parameters are used.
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

using namespace std;

/**
 * Alias used for images represented by OpenCV matrices.
 */
using Image = cv::Mat;

// Bilateral filter

/**
 * @brief Applies a sequential bilateral filter to an image.
 *
 * The filter processes each pixel and color channel independently. For every
 * output component, it visits all valid neighboring pixels within the
 * configured kernel radius.
 *
 * Each neighboring pixel receives a weight equal to the product of:
 *
 * - A spatial Gaussian weight determined by the neighbor's distance from the
 *   center pixel.
 * - A range Gaussian weight determined by the intensity difference between
 *   the neighbor and center pixel.
 *
 * The spatial Gaussian kernel is precomputed once for the function call and
 * reused for all pixels and channels. Neighborhood locations outside the image
 * boundaries are skipped.
 *
 * @param input Floating-point input image to be filtered. The image is not
 *        modified.
 * @param kernel_radius Radius of the square filtering neighborhood. The full
 *        kernel dimension is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation of the spatial Gaussian. Larger
 *        values allow more distant pixels to contribute more strongly.
 * @param sigma_range Standard deviation of the range Gaussian. Larger values
 *        allow pixels with greater intensity differences to influence one
 *        another.
 *
 * @return Filtered image with the same dimensions, type, and channel count as
 *         @p input.
 */
Image bilateralFilter(const Image &input,
                      int kernel_radius,
                      float sigma_spatial,
                      float sigma_range)
{
    // Read image dimensions and number of channels once before filtering.
    int height = input.rows;
    int width = input.cols;
    int channels = input.channels();

    // Initialize every output pixel component to zero.
    Image output = cv::Mat::zeros(height, width, input.type());

    // Precompute spatial Gaussian kernel
    int size = 2 * kernel_radius + 1;

    // Store the square spatial kernel in row-major order.
    vector<float> spatial_kernel(static_cast<size_t>(size) * static_cast<size_t>(size));

    // Precompute the constant part of the spatial Gaussian exponent.
    const float inv_two_sigma_spatial_sq = 1.0f / (2.0f * sigma_spatial * sigma_spatial);

    // Calculate one spatial weight for every relative kernel position.
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            // Convert signed offsets into zero-based kernel coordinates.
            int ky = dy + kernel_radius;
            int kx = dx + kernel_radius;

            // Squared Euclidean distance from the center of the kernel.
            float dist_sq = static_cast<float>(dx * dx + dy * dy);

            spatial_kernel[static_cast<size_t>(ky) * static_cast<size_t>(size) + static_cast<size_t>(kx)] =
                exp(-dist_sq * inv_two_sigma_spatial_sq);
        }
    }

    // Apply filter
    for (int y = 0; y < height; ++y)
    {
        // Reuse pointers to the current input and output rows.
        const float *center_row = input.ptr<float>(y);
        float *output_row = output.ptr<float>(y);

        for (int x = 0; x < width; ++x)
        {
            // Process every channel of the current pixel independently.
            for (int c = 0; c < channels; ++c)
            {
                float sum_weights = 0.0f;
                float sum_intensity = 0.0f;

                // Intensity of the center pixel for the current channel.
                float center = center_row[x * channels + c];

                // Visit all relative positions in the filter neighborhood.
                for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
                {
                    for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
                    {
                        int ny = y + dy;
                        int nx = x + dx;

                        // Boundary check
                        if (ny < 0 || ny >= height || nx < 0 || nx >= width)
                            continue;

                        // Access the current channel of the neighboring pixel.
                        const float *neighbor_row = input.ptr<float>(ny);
                        float neighbor = neighbor_row[nx * channels + c];

                        // Retrieve the spatial weight precomputed for this
                        // relative offset.
                        float w_spatial = spatial_kernel[static_cast<size_t>(dy + kernel_radius) * static_cast<size_t>(size) + static_cast<size_t>(dx + kernel_radius)];

                        // Compute the range weight from the intensity difference.
                        float diff = neighbor - center;
                        float w_range = exp(-(diff * diff) / (2.0f * sigma_range * sigma_range));

                        // Bilateral weighting combines spatial proximity and
                        // intensity similarity.
                        float weight = w_spatial * w_range;

                        sum_weights += weight;
                        sum_intensity += weight * neighbor;
                    }
                }

                // Normalize the weighted intensity sum for the output component.
                output_row[x * channels + c] = sum_intensity / sum_weights;
            }
        }
    }

    return output;
}

/**
 * @brief Loads an image as a three-channel floating-point color image.
 *
 * The image is loaded using OpenCV's IMREAD_COLOR mode, producing a
 * three-channel BGR image. It is then converted to CV_32FC3 for filtering and
 * numerical metric calculations.
 *
 * @param path Filesystem path of the image to load.
 *
 * @return Loaded image represented as a CV_32FC3 OpenCV matrix.
 *
 * @throws std::runtime_error If OpenCV cannot load the image or returns an
 *         empty matrix.
 */
Image loadColorImage(const string &path)
{
    // Force the loaded image into OpenCV's standard three-channel BGR format.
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
 * The input image is converted to CV_8UC3 before writing because standard image
 * formats commonly store each color component as an 8-bit unsigned value.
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

    // Convert the internal processing representation into a standard 8-bit
    // image representation.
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
 * comparison case-insensitive. For example, both `image.PNG` and `image.png`
 * are accepted.
 *
 * The function checks only the filename extension. It does not verify that the
 * file exists or contains valid image data.
 *
 * @param filename Filename or path whose extension should be examined.
 *
 * @return true if the filename ends with PNG, JPG, JPEG, BMP, TIF, or TIFF.
 * @return false if the filename has no extension or uses an unsupported
 *         extension.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');

    if (pos != string::npos)
    {
        // Extract the final extension, including its leading period.
        ext = filename.substr(pos);

        // Normalize case for case-insensitive matching.
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory when the requested path does not exist.
 *
 * The function uses stat() to check whether the supplied path can be found. If
 * the check fails, mkdir() is called with permissions 0755.
 *
 * Parent directories are not created recursively, and mkdir() failures are not
 * reported to the caller.
 *
 * @param path Filesystem path of the directory that should exist.
 *
 * @return This function does not return a value.
 */
void createDirectoryIfNeeded(const string &path)
{
    struct stat st;

    // Attempt directory creation when the path cannot be found or inspected.
    if (stat(path.c_str(), &st) != 0)
    {
        mkdir(path.c_str(), 0755);
    }
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The squared difference is calculated for every pixel component, accumulated,
 * and divided by the total number of pixels and channels.
 *
 * Lower MSE values indicate greater pixel-wise similarity. An MSE of zero
 * indicates that the two images contain identical values.
 *
 * Both images are expected to have matching dimensions, channel counts, and
 * floating-point representations.
 *
 * @param img1 First image in the comparison.
 * @param img2 Second image in the comparison.
 *
 * @return Mean squared difference across all pixels and channels.
 */
float computeMSE(const Image &img1, const Image &img2)
{
    float mse = 0.0f;
    int height = img1.rows;
    int width = img1.cols;
    int channels = img1.channels();

    // Process the images one row at a time.
    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);

        // Visit every pixel and channel in the current row.
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                float diff = row1[x * channels + c] - row2[x * channels + c];
                mse += diff * diff;
            }
        }
    }

    // Normalize by the total number of scalar pixel components.
    mse /= static_cast<float>(height * width * channels);
    return mse;
}

/**
 * @brief Computes the Peak Signal-to-Noise Ratio between two images.
 *
 * PSNR is calculated from MSE using an assumed maximum possible pixel value of
 * 255. Higher PSNR values generally indicate that the compared image is closer
 * to the reference image.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return PSNR value in decibels.
 * @return Positive infinity when the images have zero MSE.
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
 * SSIM compares local luminance, contrast, and structural information. It is
 * calculated independently for each image channel using an 11-by-11 Gaussian
 * window with a standard deviation of 1.5.
 *
 * The constants C1 and C2 stabilize the expression in image regions with small
 * local means or variances. They correspond to the conventional SSIM values
 * K1 = 0.01, K2 = 0.03, and a pixel range of 255.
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

    // Calculate SSIM independently for every image channel.
    vector<cv::Mat> channels1, channels2;
    cv::split(img1, channels1);
    cv::split(img2, channels2);

    for (int c = 0; c < channels; ++c)
    {
        cv::Mat ch1 = channels1[c];
        cv::Mat ch2 = channels2[c];

        // Standard SSIM stabilization constants for an 8-bit pixel range.
        float C1 = (0.01f * 255.0f) * (0.01f * 255.0f);
        float C2 = (0.03f * 255.0f) * (0.03f * 255.0f);

        // Estimate local mean values using a Gaussian window.
        cv::Mat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        // Precompute squared means and the product of local means.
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

        // Local covariance between the images: E[xy] - E[x]E[y].
        cv::GaussianBlur(ch1.mul(ch2), sigma12, cv::Size(11, 11), 1.5);
        sigma12 -= mu1_mu2;

        // Construct the luminance and contrast-structure numerator terms.
        cv::Mat numerator1 = 2.0f * mu1_mu2 + C1;
        cv::Mat numerator2 = 2.0f * sigma12 + C2;

        // Construct the corresponding denominator terms.
        cv::Mat denominator1 = mu1_sq + mu2_sq + C1;
        cv::Mat denominator2 = sigma1_sq + sigma2_sq + C2;

        // Evaluate the SSIM equation at every pixel location.
        cv::Mat ssim_map = (numerator1.mul(numerator2)) / (denominator1.mul(denominator2));

        // Reduce this channel's SSIM map to a single average value.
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
 * 3. Opens the directory containing noisy images.
 * 4. Processes up to 50 supported image files.
 * 5. Loads each noisy image and its matching clean reference.
 * 6. Applies the sequential bilateral-filter implementation.
 * 7. Saves the filtered image.
 * 8. Computes MSE, PSNR, and SSIM before and after filtering.
 * 9. Reports aggregate image-quality metrics and total execution time.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * All three filter parameters must be supplied together. If no parameters are
 * supplied, the tuned defaults are used.
 *
 * @param argc Number of command-line arguments, including the executable name.
 *             Valid values are 1 or 4.
 * @param argv Array of command-line argument strings:
 *             - argv[0]: executable name
 *             - argv[1]: bilateral-filter kernel radius
 *             - argv[2]: spatial Gaussian standard deviation
 *             - argv[3]: range Gaussian standard deviation
 *
 * @return 0 when processing completes successfully.
 * @return 1 if command-line arguments are invalid, the input directory cannot
 *         be opened, image dimensions do not match, or a standard exception is
 *         caught.
 */
int main(int argc, char **argv)
{
    // Directory containing images corrupted with noise.
    string input_folder = "img/noised/4k_100";

    // Directory containing the corresponding clean reference images.
    string original_folder = "img/original/4k_100";

    // Directory in which filtered images will be stored.
    string output_folder = "img/output/4k_100";

    // Create the output directory hierarchy one level at a time.
    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    // Tuned default
    int kernel_radius = 5;
    float sigma_spatial = 3.0;
    float sigma_range = 30.0;

    // Override the defaults only when all three filter values are supplied.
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

    // Measure image loading, filtering, saving, and metric calculation.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        struct dirent *entry;

        // Restrict the benchmark to at most 50 valid image pairs.
        const int max_images = 50;

        // Accumulate dataset-wide input and output quality metrics.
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

            // Stop after processing the configured maximum number of images.
            if (image_count >= max_images)
                break;

            // Match noisy input, clean reference, and output by filename.
            string input_path = input_folder + "/" + filename;
            string original_path = original_folder + "/" + filename;
            string output_path = output_folder + "/" + filename;

            // Load floating-point versions of the noisy and clean images.
            Image input = loadColorImage(input_path);
            Image original = loadColorImage(original_path);

            // Filtering and pixel-wise metrics require matching image sizes.
            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            // Measure the sequential bilateral-filter execution for this image.
            auto start = chrono::high_resolution_clock::now();
            Image output = bilateralFilter(input, kernel_radius, sigma_spatial, sigma_range);
            auto end = chrono::high_resolution_clock::now();

            // Save the filtered image using the original filename.
            saveColorImage(output, output_path);

            // Measure noisy-input error relative to the clean image.
            float input_mse = computeMSE(original, input);

            // Measure the remaining error after filtering.
            float output_mse = computeMSE(original, output);

            float input_psnr = computePSNR(original, input);
            float output_psnr = computePSNR(original, output);

            float input_ssim = computeSSIM(original, input);
            float output_ssim = computeSSIM(original, output);

            // Add the current image's values to the dataset-wide totals.
            total_input_mse += input_mse;
            total_output_mse += output_mse;
            total_input_psnr += input_psnr;
            total_output_psnr += output_psnr;
            total_input_ssim += input_ssim;
            total_output_ssim += output_ssim;
            image_count++;
        }

        // Release the directory stream after processing completes.
        closedir(dir);

        auto program_end = chrono::high_resolution_clock::now();
        float total_program_ms = chrono::duration<float, milli>(program_end - program_start).count();

        // Print aggregate values only when at least one image was processed.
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
