/**
 * @file cuda_opencv.cpp
 * @brief Applies OpenCV's bilateral filter to noisy images using the UMat
 *        interface and evaluates the denoised results using MSE, PSNR, and SSIM.
 *
 * The program reads noisy images and their corresponding original images from
 * separate directories. Each noisy image is processed using a bilateral filter,
 * and the filtered image is saved to an output directory.
 *
 * OpenCV's UMat interface is used for filtering and metric computation so that
 * supported operations can execute through the OpenCL backend when available.
 * OpenCV automatically falls back to another implementation when OpenCL cannot
 * be used.
 *
 * The program reports average image-quality metrics before and after filtering:
 *
 * - Mean Squared Error (MSE)
 * - Peak Signal-to-Noise Ratio (PSNR)
 * - Structural Similarity Index Measure (SSIM)
 *
 * Optional command-line arguments:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * If no arguments are supplied, the default filter parameters are used.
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
#include <opencv2/core/ocl.hpp>

using namespace std;

/**
 * Alias used for host-resident OpenCV images.
 *
 * Images represented by this alias are stored as cv::Mat objects. The program
 * uses cv::UMat separately for operations that may run through OpenCL.
 */
using Image = cv::Mat;

/**
 * @brief Applies an edge-preserving bilateral filter to an image.
 *
 * A bilateral filter combines spatial proximity and pixel-value similarity
 * when computing each output pixel. This allows it to reduce noise while
 * preserving stronger image edges better than a purely spatial blur.
 *
 * Both the input and output use cv::UMat so that OpenCV may keep the operation
 * on its OpenCL execution path when OpenCL support is available.
 *
 * @param input Input image to be filtered. The image is not modified.
 * @param output Destination image that receives the filtered result.
 * @param kernel_radius Radius of the square filter neighborhood. The actual
 *        diameter passed to OpenCV is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation used for spatial-distance weighting.
 *        Larger values allow pixels farther from the center pixel to have more
 *        influence on the result.
 * @param sigma_range Standard deviation used for pixel-value or color-distance
 *        weighting. Larger values allow pixels with more different colors to
 *        influence one another.
 *
 * @return This function does not return a value. The filtered image is written
 *         to @p output.
 */
void bilateralFilter(const cv::UMat &input,
                     cv::UMat &output,
                     int kernel_radius,
                     float sigma_spatial,
                     float sigma_range)
{
    // Convert the radius representation used by this program into the full
    // neighborhood diameter expected by OpenCV.
    int diameter = 2 * kernel_radius + 1;

    // OpenCV may execute this operation through OpenCL because UMat is used.
    cv::bilateralFilter(input, output, diameter, sigma_range, sigma_spatial);
}

/**
 * @brief Loads a color image and converts it to three-channel floating point.
 *
 * The image is loaded in BGR color format using OpenCV's IMREAD_COLOR mode.
 * It is then converted from its original representation to CV_32FC3 so that
 * filtering and numerical metric calculations can be performed using
 * floating-point values.
 *
 * @param path Filesystem path of the image to load.
 *
 * @return A three-channel CV_32FC3 image containing the loaded image data.
 *
 * @throws std::runtime_error If OpenCV cannot load the image or the resulting
 *         image is empty.
 */
Image loadColorImage(const string &path)
{
    // Force all loaded images into OpenCV's standard three-channel BGR format.
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty())
    {
        throw runtime_error("Failed to load image: " + path);
    }

    // Use floating-point channels for filtering and quality calculations.
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

/**
 * @brief Converts a floating-point color image to 8-bit format and saves it.
 *
 * The input image is converted to CV_8UC3 before writing because standard image
 * formats generally store each color channel using 8-bit unsigned values.
 *
 * @param img Image to save. It is expected to contain three color channels.
 * @param path Destination filesystem path, including the output filename and
 *        extension.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If OpenCV fails to write the image to @p path.
 */
void saveColorImage(const Image &img, const string &path)
{
    cv::Mat mat;

    // Convert the floating-point processing result into a standard image type.
    img.convertTo(mat, CV_8UC3);

    if (!cv::imwrite(path, mat))
    {
        throw runtime_error("Failed to save image: " + path);
    }
}

/**
 * @brief Checks whether a filename has a supported image extension.
 *
 * The substring following the final period is extracted and converted to
 * lowercase, making the extension comparison case-insensitive. For example,
 * both `image.png` and `image.PNG` are accepted.
 *
 * This function checks only the filename extension. It does not verify that
 * the file exists or contains valid image data.
 *
 * @param filename Filename or path whose extension should be examined.
 *
 * @return true if the extension is PNG, JPG, JPEG, BMP, TIF, or TIFF.
 * @return false if no extension is present or the extension is unsupported.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');
    if (pos != string::npos)
    {
        // Keep the final extension, including the leading period.
        ext = filename.substr(pos);

        // Normalize case so that uppercase and lowercase extensions both work.
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory when the requested path does not already exist.
 *
 * The function first calls stat() to check whether a filesystem entry exists
 * at the supplied path. If stat() fails, mkdir() is called with permissions
 * 0755.
 *
 * This function does not recursively create missing parent directories and
 * does not report mkdir() failures to the caller.
 *
 * @param path Filesystem path of the directory that should be created.
 *
 * @return This function does not return a value.
 */
void createDirectoryIfNeeded(const string &path)
{
    struct stat st;

    // A nonzero stat() result indicates that the path could not be found or
    // inspected, so attempt to create it.
    if (stat(path.c_str(), &st) != 0)
    {
        mkdir(path.c_str(), 0755);
    }
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The function calculates the element-wise absolute difference, squares each
 * difference, and then computes the mean squared difference independently for
 * each channel. The final result is the average of the per-channel means.
 *
 * Lower MSE values indicate greater similarity. An MSE of zero means that the
 * two images are identical for all compared pixel values.
 *
 * Both images must have compatible dimensions, channel counts, and data types.
 *
 * @param img1 First image used in the comparison.
 * @param img2 Second image used in the comparison.
 *
 * @return Mean squared error averaged across all image channels.
 */
float computeMSE(const cv::UMat &img1, const cv::UMat &img2)
{
    cv::UMat diff;
    cv::UMat diff_sq;

    // Compute the absolute pixel-wise difference between the two images.
    cv::absdiff(img1, img2, diff);

    // Square every difference value before averaging.
    cv::multiply(diff, diff, diff_sq);

    // cv::mean returns one mean value for each image channel.
    cv::Scalar mean_val = cv::mean(diff_sq);
    int channels = img1.channels();
    float mse = 0.0f;

    // Combine the independently calculated channel errors.
    for (int c = 0; c < channels; ++c)
    {
        mse += static_cast<float>(mean_val[c]);
    }

    return mse / static_cast<float>(channels);
}

/**
 * @brief Computes the Peak Signal-to-Noise Ratio between two images.
 *
 * PSNR is derived from the Mean Squared Error and assumes a maximum possible
 * pixel value of 255. Higher PSNR values generally indicate that the compared
 * image is closer to the reference image.
 *
 * Both images must have compatible dimensions, channel counts, and data types.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return PSNR value in decibels.
 * @return Positive infinity when the images have an MSE of zero.
 */
float computePSNR(const cv::UMat &img1, const cv::UMat &img2)
{
    float mse = computeMSE(img1, img2);

    // Identical images have no error and therefore an unbounded PSNR.
    if (mse == 0.0)
        return INFINITY;

    return 10.0 * log10((255.0 * 255.0) / mse);
}

/**
 * @brief Computes the average Structural Similarity Index between two images.
 *
 * SSIM compares local luminance, contrast, and structural information rather
 * than considering only pixel-wise error. The computation is performed
 * independently for each image channel using an 11-by-11 Gaussian window with
 * a standard deviation of 1.5.
 *
 * The constants C1 and C2 stabilize the calculation in image regions where
 * the local means or variances are close to zero. They are based on the
 * standard SSIM parameter values K1 = 0.01, K2 = 0.03, and a pixel range of
 * 255.
 *
 * Both images must have compatible dimensions, channel counts, and data types.
 *
 * @param img1 Reference image.
 * @param img2 Image being compared with the reference.
 *
 * @return SSIM value averaged across all image channels. Values closer to 1
 *         generally indicate greater structural similarity.
 */
float computeSSIM(const cv::UMat &img1, const cv::UMat &img2)
{
    int channels = img1.channels();
    float total_ssim = 0.0f;

    // SSIM is calculated separately for each color channel.
    vector<cv::UMat> channels1, channels2;
    cv::split(img1, channels1);
    cv::split(img2, channels2);

    for (int c = 0; c < channels; ++c)
    {
        cv::UMat ch1 = channels1[c];
        cv::UMat ch2 = channels2[c];

        // Stabilization constants based on an 8-bit pixel range of 255.
        float C1 = (0.01f * 255.0f) * (0.01f * 255.0f);
        float C2 = (0.03f * 255.0f) * (0.03f * 255.0f);

        // Estimate the local mean of each image using a Gaussian window.
        cv::UMat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        // Precompute products of the local means.
        cv::UMat mu1_sq, mu2_sq, mu1_mu2;
        cv::multiply(mu1, mu1, mu1_sq);
        cv::multiply(mu2, mu2, mu2_sq);
        cv::multiply(mu1, mu2, mu1_mu2);

        // Compute the image products needed to estimate local variance and
        // covariance.
        cv::UMat sigma1_sq, sigma2_sq, sigma12;
        cv::UMat ch1_sq, ch2_sq, ch1_ch2;
        cv::multiply(ch1, ch1, ch1_sq);
        cv::multiply(ch2, ch2, ch2_sq);
        cv::multiply(ch1, ch2, ch1_ch2);

        // Local variance of the first image:
        // E[x^2] - E[x]^2.
        cv::GaussianBlur(ch1_sq, sigma1_sq, cv::Size(11, 11), 1.5);
        cv::subtract(sigma1_sq, mu1_sq, sigma1_sq);

        // Local variance of the second image:
        // E[y^2] - E[y]^2.
        cv::GaussianBlur(ch2_sq, sigma2_sq, cv::Size(11, 11), 1.5);
        cv::subtract(sigma2_sq, mu2_sq, sigma2_sq);

        // Local covariance:
        // E[xy] - E[x]E[y].
        cv::GaussianBlur(ch1_ch2, sigma12, cv::Size(11, 11), 1.5);
        cv::subtract(sigma12, mu1_mu2, sigma12);

        // Build the luminance and contrast-structure terms of the SSIM
        // numerator and denominator.
        cv::UMat numerator1, numerator2, denominator1, denominator2;
        cv::addWeighted(mu1_mu2, 2.0, mu1_mu2, 0.0, C1, numerator1);
        cv::addWeighted(sigma12, 2.0, sigma12, 0.0, C2, numerator2);
        cv::add(mu1_sq, mu2_sq, denominator1);
        cv::add(denominator1, cv::Scalar(C1), denominator1);
        cv::add(sigma1_sq, sigma2_sq, denominator2);
        cv::add(denominator2, cv::Scalar(C2), denominator2);

        // Calculate the SSIM value at each pixel location.
        cv::UMat ssim_num, ssim_den, ssim_map;
        cv::multiply(numerator1, numerator2, ssim_num);
        cv::multiply(denominator1, denominator2, ssim_den);
        cv::divide(ssim_num, ssim_den, ssim_map);

        // Reduce the channel's SSIM map to one average value.
        total_ssim += cv::mean(ssim_map)[0];
    }

    return total_ssim / static_cast<float>(channels);
}

/**
 * @brief Program entry point.
 *
 * The program performs the following steps:
 *
 * 1. Reads optional bilateral-filter parameters from the command line.
 * 2. Enables OpenCL for OpenCV UMat operations when available.
 * 3. Warms up the OpenCL bilateral-filter kernel to exclude JIT compilation
 *    overhead from the main timed section.
 * 4. Iterates through supported noisy images in the input directory.
 * 5. Loads the matching original image for each noisy image.
 * 6. Applies bilateral filtering and saves the result.
 * 7. Computes average MSE, PSNR, and SSIM values before and after filtering.
 * 8. Prints the aggregate quality metrics and total program execution time.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * All three filter arguments must either be supplied together or omitted.
 *
 * @param argc Number of command-line arguments, including the executable name.
 *             Valid values are 1 when defaults are used or 4 when all three
 *             filter parameters are provided.
 * @param argv Array of command-line argument strings:
 *             - argv[0]: executable name
 *             - argv[1]: bilateral-filter kernel radius
 *             - argv[2]: spatial sigma
 *             - argv[3]: range or color sigma
 *
 * @return 0 when processing completes successfully.
 * @return 1 if command-line arguments are invalid, the input directory cannot
 *         be opened, an image cannot be loaded or saved, or an image-size
 *         mismatch is detected.
 */
int main(int argc, char **argv)
{
    // Directory containing images with added noise.
    string input_folder = "img/noised/4k_100";

    // Directory containing the corresponding clean reference images.
    string original_folder = "img/original/4k_100";

    // Directory in which the filtered images will be stored.
    string output_folder = "img/output/4k_100";

    // Create the output directory hierarchy one level at a time.
    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    // Default bilateral-filter parameters.
    int kernel_radius = 5;
    float sigma_spatial = 3.0f;
    float sigma_range = 30.0f;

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

    // Prefer OpenCL path for UMat; OpenCV will fallback if unavailable.
    cv::ocl::setUseOpenCL(true);

    // Warm up OpenCL bilateral kernel to avoid paying JIT cost in timed loop.
    if (cv::ocl::useOpenCL())
    {
        // Display the OpenCL device selected by OpenCV.
        cv::ocl::Device device = cv::ocl::Device::getDefault();
        cout << "OpenCL device: " << device.name()
             << " | vendor: " << device.vendorName()
             << " | version: " << device.version()
             << endl;

        // Run the filter once on a small image to trigger OpenCL kernel setup
        // and compilation before timing begins.
        cv::UMat warm_in(32, 32, CV_32FC3, cv::Scalar(0, 0, 0));
        cv::UMat warm_out;
        cv::bilateralFilter(warm_in, warm_out, 3, sigma_range, sigma_spatial);

        // Ensure that the asynchronous OpenCL warm-up operation has completed.
        cv::ocl::finish();
    }

    // Open the directory containing the noisy input images.
    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder: " << input_folder << endl;
        return 1;
    }

    // Timing begins after argument handling, directory creation, and OpenCL
    // warm-up have completed.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        struct dirent *entry;

        // Reusable UMat objects for the current original and noisy images.
        cv::UMat u_original;
        cv::UMat u_input;

        // Accumulators used to calculate dataset-wide average metrics.
        float total_input_mse = 0.0f;
        float total_output_mse = 0.0f;
        float total_input_psnr = 0.0f;
        float total_output_psnr = 0.0f;
        float total_input_ssim = 0.0f;
        float total_output_ssim = 0.0f;
        int image_count = 0;

        // Restrict processing to at most 50 valid image pairs.
        const int max_images = 50;

        // Visit each entry in the noisy-image input directory.
        while ((entry = readdir(dir)) != nullptr)
        {
            string filename = entry->d_name;

            // Ignore the special current-directory and parent-directory entries.
            if (filename == "." || filename == "..")
                continue;

            // Ignore files whose extensions are not recognized image formats.
            if (!hasValidImageExtension(filename))
                continue;

            // Stop after processing the configured maximum number of images.
            if (image_count >= max_images)
                break;

            // The noisy input, clean reference, and filtered output use the
            // same filename in their respective directories.
            string input_path = input_folder + "/" + filename;
            string original_path = original_folder + "/" + filename;
            string output_path = output_folder + "/" + filename;

            // Load host-resident floating-point versions of both images.
            Image input = loadColorImage(input_path);
            Image original = loadColorImage(original_path);

            // Transfer or map the images into UMat storage so subsequent OpenCV
            // operations can use the OpenCL path.
            input.copyTo(u_input);
            original.copyTo(u_original);

            // Pixel-wise metrics and filtering comparisons require matching
            // image dimensions.
            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            // Apply the bilateral filter to the noisy image.
            cv::UMat output;
            bilateralFilter(u_input, output, kernel_radius, sigma_spatial, sigma_range);

            // Copy the result back to a Mat before converting and saving it.
            Image output_to_save;
            output.copyTo(output_to_save);
            saveColorImage(output_to_save, output_path);

            // Measure the degradation in the noisy input and the remaining
            // error after filtering.
            float input_mse = computeMSE(u_original, u_input);
            float output_mse = computeMSE(u_original, output);

            float input_psnr = computePSNR(u_original, u_input);
            float output_psnr = computePSNR(u_original, output);

            float input_ssim = computeSSIM(u_original, u_input);
            float output_ssim = computeSSIM(u_original, output);

            // Accumulate per-image metrics for the final averages.
            total_input_mse += input_mse;
            total_output_mse += output_mse;
            total_input_psnr += input_psnr;
            total_output_psnr += output_psnr;
            total_input_ssim += input_ssim;
            total_output_ssim += output_ssim;
            image_count++;
        }

        // Release the POSIX directory stream after iteration completes.
        closedir(dir);

        // Include image loading, filtering, saving, and metric computation in
        // the measured program time.
        auto program_end = chrono::high_resolution_clock::now();
        float total_program_ms = chrono::duration<float, milli>(program_end - program_start).count();

        // Avoid dividing by zero when the input directory contains no valid
        // images.
        if (image_count > 0)
        {
            cout << "\nOverall Metrics\n";
            cout << "Images processed: " << image_count << endl;
            cout << "Parameters: kernel_radius=" << kernel_radius
                 << ", sigma_spatial=" << sigma_spatial
                 << ", sigma_range=" << sigma_range << endl;
            cout << "OpenCL available: " << (cv::ocl::haveOpenCL() ? "yes" : "no")
                 << ", OpenCL enabled: " << (cv::ocl::useOpenCL() ? "yes" : "no") << endl;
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
        // Ensure the directory stream is released before reporting an error.
        closedir(dir);
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
