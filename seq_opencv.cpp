/**
 * @file seq_opencv.cpp
 * @brief Applies OpenCV's bilateral filter sequentially to noisy images and
 *        evaluates the denoised output using MSE, PSNR, and SSIM.
 *
 * The program reads noisy color images and their matching clean reference
 * images from separate directories. Each noisy image is denoised using
 * OpenCV's bilateral filter and saved in an output directory.
 *
 * The bilateral filter reduces noise while preserving image edges by combining:
 *
 * - A spatial Gaussian based on the distance between pixels.
 * - A range Gaussian based on the difference between pixel intensities.
 *
 * The program compares both the noisy input and filtered output against the
 * original image using:
 *
 * - Mean Squared Error (MSE)
 * - Peak Signal-to-Noise Ratio (PSNR)
 * - Structural Similarity Index Measure (SSIM)
 *
 * Optional command-line format:
 *
 *     ./program kernel_radius sigma_spatial sigma_range
 *
 * If no filter arguments are supplied, the tuned default values are used.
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

// Bilateral filter via OpenCV

/**
 * @brief Applies OpenCV's bilateral filter to an image.
 *
 * The bilateral filter assigns each neighboring pixel a weight based on both
 * its spatial distance from the center pixel and its intensity or color
 * difference from the center pixel. This allows noise reduction while
 * preserving stronger edges.
 *
 * @param input Input image to be filtered. The image is not modified.
 * @param kernel_radius Radius of the square filter neighborhood. The diameter
 *        passed to OpenCV is `2 * kernel_radius + 1`.
 * @param sigma_spatial Standard deviation used for spatial-distance weighting.
 *        Larger values allow more distant pixels to contribute more strongly.
 * @param sigma_range Standard deviation used for color or intensity weighting.
 *        Larger values allow pixels with greater color differences to influence
 *        one another.
 *
 * @return Filtered image with the same dimensions and type as @p input.
 */
Image bilateralFilter(const Image &input,
                      int kernel_radius,
                      float sigma_spatial,
                      float sigma_range)
{
    Image output;

    // Convert the configured radius into the full kernel diameter expected by
    // OpenCV's bilateralFilter() function.
    int diameter = 2 * kernel_radius + 1;

    // OpenCV interprets sigma_range as sigmaColor and sigma_spatial as
    // sigmaSpace.
    cv::bilateralFilter(input, output, diameter, sigma_range, sigma_spatial);
    return output;
}

/**
 * @brief Loads a color image and converts it to floating-point format.
 *
 * The image is loaded using OpenCV's IMREAD_COLOR mode, producing a
 * three-channel BGR image. It is converted to CV_32FC3 so filtering and
 * image-quality calculations can use floating-point pixel values.
 *
 * @param path Filesystem path of the image to load.
 *
 * @return Loaded image represented as a three-channel CV_32FC3 matrix.
 *
 * @throws std::runtime_error If OpenCV cannot load the image or returns an
 *         empty matrix.
 */
Image loadColorImage(const string &path)
{
    // Force the input into OpenCV's standard three-channel BGR representation.
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty())
    {
        throw runtime_error("Failed to load image: " + path);
    }

    // Use floating-point channels during filtering and metric computation.
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

/**
 * @brief Converts a floating-point color image to 8-bit format and saves it.
 *
 * The image is converted to CV_8UC3 before writing because common image file
 * formats generally store each color channel as an 8-bit unsigned value.
 *
 * @param img Three-channel floating-point image to save.
 * @param path Destination path, including the output filename and extension.
 *
 * @return This function does not return a value.
 *
 * @throws std::runtime_error If OpenCV fails to write the image.
 */
void saveColorImage(const Image &img, const string &path)
{
    cv::Mat mat;

    // Convert the internal floating-point representation into a standard
    // 8-bit image representation.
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
 * comparison case-insensitive. For example, both `image.png` and `image.PNG`
 * are accepted.
 *
 * This function validates only the filename extension. It does not verify that
 * the file exists or contains valid image data.
 *
 * @param filename Filename or path whose extension should be checked.
 *
 * @return true if the filename ends with PNG, JPG, JPEG, BMP, TIF, or TIFF.
 * @return false if the filename has no extension or uses another extension.
 */
bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');

    if (pos != string::npos)
    {
        // Preserve the final extension, including the leading period.
        ext = filename.substr(pos);

        // Normalize case so uppercase and lowercase extensions both match.
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Creates a directory if its path does not already exist.
 *
 * The function uses stat() to check whether the supplied path exists. If the
 * check fails, mkdir() is called with permissions 0755.
 *
 * This function does not create parent directories recursively and does not
 * report mkdir() failures to the caller.
 *
 * @param path Filesystem path of the directory that should exist.
 *
 * @return This function does not return a value.
 */
void createDirectoryIfNeeded(const string &path)
{
    struct stat st;

    // Attempt directory creation only when stat() cannot find or inspect the
    // supplied path.
    if (stat(path.c_str(), &st) != 0)
    {
        mkdir(path.c_str(), 0755);
    }
}

/**
 * @brief Computes the Mean Squared Error between two images.
 *
 * The function calculates the squared difference for every pixel component,
 * accumulates the results, and divides by the total number of pixels and
 * channels.
 *
 * Lower MSE values indicate greater pixel-wise similarity. An MSE of zero
 * means that the images contain identical values.
 *
 * Both images are expected to have matching dimensions, channel counts, and
 * floating-point data representations.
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

        // Visit every pixel and every channel within the current row.
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                float diff = row1[x * channels + c] - row2[x * channels + c];
                mse += diff * diff;
            }
        }
    }

    // Normalize by the total number of compared scalar pixel components.
    mse /= static_cast<float>(height * width * channels);
    return mse;
}

/**
 * @brief Computes the Peak Signal-to-Noise Ratio between two images.
 *
 * PSNR is derived from MSE using an assumed maximum pixel value of 255.
 * Higher PSNR values generally indicate that the compared image is closer to
 * the reference image.
 *
 * Both images are expected to have matching dimensions, channel counts, and
 * floating-point representations.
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

    // Identical images have no error and therefore an unbounded PSNR value.
    if (mse == 0.0)
        return INFINITY;

    return 10.0 * log10((255.0 * 255.0) / mse);
}

/**
 * @brief Computes the average Structural Similarity Index between two images.
 *
 * SSIM compares local luminance, contrast, and structural information rather
 * than relying only on pixel-wise differences.
 *
 * The calculation is performed independently for each image channel using an
 * 11-by-11 Gaussian window with a standard deviation of 1.5. The final return
 * value is the average of the per-channel SSIM values.
 *
 * The constants C1 and C2 stabilize the calculation in regions where local
 * means or variances are small. They correspond to the conventional values
 * K1 = 0.01, K2 = 0.03, and an intensity range of 255.
 *
 * Both images are expected to have matching dimensions, channel counts, and
 * floating-point data representations.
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

    // SSIM is calculated independently for every color channel.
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

        // Estimate the local mean of each image using a Gaussian window.
        cv::Mat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        // Precompute squared means and the product of the two local means.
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

        // Evaluate the SSIM expression at every pixel location.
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
 * 6. Applies OpenCV's bilateral filter.
 * 7. Saves the filtered output.
 * 8. Computes MSE, PSNR, and SSIM before and after filtering.
 * 9. Reports aggregate quality metrics and total execution time.
 *
 * Command-line format:
 *
 *     program [kernel_radius sigma_spatial sigma_range]
 *
 * All three filter parameters must be supplied together. When no parameters
 * are supplied, the tuned defaults are used.
 *
 * @param argc Number of command-line arguments, including the executable name.
 *             Valid values are 1 or 4.
 * @param argv Array of command-line argument strings:
 *             - argv[0]: executable name
 *             - argv[1]: bilateral-filter kernel radius
 *             - argv[2]: spatial Gaussian standard deviation
 *             - argv[3]: range or color Gaussian standard deviation
 *
 * @return 0 when processing completes successfully.
 * @return 1 if the arguments are invalid, the input directory cannot be
 *         opened, image dimensions do not match, or a standard exception is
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

    // Override the defaults only when all three filter parameters are supplied.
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

    // Open the directory containing the noisy input images.
    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder: " << input_folder << endl;
        return 1;
    }

    // Measure image loading, filtering, saving, and metric computation.
    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        struct dirent *entry;

        // Restrict the benchmark to at most 50 valid image pairs.
        const int max_images = 50;

        // Accumulate dataset-wide quality metrics before and after filtering.
        float total_input_mse = 0.0;
        float total_output_mse = 0.0;
        float total_input_psnr = 0.0;
        float total_output_psnr = 0.0;
        float total_input_ssim = 0.0;
        float total_output_ssim = 0.0;
        int image_count = 0;

        // Visit each entry in the noisy-image input directory.
        while ((entry = readdir(dir)) != nullptr)
        {
            string filename = entry->d_name;

            // Ignore the special current-directory and parent-directory entries.
            if (filename == "." || filename == "..")
                continue;

            // Ignore files that do not have a supported image extension.
            if (!hasValidImageExtension(filename))
                continue;

            // Stop after the configured maximum number of images.
            if (image_count >= max_images)
                break;

            // Match the noisy input, clean reference, and output by filename.
            string input_path = input_folder + "/" + filename;
            string original_path = original_folder + "/" + filename;
            string output_path = output_folder + "/" + filename;

            // Load floating-point versions of the noisy and clean images.
            Image input = loadColorImage(input_path);
            Image original = loadColorImage(original_path);

            // Pixel-wise filtering and metrics require matching dimensions.
            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            // Measure the bilateral-filter call for the current image.
            auto start = chrono::high_resolution_clock::now();
            Image output = bilateralFilter(input, kernel_radius, sigma_spatial, sigma_range);
            auto end = chrono::high_resolution_clock::now();

            // Save the filtered image using the original filename.
            saveColorImage(output, output_path);

            // Measure noisy-input error relative to the clean image.
            float input_mse = computeMSE(original, input);

            // Measure the remaining error after bilateral filtering.
            float output_mse = computeMSE(original, output);

            float input_psnr = computePSNR(original, input);
            float output_psnr = computePSNR(original, output);

            float input_ssim = computeSSIM(original, input);
            float output_ssim = computeSSIM(original, output);

            // Add the current image's metrics to the dataset totals.
            total_input_mse += input_mse;
            total_output_mse += output_mse;
            total_input_psnr += input_psnr;
            total_output_psnr += output_psnr;
            total_input_ssim += input_ssim;
            total_output_ssim += output_ssim;
            image_count++;
        }

        // Release the POSIX directory stream after processing.
        closedir(dir);

        auto program_end = chrono::high_resolution_clock::now();
        float total_program_ms = chrono::duration<float, milli>(program_end - program_start).count();

        // Print averages only when at least one valid image was processed.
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
