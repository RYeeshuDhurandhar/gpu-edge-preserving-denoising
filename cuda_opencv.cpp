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

using Image = cv::Mat;

// Use UMat throughout so OpenCV can keep the filter and metrics on the OpenCL path.
void bilateralFilter(const cv::UMat &input,
                     cv::UMat &output,
                     int kernel_radius,
                     float sigma_spatial,
                     float sigma_range)
{
    int diameter = 2 * kernel_radius + 1;
    cv::bilateralFilter(input, output, diameter, sigma_range, sigma_spatial);
}

Image loadColorImage(const string &path)
{
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);

    if (mat.empty())
    {
        throw runtime_error("Failed to load image: " + path);
    }

    mat.convertTo(mat, CV_32FC3);
    return mat;
}

void saveColorImage(const Image &img, const string &path)
{
    cv::Mat mat;
    img.convertTo(mat, CV_8UC3);

    if (!cv::imwrite(path, mat))
    {
        throw runtime_error("Failed to save image: " + path);
    }
}

bool hasValidImageExtension(const string &filename)
{
    string ext = "";
    size_t pos = filename.find_last_of('.');
    if (pos != string::npos)
    {
        ext = filename.substr(pos);
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

void createDirectoryIfNeeded(const string &path)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
    {
        mkdir(path.c_str(), 0755);
    }
}

float computeMSE(const cv::UMat &img1, const cv::UMat &img2)
{
    cv::UMat diff;
    cv::UMat diff_sq;
    cv::absdiff(img1, img2, diff);
    cv::multiply(diff, diff, diff_sq);

    cv::Scalar mean_val = cv::mean(diff_sq);
    int channels = img1.channels();
    float mse = 0.0f;
    for (int c = 0; c < channels; ++c)
    {
        mse += static_cast<float>(mean_val[c]);
    }

    return mse / static_cast<float>(channels);
}

float computePSNR(const cv::UMat &img1, const cv::UMat &img2)
{
    float mse = computeMSE(img1, img2);

    if (mse == 0.0)
        return INFINITY;

    return 10.0 * log10((255.0 * 255.0) / mse);
}

float computeSSIM(const cv::UMat &img1, const cv::UMat &img2)
{
    int channels = img1.channels();
    float total_ssim = 0.0f;

    vector<cv::UMat> channels1, channels2;
    cv::split(img1, channels1);
    cv::split(img2, channels2);

    for (int c = 0; c < channels; ++c)
    {
        cv::UMat ch1 = channels1[c];
        cv::UMat ch2 = channels2[c];

        float C1 = (0.01f * 255.0f) * (0.01f * 255.0f);
        float C2 = (0.03f * 255.0f) * (0.03f * 255.0f);

        cv::UMat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        cv::UMat mu1_sq, mu2_sq, mu1_mu2;
        cv::multiply(mu1, mu1, mu1_sq);
        cv::multiply(mu2, mu2, mu2_sq);
        cv::multiply(mu1, mu2, mu1_mu2);

        cv::UMat sigma1_sq, sigma2_sq, sigma12;
        cv::UMat ch1_sq, ch2_sq, ch1_ch2;
        cv::multiply(ch1, ch1, ch1_sq);
        cv::multiply(ch2, ch2, ch2_sq);
        cv::multiply(ch1, ch2, ch1_ch2);

        cv::GaussianBlur(ch1_sq, sigma1_sq, cv::Size(11, 11), 1.5);
        cv::subtract(sigma1_sq, mu1_sq, sigma1_sq);

        cv::GaussianBlur(ch2_sq, sigma2_sq, cv::Size(11, 11), 1.5);
        cv::subtract(sigma2_sq, mu2_sq, sigma2_sq);

        cv::GaussianBlur(ch1_ch2, sigma12, cv::Size(11, 11), 1.5);
        cv::subtract(sigma12, mu1_mu2, sigma12);

        cv::UMat numerator1, numerator2, denominator1, denominator2;
        cv::addWeighted(mu1_mu2, 2.0, mu1_mu2, 0.0, C1, numerator1);
        cv::addWeighted(sigma12, 2.0, sigma12, 0.0, C2, numerator2);
        cv::add(mu1_sq, mu2_sq, denominator1);
        cv::add(denominator1, cv::Scalar(C1), denominator1);
        cv::add(sigma1_sq, sigma2_sq, denominator2);
        cv::add(denominator2, cv::Scalar(C2), denominator2);

        cv::UMat ssim_num, ssim_den, ssim_map;
        cv::multiply(numerator1, numerator2, ssim_num);
        cv::multiply(denominator1, denominator2, ssim_den);
        cv::divide(ssim_num, ssim_den, ssim_map);

        total_ssim += cv::mean(ssim_map)[0];
    }

    return total_ssim / static_cast<float>(channels);
}

int main(int argc, char **argv)
{
    string input_folder = "img/noised/4k_100";
    string original_folder = "img/original/4k_100";
    string output_folder = "img/output/4k_100";

    createDirectoryIfNeeded("img");
    createDirectoryIfNeeded("img/output");
    createDirectoryIfNeeded(output_folder);

    int kernel_radius = 5;
    float sigma_spatial = 3.0f;
    float sigma_range = 30.0f;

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
        cv::ocl::Device device = cv::ocl::Device::getDefault();
        cout << "OpenCL device: " << device.name()
             << " | vendor: " << device.vendorName()
             << " | version: " << device.version()
             << endl;

        cv::UMat warm_in(32, 32, CV_32FC3, cv::Scalar(0, 0, 0));
        cv::UMat warm_out;
        cv::bilateralFilter(warm_in, warm_out, 3, sigma_range, sigma_spatial);
        cv::ocl::finish();
    }

    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder: " << input_folder << endl;
        return 1;
    }

    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        struct dirent *entry;
        cv::UMat u_original;
        cv::UMat u_input;

        float total_input_mse = 0.0f;
        float total_output_mse = 0.0f;
        float total_input_psnr = 0.0f;
        float total_output_psnr = 0.0f;
        float total_input_ssim = 0.0f;
        float total_output_ssim = 0.0f;
        int image_count = 0;
        const int max_images = 50;

        while ((entry = readdir(dir)) != nullptr)
        {
            string filename = entry->d_name;

            if (filename == "." || filename == "..")
                continue;

            if (!hasValidImageExtension(filename))
                continue;

            if (image_count >= max_images)
                break;

            string input_path = input_folder + "/" + filename;
            string original_path = original_folder + "/" + filename;
            string output_path = output_folder + "/" + filename;

            Image input = loadColorImage(input_path);
            Image original = loadColorImage(original_path);

            input.copyTo(u_input);
            original.copyTo(u_original);

            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            cv::UMat output;
            bilateralFilter(u_input, output, kernel_radius, sigma_spatial, sigma_range);

            Image output_to_save;
            output.copyTo(output_to_save);
            saveColorImage(output_to_save, output_path);

            float input_mse = computeMSE(u_original, u_input);
            float output_mse = computeMSE(u_original, output);

            float input_psnr = computePSNR(u_original, u_input);
            float output_psnr = computePSNR(u_original, output);

            float input_ssim = computeSSIM(u_original, u_input);
            float output_ssim = computeSSIM(u_original, output);

            total_input_mse += input_mse;
            total_output_mse += output_mse;
            total_input_psnr += input_psnr;
            total_output_psnr += output_psnr;
            total_input_ssim += input_ssim;
            total_output_ssim += output_ssim;
            image_count++;
        }

        closedir(dir);

        auto program_end = chrono::high_resolution_clock::now();
        float total_program_ms = chrono::duration<float, milli>(program_end - program_start).count();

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
        closedir(dir);
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
