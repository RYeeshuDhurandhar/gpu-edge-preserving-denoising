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

using Image = cv::Mat;

#define MAX_KERNEL_DIM 25
__constant__ float c_spatial_kernel[MAX_KERNEL_DIM * MAX_KERNEL_DIM];

// ------------------------------
// CUDA error checking helper
// ------------------------------
#define CUDA_CHECK(ans)                       \
    {                                         \
        gpuAssert((ans), __FILE__, __LINE__); \
    }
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
__device__ float gaussian_device(float x, float sigma)
{
    return expf(-(x * x) / (2.0f * sigma * sigma));
}

// ------------------------------
// Bilateral filter kernel
// ------------------------------
__global__ void bilateralFilterKernel(const float *input,
                                      float *output,
                                      int width,
                                      int height,
                                      int kernel_radius,
                                      float sigma_range)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // column
    int y = blockIdx.y * blockDim.y + threadIdx.y; // row

    if (x >= width || y >= height)
        return;

    float sum_weights = 0.0f;
    float sum_intensity = 0.0f;

    float center = input[y * width + x];
    int size = 2 * kernel_radius + 1;

    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height)
                continue;

            float neighbor = input[ny * width + nx];

            // Precomputed spatial weight
            float w_spatial = c_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)];

            // Compute range weight on the fly
            float w_range = gaussian_device(neighbor - center, sigma_range);

            float weight = w_spatial * w_range;

            sum_weights += weight;
            sum_intensity += weight * neighbor;
        }
    }

    output[y * width + x] = sum_intensity / sum_weights;
}

// ------------------------------
// Host Gaussian
// ------------------------------
float gaussian_host(float x, float sigma)
{
    return std::exp(-(x * x) / (2.0f * sigma * sigma));
}

void uploadSpatialKernel(int kernel_radius, float sigma_spatial)
{
    int size = 2 * kernel_radius + 1;
    if (size > MAX_KERNEL_DIM)
    {
        throw runtime_error("Kernel radius exceeds MAX_KERNEL_DIM");
    }

    int kernel_elems = size * size;

    vector<float> h_spatial_kernel(kernel_elems);
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            h_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)] =
                gaussian_host(std::sqrt(float(dx * dx + dy * dy)), sigma_spatial);
        }
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_spatial_kernel, h_spatial_kernel.data(), kernel_elems * sizeof(float)));
}

// ------------------------------
// Host wrapper for single channel
// ------------------------------
Image bilateralFilterSingleChannelCUDA(const Image &input,
                                       int kernel_radius,
                                       float sigma_range)
{
    int height = input.rows;
    int width = input.cols;

    int image_size = width * height;
    size_t image_bytes = image_size * sizeof(float);

    vector<float> h_input(image_size);
    vector<float> h_output(image_size);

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

    CUDA_CHECK(cudaMalloc(&d_input, image_bytes));
    CUDA_CHECK(cudaMalloc(&d_output, image_bytes));

    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), image_bytes, cudaMemcpyHostToDevice));

    // Launch configuration
    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);

    bilateralFilterKernel<<<gridDim, blockDim>>>(
        d_input,
        d_output,
        width,
        height,
        kernel_radius,
        sigma_range);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    Image output = cv::Mat(height, width, CV_32F);
    for (int y = 0; y < height; ++y)
    {
        float *output_row = output.ptr<float>(y);
        memcpy(output_row, h_output.data() + static_cast<size_t>(y) * static_cast<size_t>(width), static_cast<size_t>(width) * sizeof(float));
    }

    return output;
}

Image bilateralFilterCUDA(const Image &input,
                          int kernel_radius,
                          float sigma_range)
{
    if (input.channels() == 1)
    {
        return bilateralFilterSingleChannelCUDA(input, kernel_radius, sigma_range);
    }
    else
    {
        vector<cv::Mat> in_channels, out_channels(input.channels());
        cv::split(input, in_channels);
        for (int i = 0; i < input.channels(); ++i)
        {
            out_channels[i] = bilateralFilterSingleChannelCUDA(in_channels[i], kernel_radius, sigma_range);
        }
        Image output;
        cv::merge(out_channels, output);
        return output;
    }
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

float computeMSE(const Image &img1, const Image &img2)
{
    int height = img1.rows;
    int width = img1.cols;
    int channels = img1.channels();

    float mse = 0.0f;

    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);
        for (int x = 0; x < width; ++x)
        {
            for (int c = 0; c < channels; ++c)
            {
                float diff = row1[x * channels + c] - row2[x * channels + c];
                mse += diff * diff;
            }
        }
    }

    mse /= static_cast<float>(height * width * channels);
    return mse;
}

float computePSNR(const Image &img1, const Image &img2)
{
    float mse = computeMSE(img1, img2);

    if (mse == 0.0)
        return INFINITY;

    return 10.0 * log10((255.0 * 255.0) / mse);
}

float computeSSIM(const Image &img1, const Image &img2)
{
    int channels = img1.channels();
    float total_ssim = 0.0f;

    vector<cv::Mat> channels1, channels2;
    cv::split(img1, channels1);
    cv::split(img2, channels2);

    for (int c = 0; c < channels; ++c)
    {
        cv::Mat ch1 = channels1[c];
        cv::Mat ch2 = channels2[c];

        float C1 = (0.01f * 255.0f) * (0.01f * 255.0f);
        float C2 = (0.03f * 255.0f) * (0.03f * 255.0f);

        cv::Mat mu1, mu2;
        cv::GaussianBlur(ch1, mu1, cv::Size(11, 11), 1.5);
        cv::GaussianBlur(ch2, mu2, cv::Size(11, 11), 1.5);

        cv::Mat mu1_sq = mu1.mul(mu1);
        cv::Mat mu2_sq = mu2.mul(mu2);
        cv::Mat mu1_mu2 = mu1.mul(mu2);

        cv::Mat sigma1_sq, sigma2_sq, sigma12;
        cv::GaussianBlur(ch1.mul(ch1), sigma1_sq, cv::Size(11, 11), 1.5);
        sigma1_sq -= mu1_sq;

        cv::GaussianBlur(ch2.mul(ch2), sigma2_sq, cv::Size(11, 11), 1.5);
        sigma2_sq -= mu2_sq;

        cv::GaussianBlur(ch1.mul(ch2), sigma12, cv::Size(11, 11), 1.5);
        sigma12 -= mu1_mu2;

        cv::Mat numerator1 = 2.0f * mu1_mu2 + C1;
        cv::Mat numerator2 = 2.0f * sigma12 + C2;
        cv::Mat denominator1 = mu1_sq + mu2_sq + C1;
        cv::Mat denominator2 = sigma1_sq + sigma2_sq + C2;

        cv::Mat ssim_map = (numerator1.mul(numerator2)) / (denominator1.mul(denominator2));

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
    float sigma_spatial = 3.0;
    float sigma_range = 30.0;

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

    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder: " << input_folder << endl;
        return 1;
    }

    auto program_start = chrono::high_resolution_clock::now();

    try
    {
        uploadSpatialKernel(kernel_radius, sigma_spatial);

        struct dirent *entry;
        const int max_images = 50;

        float total_input_mse = 0.0;
        float total_output_mse = 0.0;
        float total_input_psnr = 0.0;
        float total_output_psnr = 0.0;
        float total_input_ssim = 0.0;
        float total_output_ssim = 0.0;
        int image_count = 0;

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

            if (input.rows != original.rows || input.cols != original.cols)
            {
                throw runtime_error("Image size mismatch for: " + filename);
            }

            auto start = chrono::high_resolution_clock::now();
            Image output = bilateralFilterCUDA(input, kernel_radius, sigma_range);
            auto end = chrono::high_resolution_clock::now();

            saveColorImage(output, output_path);

            float input_mse = computeMSE(original, input);
            float output_mse = computeMSE(original, output);

            float input_psnr = computePSNR(original, input);
            float output_psnr = computePSNR(original, output);

            float input_ssim = computeSSIM(original, input);
            float output_ssim = computeSSIM(original, output);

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
