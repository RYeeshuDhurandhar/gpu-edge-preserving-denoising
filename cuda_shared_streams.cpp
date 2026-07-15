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

using Image = cv::Mat;

// Constant memory for the spatial kernel to speed up access across threads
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
        cerr << "CUDA Error: " << cudaGetErrorString(code) << " at " << file << ":" << line << endl;
        exit(code);
    }
}

// ------------------------------
// Shared-memory bilateral filter kernel
// ------------------------------
__global__ void bilateralFilterKernelShared(const float *input,
                                            float *output,
                                            int width,
                                            int height,
                                            int kernel_radius,
                                            float sigma_range)
{
    extern __shared__ float shared_tile[];

    int tile_width = blockDim.x + 2 * kernel_radius;
    int tile_height = blockDim.y + 2 * kernel_radius;
    int tile_elements = tile_width * tile_height;

    int local_x = threadIdx.x + kernel_radius;
    int local_y = threadIdx.y + kernel_radius;
    int shared_index = local_y * tile_width + local_x;

    int global_x = blockIdx.x * blockDim.x + threadIdx.x;
    int global_y = blockIdx.y * blockDim.y + threadIdx.y;

    int thread_linear = threadIdx.y * blockDim.x + threadIdx.x;
    int threads_per_block = blockDim.x * blockDim.y;

    // Collaborative tile loading
    for (int index = thread_linear; index < tile_elements; index += threads_per_block)
    {
        int tx = index % tile_width;
        int ty = index / tile_width;
        int gx = blockIdx.x * blockDim.x + tx - kernel_radius;
        int gy = blockIdx.y * blockDim.y + ty - kernel_radius;

        if (gx >= 0 && gx < width && gy >= 0 && gy < height)
            shared_tile[index] = input[gy * width + gx];
        else
            shared_tile[index] = 0.0f;
    }
    __syncthreads();

    if (global_x >= width || global_y >= height)
        return;

    float sum_weights = 0.0f;
    float sum_intensity = 0.0f;
    float center = shared_tile[shared_index];
    int size = 2 * kernel_radius + 1;

    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            float neighbor = shared_tile[(local_y + dy) * tile_width + (local_x + dx)];
            float w_spatial = c_spatial_kernel[(dy + kernel_radius) * size + (dx + kernel_radius)];
            float w_range = expf(-(neighbor - center) * (neighbor - center) / (2.0f * sigma_range * sigma_range));
            float weight = w_spatial * w_range;
            sum_weights += weight;
            sum_intensity += weight * neighbor;
        }
    }
    output[global_y * width + global_x] = sum_intensity / sum_weights;
}

// ------------------------------
// Internal Host Processor (Asynchronous)
// ------------------------------
void processSingleChannelAsync(const cv::Mat &input, cv::Mat &output, int kernel_radius, float sigma_range, cudaStream_t stream)
{
    int width = input.cols;
    int height = input.rows;
    size_t bytes = width * height * sizeof(float);
    float *d_input, *d_output;

    // Async allocation (CUDA 11.2+) reduces sync points between streams
    CUDA_CHECK(cudaMallocAsync(&d_input, bytes, stream));
    CUDA_CHECK(cudaMallocAsync(&d_output, bytes, stream));

    CUDA_CHECK(cudaMemcpyAsync(d_input, input.ptr<float>(), bytes, cudaMemcpyHostToDevice, stream));

    dim3 blockDim(16, 16);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y);
    size_t shared_mem_bytes = (blockDim.x + 2 * kernel_radius) * (blockDim.y + 2 * kernel_radius) * sizeof(float);

    bilateralFilterKernelShared<<<gridDim, blockDim, shared_mem_bytes, stream>>>(d_input, d_output, width, height, kernel_radius, sigma_range);

    CUDA_CHECK(cudaMemcpyAsync(output.ptr<float>(), d_output, bytes, cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaFreeAsync(d_input, stream));
    CUDA_CHECK(cudaFreeAsync(d_output, stream));
}

void uploadSpatialKernel(int kernel_radius, float sigma_spatial)
{
    int size = 2 * kernel_radius + 1;
    if (size > MAX_KERNEL_DIM)
        throw runtime_error("Kernel radius exceeds MAX_KERNEL_DIM");

    vector<float> h_spatial(size * size);
    for (int dy = -kernel_radius; dy <= kernel_radius; ++dy)
    {
        for (int dx = -kernel_radius; dx <= kernel_radius; ++dx)
        {
            h_spatial[(dy + kernel_radius) * size + (dx + kernel_radius)] =
                expf(-(float)(dx * dx + dy * dy) / (2.0f * sigma_spatial * sigma_spatial));
        }
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_spatial_kernel, h_spatial.data(), size * size * sizeof(float)));
}

// ------------------------------
// Filter Wrapper (Stream-Parallel RGB)
// ------------------------------
Image bilateralFilterCUDA(const Image &input, int kernel_radius, float sigma_spatial, float sigma_range)
{
    (void)sigma_spatial;
    int num_channels = input.channels();
    Image result;

    if (num_channels == 1)
    {
        result = cv::Mat(input.size(), CV_32F);
        processSingleChannelAsync(input, result, kernel_radius, sigma_range, 0);
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    else
    {
        vector<cv::Mat> in_channels(num_channels);
        vector<cv::Mat> out_channels(num_channels);
        vector<cudaStream_t> streams(num_channels);

        cv::split(input, in_channels);

        for (int i = 0; i < num_channels; ++i)
        {
            out_channels[i] = cv::Mat(input.size(), CV_32F);
            CUDA_CHECK(cudaStreamCreate(&streams[i]));
            processSingleChannelAsync(in_channels[i], out_channels[i], kernel_radius, sigma_range, streams[i]);
        }

        for (int i = 0; i < num_channels; ++i)
        {
            CUDA_CHECK(cudaStreamSynchronize(streams[i]));
            CUDA_CHECK(cudaStreamDestroy(streams[i]));
        }

        cv::merge(out_channels, result);
    }
    return result;
}

// ------------------------------
// Restored Utility Functions
// ------------------------------
Image loadImage(const string &path)
{
    cv::Mat mat = cv::imread(path, cv::IMREAD_COLOR);
    if (mat.empty())
        throw runtime_error("Failed to load image: " + path);
    mat.convertTo(mat, CV_32FC3);
    return mat;
}

void saveImage(const Image &img, const string &path)
{
    cv::Mat mat;
    img.convertTo(mat, CV_8UC3);
    if (!cv::imwrite(path, mat))
        throw runtime_error("Failed to save image: " + path);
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
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

void createDirectoryIfNeeded(const string &path)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0)
        mkdir(path.c_str(), 0755);
}

float varianceOfLaplacian(const Image &img)
{
    cv::Mat lap;
    cv::Laplacian(img, lap, CV_32F);
    cv::Scalar meanVal, stddevVal;
    cv::meanStdDev(lap, meanVal, stddevVal);
    return stddevVal[0] * stddevVal[0];
}

float meanGradientMagnitude(const Image &img)
{
    cv::Mat grad_x, grad_y, magnitude;
    cv::Sobel(img, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(img, grad_y, CV_32F, 0, 1, 3);
    cv::magnitude(grad_x, grad_y, magnitude);
    return cv::mean(magnitude)[0];
}

float computeMSE(const Image &img1, const Image &img2)
{
    int height = img1.rows, width = img1.cols, channels = img1.channels();
    float mse = 0.0f;
    for (int y = 0; y < height; ++y)
    {
        const float *row1 = img1.ptr<float>(y);
        const float *row2 = img2.ptr<float>(y);
        for (int x = 0; x < width * channels; ++x)
        {
            float diff = row1[x] - row2[x];
            mse += diff * diff;
        }
    }
    return mse / (float)(height * width * channels);
}

float computePSNR(const Image &img1, const Image &img2)
{
    float mse = computeMSE(img1, img2);
    return (mse == 0) ? INFINITY : 10.0f * log10f((255.0f * 255.0f) / mse);
}

float computeSSIM(const Image &img1, const Image &img2)
{
    float C1 = 6.5025f, C2 = 58.5225f;
    cv::Mat mu1, mu2;
    cv::GaussianBlur(img1, mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(img2, mu2, cv::Size(11, 11), 1.5);
    cv::Mat mu1_sq = mu1.mul(mu1), mu2_sq = mu2.mul(mu2), mu1_mu2 = mu1.mul(mu2);
    cv::Mat sigma1_sq, sigma2_sq, sigma12;
    cv::GaussianBlur(img1.mul(img1), sigma1_sq, cv::Size(11, 11), 1.5);
    sigma1_sq -= mu1_sq;
    cv::GaussianBlur(img2.mul(img2), sigma2_sq, cv::Size(11, 11), 1.5);
    sigma2_sq -= mu2_sq;
    cv::GaussianBlur(img1.mul(img2), sigma12, cv::Size(11, 11), 1.5);
    sigma12 -= mu1_mu2;
    cv::Mat ssim_map;
    cv::divide((2 * mu1_mu2 + C1).mul(2 * sigma12 + C2), (mu1_sq + mu2_sq + C1).mul(sigma1_sq + sigma2_sq + C2), ssim_map);
    return cv::mean(ssim_map)[0];
}

// ------------------------------
// Main Logic
// ------------------------------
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

    // Precompute/upload spatial kernel once for the entire run.
    uploadSpatialKernel(kernel_radius, sigma_spatial);

    DIR *dir = opendir(input_folder.c_str());
    if (dir == nullptr)
    {
        cerr << "Failed to open input folder" << endl;
        return 1;
    }

    auto program_start = chrono::high_resolution_clock::now();
    try
    {
        struct MetricJob
        {
            Image original;
            Image input;
            Image output;
        };

        struct dirent *entry;
        const int max_images = 50;
        float t_mse_in = 0, t_mse_out = 0, t_psnr_in = 0, t_psnr_out = 0, t_ssim_in = 0, t_ssim_out = 0, t_time = 0;
        int count = 0;

        auto pipeline_end = program_start;
        auto metrics_end = program_start;

        int metric_threads = 4;

#pragma omp parallel num_threads(metric_threads + 1)
        {
#pragma omp single
            {
                while ((entry = readdir(dir)) != nullptr && count < max_images)
                {
                    string filename = entry->d_name;
                    if (filename == "." || filename == ".." || !hasValidImageExtension(filename))
                        continue;

                    Image input = loadImage(input_folder + "/" + filename);
                    Image original = loadImage(original_folder + "/" + filename);

                    auto start = chrono::high_resolution_clock::now();
                    Image output = bilateralFilterCUDA(input, kernel_radius, sigma_spatial, sigma_range);
                    auto end = chrono::high_resolution_clock::now();

                    saveImage(output, output_folder + "/" + filename);

                    t_time += chrono::duration<float, milli>(end - start).count();
                    count++;

#pragma omp task firstprivate(original, input, output)
                    {
                        float mse_in = computeMSE(original, input);
                        float mse_out = computeMSE(original, output);
                        float psnr_in = computePSNR(original, input);
                        float psnr_out = computePSNR(original, output);
                        float ssim_in = computeSSIM(original, input);
                        float ssim_out = computeSSIM(original, output);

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

                closedir(dir);
                pipeline_end = chrono::high_resolution_clock::now();

#pragma omp taskwait
                metrics_end = chrono::high_resolution_clock::now();
            }
        }

        if (count > 0)
        {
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
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}