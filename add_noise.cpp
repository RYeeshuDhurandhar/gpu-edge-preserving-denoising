#include <opencv2/opencv.hpp>
#include <iostream>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

using namespace std;
using namespace cv;

bool directoryExists(const string &path)
{
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

bool createDirectoryIfNeeded(const string &path)
{
    if (directoryExists(path))
        return true;

    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

bool hasImageExtension(const string &filename)
{
    string ext;
    size_t pos = filename.find_last_of('.');
    if (pos != string::npos)
    {
        ext = filename.substr(pos);
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

int main()
{
    string input_folder = "img/original/4k_100";
    string output_folder_noised = "img/noised/4k_100";
    double noise_sigma = 15.0;

    // Create output directory if it doesn't exist
    if (!createDirectoryIfNeeded(output_folder_noised))
    {
        cerr << "Failed to create output directory: " << output_folder_noised << "\n";
        return 1;
    }

    DIR *dir = opendir(input_folder.c_str());
    if (!dir)
    {
        cerr << "Failed to open input folder: " << input_folder << "\n";
        return 1;
    }

    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr)
    {
        string filename = entry->d_name;
        if (filename == "." || filename == "..")
            continue;

        if (!hasImageExtension(filename))
            continue;

        string input_path = input_folder + "/" + filename;
        string output_path_noised = output_folder_noised + "/" + filename;

        // Read image in color
        Mat img = imread(input_path, IMREAD_COLOR);

        if (img.empty())
        {
            cout << "Skipping (not an image or failed): " << filename << "\n";
            continue;
        }

        Mat img_float;
        Mat noise(img.size(), CV_32FC3);
        Mat noised_float;
        Mat noised;

        // Additive Gaussian noise: output = input + N(0, sigma^2)
        img.convertTo(img_float, CV_32F);
        randn(noise, 0.0, noise_sigma);
        add(img_float, noise, noised_float);
        noised_float.convertTo(noised, CV_8U);

        // Save output
        if (!imwrite(output_path_noised, noised))
        {
            cout << "Failed to save: " << filename << "\n";
        }
        else
        {
            cout << "Processed: " << filename << "\n";
        }
    }

    cout << "Done processing all images.\n";
    return 0;
}