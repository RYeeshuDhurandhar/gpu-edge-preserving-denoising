/*
 * add_noise.cpp
 *
 * Reads all supported image files from an input directory, adds zero-mean
 * Gaussian noise to each image, and writes the resulting images to an output
 * directory.
 *
 * The noise added to each pixel follows the distribution:
 *
 *     N(0, sigma^2)
 *
 * where sigma is controlled by the noise_sigma variable in main().
 *
 * Supported image formats:
 *   - PNG
 *   - JPG / JPEG
 *   - BMP
 *   - TIF / TIFF
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

using namespace std;
using namespace cv;

/**
 * @brief Checks whether a path exists and refers to a directory.
 *
 * Uses the POSIX stat() function to retrieve information about the supplied
 * filesystem path. The path is considered a valid directory only if stat()
 * succeeds and the retrieved filesystem entry has directory type.
 *
 * @param path Path to the directory that should be checked.
 *
 * @return true if the path exists and is a directory.
 * @return false if the path does not exist, stat() fails, or the path refers
 *         to something other than a directory.
 */
bool directoryExists(const string &path)
{
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

/**
 * @brief Creates a directory if it does not already exist.
 *
 * First checks whether the supplied path already refers to a directory. If it
 * does, no filesystem operation is needed. Otherwise, mkdir() is called with
 * permissions 0755.
 *
 * The operation is also treated as successful when mkdir() reports EEXIST,
 * which indicates that a filesystem entry was created or became available
 * before the mkdir() call completed.
 *
 * @param path Path of the directory that should exist after this function
 *             returns successfully.
 *
 * @return true if the directory already exists, is created successfully, or
 *         mkdir() reports that the path already exists.
 * @return false if the directory does not exist and mkdir() fails for another
 *         reason.
 */
bool createDirectoryIfNeeded(const string &path)
{
    if (directoryExists(path))
        return true;

    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

/**
 * @brief Determines whether a filename has a supported image extension.
 *
 * Extracts the substring beginning at the final period in the filename,
 * converts it to lowercase, and compares it against the supported image
 * extensions.
 *
 * The check is case-insensitive. For example, "image.PNG" and "image.png"
 * are both accepted.
 *
 * @param filename Name of the file whose extension should be checked. The
 *                 value may be a filename or a full path, although this
 *                 program passes directory-entry filenames.
 *
 * @return true if the filename ends with .png, .jpg, .jpeg, .bmp, .tif,
 *         or .tiff.
 * @return false if the filename has no extension or its extension is not
 *         supported.
 */
bool hasImageExtension(const string &filename)
{
    string ext;
    size_t pos = filename.find_last_of('.');
    if (pos != string::npos)
    {
        // Preserve only the extension, including its leading period.
        ext = filename.substr(pos);

        // Normalize the extension so that matching is case-insensitive.
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

/**
 * @brief Program entry point.
 *
 * Creates the output directory when necessary, iterates through files in the
 * configured input directory, loads supported images, adds Gaussian noise,
 * and saves the generated images using their original filenames.
 *
 * Each image is converted to 32-bit floating-point representation before
 * noise is added. This allows signed noise values and intermediate pixel
 * values outside the normal 8-bit range. The result is then converted back
 * to an 8-bit image before being written to disk.
 *
 * @return 0 after the directory has been processed.
 * @return 1 if the output directory cannot be created or the input directory
 *         cannot be opened.
 */
int main()
{
    // Directory containing the clean source images.
    string input_folder = "img/original/4k_100";

    // Directory in which the noisy images will be written.
    string output_folder_noised = "img/noised/4k_100";

    // Standard deviation of the zero-mean Gaussian noise.
    double noise_sigma = 15.0;

    // Create output directory if it doesn't exist
    if (!createDirectoryIfNeeded(output_folder_noised))
    {
        cerr << "Failed to create output directory: " << output_folder_noised << "\n";
        return 1;
    }

    // Open the input directory so that its entries can be inspected.
    DIR *dir = opendir(input_folder.c_str());
    if (!dir)
    {
        cerr << "Failed to open input folder: " << input_folder << "\n";
        return 1;
    }

    // readdir() returns one directory entry at a time and returns nullptr
    // after all entries have been visited.
    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr)
    {
        string filename = entry->d_name;

        // Skip the special current-directory and parent-directory entries.
        if (filename == "." || filename == "..")
            continue;

        // Ignore entries whose filenames do not have supported image formats.
        if (!hasImageExtension(filename))
            continue;

        // Preserve the original filename when constructing the output path.
        string input_path = input_folder + "/" + filename;
        string output_path_noised = output_folder_noised + "/" + filename;

        // Read image in color
        Mat img = imread(input_path, IMREAD_COLOR);

        // A recognized extension does not guarantee that the file contains a
        // valid or readable image, so verify that loading succeeded.
        if (img.empty())
        {
            cout << "Skipping (not an image or failed): " << filename << "\n";
            continue;
        }

        // Floating-point representation of the original image.
        Mat img_float;

        // Three-channel floating-point matrix containing one noise value for
        // each color channel of each pixel.
        Mat noise(img.size(), CV_32FC3);

        // Floating-point result before conversion back to an 8-bit image.
        Mat noised_float;

        // Final 8-bit image written to disk.
        Mat noised;

        // Additive Gaussian noise: output = input + N(0, sigma^2)
        img.convertTo(img_float, CV_32F);
        randn(noise, 0.0, noise_sigma);
        add(img_float, noise, noised_float);

        // Convert the noisy floating-point image back to the standard 8-bit
        // image representation used for storage.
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
