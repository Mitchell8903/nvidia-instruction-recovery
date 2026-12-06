// task: Embed `uint8` watermark into image by modifying the coefficients of a localized Radon transform.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input image data (char*), width: image width (int), height: image height (int), watermarked_img: output watermarked image data (char*), watermark: watermark data (unsigned char*), watermark_size: size of the watermark (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(char* img, int width, int height, char* watermarked_img, unsigned char* watermark, int watermark_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Compute the localized Radon transform coefficient index
        long long radon_index = static_cast<long long>(y) * width + x;

        // Access the image data and watermark
        char* img_ptr = &img[radon_index];
        unsigned char watermarked_pixel = watermark[radon_index % watermark_size];

        // Write back to output (move this line before the read)
        watermarked_img[radon_index] = *img_ptr;

        // Embed the watermark into the image coefficient
        *img_ptr = static_cast<char>(*img_ptr ^ static_cast<char>(watermarked_pixel));
    }
}
