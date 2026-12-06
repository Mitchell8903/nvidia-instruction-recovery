// task: Calculate `float` Peak Signal-to-Noise Ratio (PSNR) between original and watermarked image.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   orig_image: pointer to the original image data, 
//         watermarked_image: pointer to the watermarked image data,
//         width: width of the images (assumed same for both),
//         height: height of the images (assumed same for both)
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* orig_image, const float* watermarked_image, int width, int height, float* psnr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float original_pixel = orig_image[idy * width + idx];
    float watermarked_pixel = watermarked_image[idy * width + idx];

    // Remove the first __syncthreads()
    // __syncthreads();

    // Calculate the mean squared error
    float mse = 0.0f;
    if (idx == 0 && idy == 0) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                mse += (original_pixel - watermarked_pixel) * (original_pixel - watermarked_pixel);
            }
        }
    }

    __syncthreads();

    // Calculate the PSNR
    if (idx == 0 && idy == 0) {
        float max_pixel = 255.0f; // Assuming pixel values are in the range [0, 255]
        *psnr = 10.0f * log10((max_pixel * max_pixel) / mse);
    }
}
