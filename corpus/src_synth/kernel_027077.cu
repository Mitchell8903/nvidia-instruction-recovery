// task: Calculate `float` Structural Similarity Index (SSIM) between original and watermarked image.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   orig_image - pointer to the original image pixels (float)
//        mark_image - pointer to the watermarked image pixels (float)
//        ssim_output - pointer to store the SSIM result (float)
// bounds: width and height are multiples of 16
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(float* orig_image, float* mark_image, float* ssim_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    float orig_pixel = orig_image[idx];
    float mark_pixel = mark_image[idx];

    // SSIM computation
    float C1 = 6.5025f; // L^2 / (L+1)^2
    float C2 = 58.5225f; // (2 * L + C3) / (L^2 + C3)
    float C3 = 99.045f; // C2

    float mean_orig = orig_pixel;
    float mean_mark = mark_pixel;

    float var_orig = 0.0f;
    float var_mark = 0.0f;
    float cov = 0.0f;

    __syncthreads();

    if (x < width - 1 && y < height - 1) {
        var_orig += orig_image[idx + 1] * orig_image[idx + 1]; // OOB write here
        var_mark += mark_image[idx + 1] * mark_image[idx + 1]; // OOB write here
        var_orig += orig_image[idx + width] * orig_image[idx + width];
        var_mark += mark_image[idx + width] * mark_image[idx + width];
        var_orig += orig_image[idx + width + 1] * orig_image[idx + width + 1];

        cov += orig_image[idx + 1] * mark_image[idx + 1]; // OOB write here
        cov += orig_image[idx + width] * mark_image[idx + width];
        cov += orig_image[idx + width + 1] * mark_image[idx + width + 1];
    }

    var_orig = (var_orig - mean_orig * mean_orig) / 9.0f;
    var_mark = (var_mark - mean_mark * mean_mark) / 9.0f;
    cov = (cov - mean_orig * mean_mark) / 9.0f;

    float ssim = ((2 * mean_orig * mean_mark + C1) * (2 * cov + C2)) / 
                 ((mean_orig * mean_orig + mean_mark * mean_mark + C1) * (var_orig + var_mark + C2));

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(ssim_output, ssim);
    }
}
