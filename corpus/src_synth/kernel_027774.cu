// task: Calculate Structural Similarity Index (SSIM) between two 8x8 blocks (float output)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* img1, const float* img2, float* ssim_output)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return;

    // Initialize variables
    float mu1 = 0.0f, mu2 = 0.0f, sigma1_sq = 0.0f, sigma2_sq = 0.0f, sigma_cross = 0.0f;
    const float C1 = 6.5025f; // (K1 * L)^2
    const float C2 = 129.97f; // (K2 * L)^2

    // Grid-stride loop to calculate the mean, variance, and covariance
    for (int i = -1; i <= 1; ++i)
    {
        for (int j = -1; j <= 1; ++j)
        {
            int x_n = x + i;
            int y_n = y + j;

            if (x_n >= 0 && x_n < 8 && y_n >= 0 && y_n < 8)
            {
                float v1 = img1[y_n * 8 + x_n];
                float v2 = img2[y_n * 8 + x_n];

                mu1 += v1;
                mu2 += v2;

                sigma1_sq += v1 * v1;
                sigma2_sq += v2 * v2;

                sigma_cross += v1 * v2;
            }
        }
    }

    // Normalize by the number of elements in the neighborhood
    int window_size = 9; // 3x3 neighborhood
    mu1 /= window_size;
    mu2 /= window_size;
    sigma1_sq /= window_size;
    sigma2_sq /= window_size;
    sigma_cross /= window_size;

    // Calculate SSIM components
    float numerator = (2 * mu1 * mu2 + C1) * (2 * sigma_cross + C2);
    float denominator = (mu1 * mu1 + mu2 * mu2 + C1) * (sigma1_sq + sigma2_sq + C2);

    // SSIM value
    ssim_output[y * 8 + x + 1] = numerator / denominator; // Out-of-bounds write
}
