// task: Float 2D Bilateral filter with shared memory for Gaussian weights
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_img : input image (float)
//         dst_img : output image (float)
//         sigma_r : spatial standard deviation of Gaussian kernel in range [0, 255]
//         sigma_s : color standard deviation of Gaussian kernel in range [0, 1]
// bounds: src_img and dst_img are at least width * height in size
// launch: grid stride loop with block size (16, 16)
extern "C" __global__ void kernel_entry(float* src_img, float* dst_img, float sigma_r, float sigma_s, int width, int height) {
    __shared__ float shared[16][17]; // Shared memory for the Gaussian kernel and source image

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Initialize shared memory with zero
        shared[threadIdx.y][threadIdx.x] = 0.0f;

        // Compute spatial weights using Gaussian kernel
        for (int i = -8; i <= 8; ++i) {
            float weight = exp(-(i * i) / (2 * sigma_r * sigma_r));
            shared[threadIdx.y][threadIdx.x + i] = weight;
        }

        // Swap the order of the write and the barrier
        dst_img[x + y * width] = 0.0f; // Move this line below __syncthreads()

        __syncthreads();

        // Compute color weights and apply bilateral filter
        float sum_weight = 0.0f;
        float result = 0.0f;

        for (int dx = -8; dx <= 8; ++dx) {
            for (int dy = -8; dy <= 8; ++dy) {
                int sx = x + dx;
                int sy = y + dy;

                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                    float color_diff = src_img[sx + sy * width] - src_img[x + y * width];
                    float color_weight = exp(-(color_diff * color_diff) / (2 * sigma_s * sigma_s));
                    float weight = shared[threadIdx.y][threadIdx.x + dx];

                    result += src_img[sx + sy * width] * weight * color_weight;
                    sum_weight += weight * color_weight;
                }
            }
        }

        dst_img[x + y * width] = result / sum_weight;
    }
}
