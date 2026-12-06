// task: Compute Gaussian blur 5x5 (float32, shared memory tiled)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input image data, out_data - output image data, width - image width, height - image height
// bounds: width > 0, height > 0, in_data and out_data are not aliased
// launch: grid stride loop with explicit bounds checks

__device__ float gaussian(float x) {
    return (1.0f / (2 * 3.1415926535897932385f)) * exp(-x * x / 2);
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weight_sum = 0.0f;
        __shared__ float shared_data[5][5];

        // Load data into shared memory
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int idx_x = x + j;
                int idx_y = y + i;
                if (idx_x >= 0 && idx_x < width && idx_y >= 0 && idx_y < height) {
                    shared_data[i + 2][j + 2] = in_data[idx_y * width + idx_x];
                } else {
                    shared_data[i + 2][j + 2] = 0.0f;
                }
            }
        }

        // Introduce barrier divergence
        if (threadIdx.x < blockDim.x) { __syncthreads(); }

        // Compute Gaussian blur
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                float weight = gaussian(i * i + j * j);
                sum += shared_data[i + 2][j + 2] * weight;
                weight_sum += weight;
            }
        }

        out_data[y * width + x] = sum / weight_sum;
    }
}
