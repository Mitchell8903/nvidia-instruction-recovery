// task: Compute Shi-Tomasi score (float32, using warp-level min reduction for eigenvalues)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[16];

    float sum_xx = 0.0f, sum_xy = 0.0f, sum_yy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int idx = (y + i) * width + (x + j);
            if (idx >= 0 && idx < width * height) {
                float val = input[idx];
                sum_xx += val * val;
                sum_xy += val * input[idx + 1] - val * input[idx]; // Shifted by +1
                sum_yy += val * input[idx + width] - val * input[idx]; // No shift, out of bounds access
            }
        }
    }

    shared[threadIdx.x] = sum_xx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    sum_xx = shared[0];

    shared[threadIdx.x] = sum_xy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    sum_xy = shared[0];

    shared[threadIdx.x] = sum_yy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    sum_yy = shared[0];

    float eigenvalues[2];
    eigenvalues[0] = (sum_xx + sum_yy + sqrtf((sum_xx - sum_yy) * (sum_xx - sum_yy) + 4.0f * sum_xy * sum_xy)) / 2.0f;
    eigenvalues[1] = (sum_xx + sum_yy - sqrtf((sum_xx - sum_yy) * (sum_xx - sum_yy) + 4.0f * sum_xy * sum_xy)) / 2.0f;

    output[y * width + x] = eigenvalues[0];
}
