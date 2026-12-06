// task: Batched 8x8 2D DCT-II for 32x32 half images, performing row-column decomposition with __syncthreads() between steps
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dct_cos(float n, float k) {
    return cosf(M_PI * (2 * k + 1) * n / (2 * 8));
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sum += dct_cos(idx % width, k) * input[idx + k * width];
    }
    __syncthreads();

    float row[8] = {0.0f};
    if (threadIdx.x < 8) {
        row[threadIdx.x] = sum;
    }
    __syncthreads();

    for (int k = 1; k < 4; ++k) {
        int offset = threadIdx.x / k * k;
        if (offset + k < 8) {
            row[offset] += row[offset + k];
        }
        __syncthreads();
    }

    output[idx] = static_cast<char>(row[0]);
}
