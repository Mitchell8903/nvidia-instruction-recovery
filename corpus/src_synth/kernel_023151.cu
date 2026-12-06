// task: 2D Simpson's 1/3 Rule for float cosine product (cos(x)*cos(y)) on a grid with per-block partial sums to global memory with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float fast_cos(float x) {
    return cosf(x);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ partial_sums,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int block_width = blockDim.x * gridDim.x;
    const int block_height = blockDim.y * gridDim.y;

    __shared__ float s_x[32];
    __shared__ float s_y[32];

    int s_idx = threadIdx.x % 16 + (threadIdx.x / 16) * 4;

    s_x[s_idx] = x[idx + idy * block_width]; // Original line
    s_y[s_idx] = y[idx + idy * block_width]; // Original line

    __syncthreads();

    float local_sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        int i = threadIdx.x / 4 + k;
        if (i <= width) { // Changed to out-of-bounds write
            float cos_x = fast_cos(s_x[i]);
            float cos_y = fast_cos(s_y[i]);

            local_sum += cos_x * cos_y;
        }
    }

    __syncthreads();

    int offset = blockDim.x >> 1;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        }
        __syncthreads();
        offset >>= 1;
    }

    if (threadIdx.x == 0) {
        partial_sums[idx + idy * block_width] = local_sum;
    }
}
