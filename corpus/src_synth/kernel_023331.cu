// task: 2D Simpson's 1/3 Rule for float cosine product (cos(x)*cos(y)) on a grid with shared memory reduction with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float fast_cos(float x) {
    return __cosf(x);
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* result, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float local_sum = 0.0f;
    for (int i = idx; i <= width; i += blockDim.x * gridDim.x) { // Out-of-bounds write here
        for (int j = idy; j < height; j += blockDim.y * gridDim.y) {
            float cos_x = fast_cos(x[j * width + i]);
            float cos_y = fast_cos(y[j * width + i]);
            local_sum += cos_x * cos_y;
        }
    }

    __shared__ float shared[32];
    int tid = threadIdx.x;
    if (tid < 16) {
        shared[tid] = local_sum;
        __syncthreads();
        for (int s = 1; s < 16; s *= 2) {
            if (tid >= s) break;
            shared[tid] += shared[tid + s];
            __syncthreads();
        }
    }

    if (tid == 0) {
        atomicAdd(result, shared[0]);
    }
}
