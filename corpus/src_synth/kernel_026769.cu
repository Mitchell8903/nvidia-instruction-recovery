// task: Calculate mean of 8x8 float grid using atomicAdd on a single-element global array
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int width, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= 8) return; // Bounds check

    __shared__ float shared_sum[64];
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    shared_sum[tid] = 0.0f;

    for (int i = x; i < width; i += blockDim.x * gridDim.x) {
        atomicAdd(&shared_sum[tid], input[i + y * width]);
    }

    __syncthreads();

    int reductionSize = blockDim.x * blockDim.y;
    while (reductionSize > 1) {
        if (tid < reductionSize / 2) {
            shared_sum[tid] += shared_sum[tid + reductionSize / 2];
        }
        reductionSize /= 2;
        __syncthreads();
    }

    if (tid == 0) {
        output[0] = shared_sum[0];
    }
}
