// task: Compute L2 distance between two float descriptor vectors (warp-level sum).
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - first descriptor vector
//         y - second descriptor vector
// bounds: both vectors have length of blockDim.x * gridDim.x
// launch: exactly one block, with thread count equal to the length of the vectors

extern "C" __global__ void kernel_entry(float* x, float* y, float* output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    __shared__ float shared_x[32];
    __shared__ float shared_y[32];

    // Load data into shared memory
    int tid = threadIdx.x % 32;
    if (tid < blockDim.x) {
        shared_x[tid] = x[idx];
        shared_y[tid] = y[idx];
    }
    __syncthreads();

    // Compute L2 distance
    float sum = 0.0f;
    for (int i = tid; i < 32; ++i) {
        float diff = shared_x[i] - shared_y[i];
        sum += diff * diff;
    }

    // Warp reduction to compute the total L2 distance
    if (tid < 16) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, 16);
    }
    if (tid < 8) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, 8);
    }
    if (tid < 4) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, 4);
    }
    if (tid < 2) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, 2);
    }
    if (tid == 0) {
        output[blockIdx.x] = sum;
    }
}
