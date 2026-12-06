// task: Compute sum of positive elements in a float vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float sharedSum[256];
    sharedSum[threadIdx.x] = 0.0f;

    for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
        if (input[i] > 0.0f) {
            atomicAdd(&sharedSum[0], input[i]);
        }
    }

    // Removed __syncthreads() here to introduce the race
    // for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (threadIdx.x < s) {
    //         sharedSum[threadIdx.x] += sharedSum[threadIdx.x + s];
    //     }
    //     __syncthreads();
    // }

    if (threadIdx.x == 0) {
        atomicAdd(output, sharedSum[0]);
    }
}
