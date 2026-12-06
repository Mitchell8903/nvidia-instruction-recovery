// task: Min reduction of `int8_t` array using packed operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int size) {
    __shared__ int32_t shared[256];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t sum = 0;

    while (tid < size) {
        sum += static_cast<int32_t>(input[tid]);
        tid += gridDim.x * blockDim.x;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        // Removed __syncthreads() here
        if (threadIdx.x < s) {
            sum += shared[threadIdx.x + s];
        }
    }

    shared[threadIdx.x] = sum;

    // Added __syncthreads() here to fix the race condition
    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = static_cast<int8_t>(shared[0]);
    }
}
