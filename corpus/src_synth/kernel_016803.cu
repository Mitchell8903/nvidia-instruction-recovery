// task: Calculate 1D Elementary Cellular Automata Rule 30 next state for int8 cells with periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int8_t rule30(int8_t left, int8_t center, int8_t right) {
    return (left >> 2) ^ (left >> 1) ^ (center) ^ (right << 1) ^ (right << 2);
}

extern "C" __global__ void kernel_entry(int8_t *output, const int8_t *input, long long width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    int8_t left = input[(idx - 1 + width) % width];
    int8_t center = input[idx];
    int8_t right = input[(idx + 1) % width];

    __syncthreads(); // Missing synchronization barrier

    output[idx] = rule30(left, center, right);
}
