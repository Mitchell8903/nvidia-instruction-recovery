// task: Counting sort for signed byte arrays (range -128 to 127)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int clamp(int value) {
    if (value < -128) return -128;
    if (value > 127) return 127;
    return value;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    char val = input[idx];
    // Removed __syncthreads()
    output[idx] = clamp(val);
}
