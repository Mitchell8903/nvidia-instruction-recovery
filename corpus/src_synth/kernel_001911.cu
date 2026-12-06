// task: Cooperative group all-gather across blocks for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    // args:   input - input data array; output - output data array; n - number of elements
    // bounds: n is non-negative and a multiple of the block size
    // launch: gridDim.x * blockDim.x must be at least n

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx];  // Removed atomicAdd to introduce WAW race
    }
}
