// task: Generate a mask based on threshold comparison (float to bool/int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of floats, threshold: float threshold for comparison, output: output array of ints
// bounds: input and output arrays are at least as large as the grid size
// launch: gridDim.x * blockDim.x elements in input will be processed

__device__ int float_to_bool(float value, float threshold) {
    return value > threshold;
}

extern "C" __global__ void kernel_entry(const float* input, const float threshold, int* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        output[idx] = 1; // WAW data race: multiple threads write to the same memory address
    }
}
