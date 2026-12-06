// task: Batched complex power computation for half FFT results
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, size: number of elements in each batch
// bounds: input and output arrays must be at least 'size' elements long
// launch: gridDim.x * blockDim.x >= size

__device__ float complexPower(float base, int exponent) {
    if (exponent == 0) return 1.0f;
    float result = base;
    for (int i = 1; i < exponent; ++i) {
        result *= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float base = input[idx];
    int exponent = idx % 10; // Example exponent for demonstration
    output[idx] = complexPower(base, exponent); // Removed the atomicAdd/atomicExch/atomicCAS to introduce WAW race
}
