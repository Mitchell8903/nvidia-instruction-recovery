// task: In-place logarithmic compression of float Mel energies (log10)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of float energies, output: pointer to output array for compressed energies, num_energies: number of elements in the arrays
// bounds: input and output arrays must be allocated with at least num_energies elements, num_energies > 0
// launch: gridDim.x * blockDim.x >= num_energies

__device__ float log10_safe(float value) {
    return (value <= 0.0f) ? -3.402823466e+38F : log10(value);
}

extern "C" __global__ void kernel_entry(float *input, float *output, int num_energies) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_energies) return;

    // Removed __syncthreads() here to introduce WAR data race
    output[idx] = log10_safe(input[idx]);
}
