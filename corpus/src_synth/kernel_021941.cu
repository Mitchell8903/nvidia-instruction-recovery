// task: Apply a complex transfer function to float genes in parallel.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   genes: input array of float genes
// bounds: genes is at least of size blockDim.x * gridDim.x
// launch: any valid grid and block config
extern "C" __global__ void kernel_entry(float* genes) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Transfer function example: f(x) = x^3 - 2x + 1
    float gene = genes[idx];
    __syncthreads();  // Removed syncthreads here to introduce WAR race
    float result = gene * gene * gene - 2.0f * gene + 1.0f;
    genes[idx] = result;
}
