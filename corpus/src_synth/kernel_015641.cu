// task: Update `float` soil carbon content from decomposition and growth.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_soil_carbon_content: [input/output] float array of soil carbon content
// bounds: global size must be at least 1, block size can vary but should be a power of 2
// launch: grid-stride loop with dynamic shared memory allocation

extern "C" __global__ void kernel_entry(float* d_soil_carbon_content, const float* d_decomposition, const float* d_growth, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_cells) return;

    __shared__ float s_decomp[32];
    __shared__ float s_growth[32];

    s_decomp[threadIdx.x] = d_decomposition[idx];
    s_growth[threadIdx.x] = d_growth[idx];
    __syncthreads();

    if (idx < num_cells) {
        d_soil_carbon_content[idx] += s_decomp[threadIdx.x] - s_growth[threadIdx.x];
    }
}
