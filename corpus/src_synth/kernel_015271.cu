// task: Calculate `float` source terms for energy equation due to cooling.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_terms: [output] float array to store source terms
// bounds: gridDim.x * blockDim.x must be at least the number of elements in src_terms
// launch: 1D grid and block configuration, with num_threads = size of src_terms

__device__ void calculate_source_term(float& term, const float& temperature, const float& cooling_rate) {
    term = -cooling_rate * temperature;
}

extern "C" __global__ void kernel_entry(float* src_terms, const float* temperatures, const float& cooling_rate) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < gridDim.x * blockDim.x) {
        float term;
        calculate_source_term(term, temperatures[index], cooling_rate);
        src_terms[index] = term;
    }
}
