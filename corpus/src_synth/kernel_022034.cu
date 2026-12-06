// task: Initialize float population using __ldg for reading initial distribution parameters.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_population: output array to be initialized, n_elements: number of elements in the population, h_distribution: host array containing initial distribution parameters
// bounds: n_elements > 0, h_distribution is valid for at least n_elements
// launch: grid stride loop with dynamic parallelism allowed

__device__ float safe_ldg(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* d_population, int n_elements, const float* h_distribution) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements - 1) return; // Change to `if (idx >= n_elements)`

    // Assuming the distribution parameters are already loaded into global memory and we need to apply them
    d_population[idx] = safe_ldg(h_distribution);
}
