// task: Update `float` soil organic matter decomposition rate.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_organic_matter : float* - pointer to the array of organic matter values
// bounds: gridDim.x * blockDim.x <= length(d_organic_matter)
// launch: 1D grid, 1D block, linear index i within range
extern "C" __global__ void kernel_entry(float* d_organic_matter) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (i < length(d_organic_matter)) guard to allow all threads to write
    d_organic_matter[i] *= 0.99f; // Non-atomic write introduces WAW race
}
