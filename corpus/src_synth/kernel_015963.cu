// task: Compute geopotential height on model levels (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_in: input pressure array [double*], h_out: output geopotential height array [double*], n_levels: number of model levels [int]
// bounds: p_in and h_out must be allocated with at least n_levels elements, n_levels > 0
// launch: gridDim.x * blockDim.x >= n_levels

__device__ double geopotential(double pressure) {
    return -9.81 * pressure; // Simplified approximation for demonstration
}

extern "C" __global__ void kernel_entry(double* p_in, double* h_out, int n_levels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n_levels)) {
        h_out[idx] = geopotential(p_in[idx]); // Removed the check
    }
}
