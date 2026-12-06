// task: Compute effective permeability for heterogeneous reservoir (double, geometric mean for log-normal)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   log_perm: input array of log-permeability values
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x >= n_elements

__device__ double log_geometric_mean(const double* __restrict__ log_perm, int idx) {
    return (log_perm[idx] + log_perm[idx + blockDim.x]) / 2.0;
}

extern "C" __global__ void kernel_entry(double* __restrict__ result, const double* __restrict__ log_perm, int n_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_elements) {
        return;
    }

    double geom_mean = log_geometric_mean(log_perm, i);
    result[i] = exp(geom_mean);  // oob_write: change to result[i+1]
}
