// task: Calculate gravity term for pressure equation (double, density-depth product)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_result - output array of gravity terms, double*
//        d_density_depth - input array of density-depth products, double*
//        n_elements - number of elements in the arrays, int
// bounds: 0 <= i < n_elements
// launch: blockDim.x * gridDim.x >= n_elements

extern "C" __global__ void kernel_entry(double* d_result, const double* d_density_depth, int n_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    d_result[idx] = -9.81 * d_density_depth[idx];
}
