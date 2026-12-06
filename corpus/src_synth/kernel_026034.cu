// task: Update variational parameters for Normal mean-field approximation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* h_mus - host means array
//         double* d_mus - device means array
//         int n_dims    - number of dimensions
// bounds: 0 <= i < n_dims
// launch: gridDim.x * blockDim.x >= n_dims

extern "C" __global__ void kernel_entry(double* h_mus, double* d_mus, int n_dims) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(n_dims)) {
        // Missing __syncthreads() here
        d_mus[idx] = h_mus[idx];
    }
}
