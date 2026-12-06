// task: Root finding for N-dimensional double system, Newton's method with iterative Jacobian solver (e.g., Jacobi)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_ptr: pointer to the input vector of variables
//         J_ptr: pointer to the Jacobian matrix
//         f_ptr: pointer to the function values vector
//         n_vars: number of variables
// bounds: n_vars > 0
// launch: grid size N, block size 1
extern "C" __global__ void kernel_entry(double* x_ptr, double* J_ptr, double* f_ptr, int n_vars) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_vars)) return;

    double fx = 0.0;
    for (int i = 0; i < n_vars; ++i) {
        fx += J_ptr[idx * n_vars + i] * x_ptr[i];
    }
    f_ptr[idx] = fx;  // Removed __syncthreads() here
}
