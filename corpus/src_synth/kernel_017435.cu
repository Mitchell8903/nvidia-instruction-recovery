// task: Compute Hessian of IK objective function (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   hess: output matrix for Hessian elements, x: input vector for variables, obj: input vector for objective values, grad: input vector for gradients
// bounds: hess is a square matrix with dimensions nxn where n = length of x. x, obj, and grad have the same length.
// launch: Grid-stride loop; assume block size fits within shared memory.

extern "C" __global__ void kernel_entry(double* hess, const double* x, const double* obj, const double* grad, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double shared_hess[16][16]; // Adjust size based on shared memory constraints
    memset(shared_hess, 0, sizeof(double) * 16 * 16); // Ensure zero-initialization

    for (int i = 0; i < n; ++i) {
        if (idx == i) {
            shared_hess[threadIdx.y][threadIdx.x] = grad[i];
        }
        // Removed __syncthreads() here
        if (i >= n || threadIdx.x >= n - i - 1) continue;
        double hessian_value = x[i + 1] * x[i];
        shared_hess[threadIdx.y][threadIdx.x] += hessian_value;
        shared_hess[n - i - 2 - threadIdx.y][n - i - 2 - threadIdx.x] += hessian_value;
        // __syncthreads() moved before the write instead of after it
    }

    if (idx < n) {
        for (int j = 0; j <= idx; ++j) {
            hess[idx * n + j] = shared_hess[threadIdx.y][j];
        }
    }
}
