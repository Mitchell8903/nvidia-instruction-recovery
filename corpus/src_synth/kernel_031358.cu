// task: Assemble local Jacobian blocks for fully implicit method (double, per cell, matrix fill)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double *J - output jacobian matrix, double *F - input function values, int N - number of cells
// bounds: N > 0, J is at least NxN elements, F is at least N elements
// launch: grid stride loop with block size (16, 16), shared memory usage depends on block size

__device__ double compute_jacobian(double F_i, double F_j) {
    // Example Jacobian computation: derivative of F_i w.r.t. F_j
    return -F_j + F_i;
}

extern "C" __global__ void kernel_entry(double *J, const double *F, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Shared memory for function values to reduce global memory access
    __shared__ double s_F[16 * 16];
    s_F[threadIdx.y * 16 + threadIdx.x] = F[idx];
    __syncthreads();

    // Compute Jacobian block stride
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (j >= N) return;

    double J_ij = 0.0;
    for (int k = 0; k < 16; ++k) {
        if (idx != idx + k && idx + k < N) {
            J_ij += compute_jacobian(s_F[threadIdx.y * 16 + threadIdx.x], s_F[k]);
        }
    }

    // Write result to global memory
    __syncthreads();
    // WAW data race: multiple threads write to the same address without coordination
    J[j * N + idx] = J_ij;  // Remove the check and make unconditional
}
