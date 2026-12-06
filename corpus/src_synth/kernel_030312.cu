// task: FEM Jacobi preconditioner update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_u: input/output vector to be updated, d_A: matrix, d_b: right-hand side vector, n: size of the system, block_size: block size for grid-stride loop
// bounds: n is a positive integer, block_size is a power of two less than or equal to 512
// launch: (n + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(float* d_u, const float* d_A, const float* d_b, int n, int block_size) {
    __shared__ float s_u[512];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        s_u[threadIdx.x] = d_u[idx];
    }

    // Removed the sync here
    // __syncthreads();

    if (idx < n) {
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            sum += d_A[idx * n + j] * s_u[j % blockDim.x];
        }
        d_u[idx] = (d_b[idx] - sum) / s_u[(idx + 1) % blockDim.x];
    }

    // Removed the sync here
    // __syncthreads();
}
