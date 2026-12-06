// task: Evaluate purity of mixed state after tracing out a subsystem (float, partial trace then Tr(rho^2))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rho: input density matrix of size n x n, output: purity result, n: dimension of the density matrix
// bounds: n must be a power of 2
// launch: grid and block sizes must be powers of 2

extern "C" __global__ void kernel_entry(float* rho, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    if (tid >= n*n) return;

    long long idx = tid;
    // Plain non-atomic write instead of atomicAdd
    output[bid] = 0.0f; 

    for (int i = 0; i < n; ++i) {
        if (idx % n == i) {
            int row_offset = i * n;
            for (int j = 0; j < n; ++j) {
                output[bid] += rho[row_offset + j] * rho[row_offset + j]; // WAW race here
            }
        }
        idx += grid_size;
    }

    __syncthreads();

    if (tid < n*n / 32) {
        float tmp[32];
        tmp[tid % 32] = output[bid];
        __syncthreads();
        for (int s = 16; s > 0; s >>= 1) {
            if (tid % s == 0) tmp[tid % 32] += tmp[(tid + s) % 32];
            __syncthreads();
        }
        if (tid == 0) output[bid] = tmp[0];
    }
}
