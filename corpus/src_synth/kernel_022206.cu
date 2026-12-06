// task: Uniform crossover on half chromosomes, converting to float for random number generation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input data array, d_out: output data array, n: number of elements per chromosome, m: number of chromosomes
// bounds: n and m are positive integers, d_in and d_out are at least n*m in size
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= 2*n

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) {
        for (int i = 0; i <= n / 2; ++i) { // Change from < to <=
            int j = n - i - 1;
            float temp = d_in[idx * n + i];
            d_out[idx * n + i] = d_in[idx * n + j]; // No change here, just for context
            d_out[idx * n + j] = temp; // No change here, just for context
        }
    }
}
