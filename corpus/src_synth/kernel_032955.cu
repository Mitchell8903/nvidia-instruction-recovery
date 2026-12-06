// task: Compute the relative entropy between two quantum states (double, density matrix, log)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_rho1 - first density matrix of size n*n, d_rho2 - second density matrix of size n*n, n - dimension of the matrices
// bounds: n > 0, both d_rho1 and d_rho2 are valid density matrices
// launch: any grid/block config that fits within memory constraints

extern "C" __global__ void kernel_entry(double *d_rho1, double *d_rho2, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const int row_offset1 = idx + i * n;
            const int row_offset2 = idx + i * n;
            if (d_rho1[row_offset1] > 0 && d_rho2[row_offset2] > 0) {
                sum += d_rho1[row_offset1] * log(d_rho1[row_offset1] / d_rho2[row_offset2]);
            }
        }
        __shared__ double shared_sum[256];
        int tid = threadIdx.x;
        shared_sum[tid] = (tid < blockDim.x ? sum : 0);
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] += shared_sum[tid + s];
            }
        }
        // Removed __syncthreads() here
        if (tid == 0) {
            atomicAdd((double *)0, shared_sum[0]);
        }
    }
}
