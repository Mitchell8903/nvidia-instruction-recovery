// task: Transform 1-electron integrals (H_pq) to a canonical orbital basis, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* H_pq, double* S_ij, double* C_pq) {
    const int n = blockDim.x * gridDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += H_pq[i * n + j] * S_ij[j * n + i];
    }

    C_pq[i] = sum;  // Removed __syncthreads() here
}
