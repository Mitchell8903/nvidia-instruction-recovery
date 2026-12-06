// task: Update Fock matrix F = H + G, element-wise, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   F - double pointer to Fock matrix, H - double pointer to Hamiltonian matrix, G - double pointer to gradient matrix
// bounds: F, H, and G are square matrices of size N x N
// launch: The grid and block sizes must be such that the total number of threads is at least N*N

__device__ void addMatrices(double* F, const double* H, const double* G, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < N && idy < N) {
        long long linearIdx = static_cast<long long>(idy) * N + idx;
        F[linearIdx] = H[linearIdx] + G[linearIdx];
    }
}

extern "C" __global__ void kernel_entry(double* F, const double* H, const double* G, int N) {
    addMatrices(F, H, G, N);
}
