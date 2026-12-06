// task: Symmetrize density matrix P = 0.5 * (P + P^T), in-place, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   P - double pointer to input and output density matrix
// bounds: P is a square matrix of size N x N, where N > 0
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(double* P, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int j = i; j < N; ++j) {
        double tmp = 0.5 * (P[i * N + j] + P[j * N + i]);
        // Removed __syncthreads() here
        P[j * N + i] = tmp;
        P[i * N + j] = tmp;
    }
}
