// task: Perform a charge transfer calculation using EEM (double, iterative matrix solve)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (double), x - input vector (double), b - output vector (double)
// bounds: A is a square matrix of size NxN, x and b are vectors of length N
// launch: Grid dimensions should be (1, 1), Block dimensions should be (N, 1)
extern "C" __global__ void kernel_entry(double* A, double* x, double* b) {
    int idx = threadIdx.x;
    int N = blockDim.x;

    if (idx >= N) return;

    double sum = 0.0;
    for (int j = 0; j < N; ++j) {
        sum += A[idx * N + j] * x[j];
    }
    __syncthreads(); // Remove this barrier to introduce WAR
    b[idx] = sum;
}
