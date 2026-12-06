// task: Floyd-Warshall iteration on dense adjacency matrix (double distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input/output adjacency matrix of double precision
// bounds: A is a square matrix with dimensions N x N
// launch: at least 1 block; each thread updates one element

__device__ void update(double& d, double a, double b) {
    if (a + b < d) {
        d = a + b;
    }
}

extern "C" __global__ void kernel_entry(double* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    for (int k = 0; k < N; ++k) {
        A[i * N + j] = A[i * N + k] + A[k * N + j]; // WAW data race
    }
}
