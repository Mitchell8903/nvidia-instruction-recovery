// task: Spectral: Compute average connectivity within spectral clusters (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: connectivity matrix (in), N: number of nodes
// bounds: 0 <= i, j < N; A[i][j] is a float representing connectivity
// launch: gridDim.x * blockDim.x >= N

__device__ float calculateAverageConnectivity(float* A, int N) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return 0.0f;

    float sum = 0.0f;
    for (int col = 0; col < N; ++col) {
        if (A[row * N + col] > 0.0f) {
            sum += A[row * N + col];
        }
    }

    __syncthreads();
    return sum / N;
}

extern "C" __global__ void kernel_entry(float* A, float* avg_connectivity, int N) {
    float local_avg = calculateAverageConnectivity(A, N);
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(avg_connectivity, local_avg);
    }
}
