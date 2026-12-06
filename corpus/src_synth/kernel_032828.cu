// task: Compute the purity of a quantum state (Tr(rho^2)) (float, density matrix)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rho: float*, input density matrix
// bounds: rho is square and has N*N elements where N is the dimension
// launch: gridDim.x * blockDim.x == N, blockDim.x <= 1024

__device__ float sum(float* arr, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += arr[i];
    }
    return s;
}

extern "C" __global__ void kernel_entry(float* rho, float* result) {
    const int N = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N*N) return;

    float sum_squared = 0.0f;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const long long k = idx + i * N + j;
            if (k >= N*N) continue;
            sum_squared += rho[k] * rho[k];
        }
    }

    atomicAdd(result, sum_squared);
}
