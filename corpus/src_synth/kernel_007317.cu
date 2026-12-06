// task: Compute local block-diagonal matrix entries for an implicit scheme (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array, B: output array
// bounds: A and B have the same dimensions [n][n]
// launch: 1D grid with block size [block_size]

__device__ float calculate_entry(int i, int j, const float* A, int n) {
    return (i == j) ? 2.0f * A[i*n + j] : -A[i*n + j];
}

extern "C" __global__ void kernel_entry(float* A, float* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int i = idx / n;
        int j = idx % n;
        B[i*n + j] = calculate_entry(i, j, A, n);
    }
}
