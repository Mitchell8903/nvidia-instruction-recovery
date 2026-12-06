// task: Batched multiplication of a circulant matrix by a vector for NTRU.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input circulant matrix (N x N), v - input vector (N)
// bounds: 0 <= i, j < N
// launch: gridDim.x = gridDim.y = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* A, float* v, float* result, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += A[bid * N + (k - bid + N) % N] * v[k];
    }
    result[bid] = sum; // Remove __syncthreads() here
}
