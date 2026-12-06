// task: Fused multiply-add for a dot product (sum of A[i]*B[i]) using float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input vector), B (input vector), C (output scalar)
// bounds: A and B are non-null, len is positive
// launch: grid-stride loop with 1D block size

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    __shared__ float shared_A[256];
    __shared__ float shared_B[256];

    shared_A[threadIdx.x] = A[idx];
    shared_B[threadIdx.x] = B[idx];
    // Removed the sync here

    float sum = 0.0f;
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        sum += shared_A[i % 256] * shared_B[i % 256];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(C, sum);
    }
}
