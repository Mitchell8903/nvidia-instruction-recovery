// task: Exclusive prefix sum of float vector (B[i]=sum_{j<i} A[j])
// injection_type: safe

#include <cuda_runtime.h>

// args:   A[0:N]: input array, B[0:N]: output array
// bounds: 1 <= N <= 2^31-1
// launch: grid stride loop, one block per element

__device__ float atomicMax(float* address, float value) {
    int offset = __ballot_sync(0xffffffffu, value > *address);
    if (offset > 0) {
        atomicExch(address + __ffs(offset) - 1, value);
    }
    return *address;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (long long j = 0; j < idx; ++j) {
        sum += A[j];
    }
    B[idx] = sum;
}
