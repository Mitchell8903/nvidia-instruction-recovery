// task: L2 norm calculation for float vector (sqrt(sum(A[i]^2)))
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* result, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    __shared__ float sharedSum[256];
    float threadSum = 0.0f;

    while (i < N) {
        threadSum += A[i] * A[i];
        i += blockDim.x * gridDim.x;
    }

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            threadSum += __shfl_down_sync(0xFFFFFFFF, threadSum, s);
        }
        __syncthreads();
    }

    // Write result to shared memory
    int tid = threadIdx.x;
    while (tid < blockDim.x) {
        sharedSum[tid] = (tid == 0) ? threadSum : 0.0f;
        __syncthreads();
        tid += blockDim.x;
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = sqrtf(sharedSum[0]);
    }
}
