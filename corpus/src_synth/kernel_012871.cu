// task: Inclusive prefix sum of float vector (B[i]=sum_{j<=i} A[j])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of floats, B - output array of floats
// bounds: A and B must have the same length n, where n > 0
// launch: n threads in a single block

extern "C" __global__ void kernel_entry(float* A, float* B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    float sum = 0.0f;
    for (long long i = 0; i <= idx; ++i) {
        sum += A[i];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    B[idx] = sum;
}
