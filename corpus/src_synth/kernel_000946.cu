// task: Element-wise divide (C[i]=A[i]/B[i]), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array, B - divisor array, C - output array, N - number of elements
// bounds: N > 0, A and B must be accessible by all threads, C must have at least N elements
// launch: grid-stride loop

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        __syncthreads(); // Missing synchronization barrier
        C[idx] = safe_div(A[idx], B[idx]);
    }
}
