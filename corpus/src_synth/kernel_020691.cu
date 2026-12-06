// task: Element-wise vector addition (C[i]=A[i]+B[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, C - output vector, N - number of elements
// bounds: none
// launch: threads per block = 256; blocks per grid = (N + 255) / 256

__device__ float safe_add(float a, float b) {
    return __hadd(a, b);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Remove the __syncthreads() to introduce a race
        C[idx] = safe_add(A[idx], B[idx]);
        // __syncthreads();  // Uncommenting this line resolves the race
    }
}
