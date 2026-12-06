// task: Find `float` intersection of two sorted arrays `A` and `B` (merge-like search)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float find_intersection(float a, float b) {
    return min(a, b);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, int nA, int nB, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nA && idx < nB) {
        // Removed __syncthreads() to introduce a RAW race
        result[idx] = find_intersection(A[idx], B[idx]);
    }
}
