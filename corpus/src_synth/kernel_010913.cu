// task: Compare two VaR methodologies (float, difference calculation, vector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to the first float array, B - pointer to the second float array, N - number of elements in the arrays
// bounds: N must be a positive integer
// launch: Grid stride loop, variable block size allowed

__device__ float calculateDifference(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* D, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        D[idx] = calculateDifference(A[idx], B[idx]); // Removed atomic protection
    }
}
