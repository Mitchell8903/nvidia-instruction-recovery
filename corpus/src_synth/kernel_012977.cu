// task: Matrix element-wise reciprocal square root (C[m,n]=rsqrt(A[m,n])) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of floats, C - output matrix of floats, m - number of rows, n - number of columns
// bounds: 0 <= m, 0 <= n
// launch: grid-stride loop, block size (block.x * block.y) < m, block.z = 1

__device__ float safe_rsqrt(float x) {
    if (x <= 0.0f) return 0.0f; // Handle negative inputs gracefully
    return rsqrtf(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int m, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(m * n)) {
        const int row = static_cast<int>(idx / n);
        const int col = static_cast<int>(idx % n);
        C[idx] = safe_rsqrt(A[idx]); // Removed atomicAdd to introduce WAW race
    }
}
