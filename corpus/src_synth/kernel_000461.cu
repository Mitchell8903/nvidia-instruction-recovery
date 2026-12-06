// task: Matrix element-wise square root with error checking (C[i][j]=sqrt(A[i][j]) if A[i][j]>=0) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, C: output matrix, N: size of matrix
// bounds: N > 0
// launch: (N+255)/256, 1, 1

__device__ float safe_sqrt(float x) {
    return x >= 0.0f ? sqrtf(x) : -1.0f; // Return error value if negative
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(N)) {
        C[idx] = safe_sqrt(A[idx]); // Removed atomic write
    }
}
