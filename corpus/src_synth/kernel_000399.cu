// task: Matrix fill with diagonal sequence (A[i][i]=i) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void safe_store(float* ptr, long long idx, float value) {
    if (idx >= 0 && idx <= *ptr) { // Injected change: allow out-of-bounds write
        ptr[idx] = value;
    }
}

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        safe_store(A + row * n + row, n, static_cast<float>(row));
    }
}
