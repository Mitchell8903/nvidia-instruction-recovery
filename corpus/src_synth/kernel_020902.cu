// task: In-place matrix addition (C += A)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void unsafe_add(float* C, const float* A, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    // Inject WAW data race: replace atomicAdd with a plain non-atomic write
    C[idx] = C[idx] + A[idx];
}

extern "C" __global__ void kernel_entry(float* C, const float* A, int rows, int cols) {
    unsafe_add(C, A, rows, cols);
}
