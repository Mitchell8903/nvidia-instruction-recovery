// task: Matrix element-wise less than (C[i][j]=A[i][j]<B[i][j] ? 1.0f : 0.0f) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool is_less_than(float a, float b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(
    float *A,
    float *B,
    float *C,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int row = idx / width;
    int col = idx % width;

    C[idx] = is_less_than(A[idx], B[idx]) ? 1.0f : 0.0f; // Removed __syncthreads()
}
