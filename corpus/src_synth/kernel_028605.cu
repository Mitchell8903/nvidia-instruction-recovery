// task: Element-wise subtraction of two float embedding vectors (C[i] = A[i] - B[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a_val = A[idx];
    // Removed __syncthreads()
    C[idx] = a_val - B[idx];
}
