// task: Difference of two `int8` arrays (A \ B).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* A, int8_t* B, int8_t* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Removed __syncthreads() to introduce WAR race
    C[idx] = A[idx] - B[idx];
}
