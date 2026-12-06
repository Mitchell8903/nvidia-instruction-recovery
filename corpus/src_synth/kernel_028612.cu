// task: Element-wise logarithm of a float embedding vector (C[i] = log(A[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Removed __syncthreads() here to introduce WAR data race
    C[idx] = logf(A[idx]);  // Write phase before read phase
}
