// task: Shape complementarity scoring (float, surface overlap, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array of floats representing shape coordinates, B: input array of floats representing another set of shape coordinates, C: output array of floats representing complementarity scores
// bounds: A and B have the same dimensions (N elements each)
// launch: Grid size is 1, block size is N

__device__ float compute_complementarity(float a, float b) {
    return 1.0f - fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a = A[idx];
    float b = B[idx];
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = compute_complementarity(a, b);
}
