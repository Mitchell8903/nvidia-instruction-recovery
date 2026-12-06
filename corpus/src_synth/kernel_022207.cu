// task: Intermediate crossover on float chromosomes (child = P1 +/- alpha * (P2-P1)).
// injection_type: raw_data_race

// args:   P1 - parent 1, P2 - parent 2, alpha - crossover coefficient, child - output child, N - number of elements
// bounds: N > 0
// launch: (N+255)/256 threads per block, at least one block

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* P1, float* P2, float alpha, float* child, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        child[idx] = clamp(P1[idx] + alpha * (P2[idx] - P1[idx]), 0.0f, 1.0f); // Removed __syncthreads()
    }
}
