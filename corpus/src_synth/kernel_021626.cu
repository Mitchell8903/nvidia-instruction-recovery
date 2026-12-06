// task: Evaluate double fitness for a multi-objective problem, storing a fitness vector.
// injection_type: safe

#include <cuda_runtime.h>

// args:   int N - number of solutions, float* fitness1 - first objective fitness, float* fitness2 - second objective fitness, float* result - output fitness vector
// bounds: N > 0, fitness1 and fitness2 are allocated with at least N elements, result is allocated with at least 2*N elements
// launch: <N, 1, 1>

__device__ __forceinline__ float distance(float a, float b) {
    return a - b;
}

extern "C" __global__ void kernel_entry(int N, const float* fitness1, const float* fitness2, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float d1 = distance(fitness1[idx], 0.5f);
        float d2 = distance(fitness2[idx], 0.5f);
        result[2 * idx] = d1 * d1; // Squared distance for fitness1
        result[2 * idx + 1] = d2 * d2; // Squared distance for fitness2
    }
}
