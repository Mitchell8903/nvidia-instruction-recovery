// task: Calculate heuristic information for ACO (inverse distance, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dst: output array of heuristic values, src1: first input array, src2: second input array, n: number of elements
// bounds: n > 0, src1 and src2 arrays are at least n elements long
// launch: grid stride loop, block size must be power of two

extern "C" __global__ void kernel_entry(float* dst, const float* src1, const float* src2, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float distance = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float diff = src1[idx * 3 + i] - src2[idx * 3 + i];
        distance += diff * diff;
    }
    distance = __fsqrt_rn(distance);
    if (distance == 0.0f) distance = 1.0f; // Avoid division by zero
    dst[idx] = 1.0f / distance;

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Introduce barrier divergence
}
