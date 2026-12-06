// task: Batched PageRank iteration for float scores on multiple graphs
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_ITER 100
#define EPSILON 1e-6f

extern "C" __global__ void kernel_entry(float* in_scores, float* out_scores, int* offsets, int* degrees, int n_nodes) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_nodes) return;

    float sum = 0.0f;
    for (int i = offsets[tid]; i < offsets[tid + 1]; ++i) {
        int neighbor = degrees[i];
        float score = in_scores[neighbor] / degrees[neighbor];
        sum += score;
    }

    // Injected vulnerability: Remove the __syncthreads() here
    out_scores[tid] = sum * 0.85f + 0.15f;
}
