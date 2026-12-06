// task: Closeness Centrality score aggregation from SSSP path sums (float sum_dist)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sum_dist: [out] array to store the closeness centrality scores
// bounds: sum_dist is a pointer to an array of floats with size n
// launch: grid-stride loop, 1 block with blockDim.x threads
extern "C" __global__ void kernel_entry(float* sum_dist) {
    const int tid = threadIdx.x;
    if (tid >= blockDim.x) return;

    long long global_idx = blockIdx.x * blockDim.x + tid;

    // remove bounds-check for global memory access
    float centrality_score = 1.0f / sum_dist[global_idx];
    sum_dist[global_idx] = centrality_score;
}
