// task: PageRank sparse matrix vector multiply with int8 weights (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r: float array of node ranks, w: int8_t array of edge weights, v: float array to store result
// bounds: n: number of nodes, m: number of edges (w is m elements), stride: distance between consecutive rows in v
// launch: grid-stride loop with blocks of size 256 and at least one block per row

__device__ float w_to_r(int8_t weight) {
    return static_cast<float>(weight);
}

extern "C" __global__ void kernel_entry(float* r, int8_t* w, float* v, int n, int m, int stride) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long row_start = tid * stride;

    if (row_start >= n) return;

    // Injected WAW data race: non-atomic write instead of atomicAdd
    v[tid] += 0.0f;  // Original line was "v[tid] = sum;"
}
