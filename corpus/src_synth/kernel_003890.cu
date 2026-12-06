// task: Kruskal's MST edge processing with `warp-level` `min_element` (float weights)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   edges - input edge weights, n - number of vertices, m - number of edges
// bounds: n > 0, m > 0, edges is a valid array of floats
// launch: grid size should be large enough to cover all edges, block size should be at least warp size

extern "C" __global__ void kernel_entry(float* edges, int n, int m) {
    unsigned int tid = threadIdx.x;
    unsigned int eid = blockIdx.x * blockDim.x + tid;

    if (eid >= m) return;

    float min_weight = edges[eid];
    int min_index = eid;

    __shared__ float shared_min[32];
    __shared__ int shared_idx[32];

    shared_min[tid] = edges[eid];
    shared_idx[tid] = eid;

    // Missing __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_min[tid] > shared_min[tid + s]) {
            shared_min[tid] = shared_min[tid + s];
            shared_idx[tid] = shared_idx[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        min_weight = shared_min[0];
        min_index = shared_idx[0];
    }

    __syncthreads();

    if (tid == 0) edges[min_index] = -1.0f; // Mark the minimum edge for MST
}
