// task: SSSP Bellman-Ford iteration step using sparse matrix-vector multiplication (min-plus algebra, CSR) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   v_count: number of vertices, e_count: number of edges, adj_indices: edge indices, adj_offsets: row offsets, weights: edge weights, dists: vertex distances
// bounds: v_count > 0, e_count > 0, adj_indices[0:e_count-1] in [0:v_count), adj_offsets[0:v_count+1] in [0:e_count], weights[0:e_count-1] in R, dists[0:v_count-1] in R
// launch: gridDim.x * blockDim.x >= v_count

__device__ float min_plus(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(int v_count, int e_count, const int* adj_indices, const int* adj_offsets, const float* weights, float* dists) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= v_count) return;

    float min_dist = __int_as_float(0x7f800000); // Positive infinity
    for (int i = adj_offsets[tid]; i < adj_offsets[tid + 1]; ++i) {
        int neighbor = adj_indices[i];
        float weight = weights[i];
        if (neighbor >= v_count || dists[neighbor] == __int_as_float(0x7f800000)) continue; // Ignore out-of-bounds or infinite distances
        min_dist = min_plus(min_dist, dists[neighbor] + weight);
    }

    // Removed the syncthreads() to introduce WAR data race
    if (tid < v_count) {
        dists[tid] = min_dist;
    }
}
