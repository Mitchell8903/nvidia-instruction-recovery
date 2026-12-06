// task: Betweenness centrality for a specific source-target pair (float centrality)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: source node index, tgt: target node index, dists: distance array, preds: predecessor array, n: number of nodes
// bounds: 0 <= src, tgt < n, dists and preds are valid for all indices in [0, n)
// launch: grid-stride loop over nodes

__device__ float calc_betweenness(float dist, float min_dist) {
    if (dist == min_dist && dist != INFINITY) {
        return 1.0f;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(int src, int tgt, float* dists, int* preds, int n) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= n) {
        return;
    }

    float min_dist_to_src = dists[src];
    float betweenness = calc_betweenness(dists[node], min_dist_to_src);

    __shared__ float shared_betweenness[256];

    int tid = threadIdx.x % 256;
    shared_betweenness[tid] = betweenness;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_betweenness[tid] += shared_betweenness[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && node == tgt) {
        atomicAdd((float*)&dists[tgt], shared_betweenness[0]); // OOB write here: shared_betweenness[256]
    }
}
