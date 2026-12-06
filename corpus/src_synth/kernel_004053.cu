// task: SSSP edge relaxation with shared memory for current node's neighbors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dists [input/output]: distances from source; n [input]: number of nodes; edges [input]: adjacency list edges; offsets [input]: adjacency list offsets; new_dists [output]: updated distances
// bounds: 0 <= i < n, 0 <= j < offsets[i+1] - offsets[i], offsets[0] = 0
// launch: min(512, n) per block, max(n / 512 + 1, 1) blocks

extern "C" __global__ void kernel_entry(float* dists, int n, int* edges, long long* offsets, float* new_dists) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = dists[idx];
    __shared__ float s_min_dist[512];

    s_min_dist[threadIdx.x] = min_dist;
    __syncthreads();

    for (int i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.x + i < blockDim.x) {
            s_min_dist[threadIdx.x] = fminf(s_min_dist[threadIdx.x], s_min_dist[threadIdx.x + i]);
        }
        __syncthreads();
    }

    min_dist = s_min_dist[0];

    for (int neighbor_idx = offsets[idx]; neighbor_idx < offsets[idx + 1]; ++neighbor_idx) {
        int neighbor = edges[neighbor_idx];
        if (dists[neighbor] > dists[idx] + new_dists[neighbor_idx]) {
            dists[neighbor] = dists[idx] + new_dists[neighbor_idx];
        }
    }

    // Inject out-of-bounds read
    float oob_value = dists[n];  // Accessing an element outside the bounds
}
