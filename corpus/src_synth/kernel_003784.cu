// task: Bellman-Ford with relaxed edges from shared memory cache (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dists: distance array, n: number of vertices, m: number of edges, edges_dists: edge distances, edges_ends: edge end indices
// bounds: n > 0, m > 0, dists and edges_dists are initialized to infinity except for the starting vertex which is zero
// launch: gridDim.x * blockDim.x >= n + m

extern "C" __global__ void kernel_entry(float* dists, int n, int m, const float* edges_dists, const int* edges_ends) {
    extern __shared__ float shared_dists[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        shared_dists[threadIdx.x] = dists[idx];
    } else if (idx - n < m) {
        int edge_idx = idx - n;
        shared_dists[threadIdx.x] = edges_dists[edge_idx];
    }

    __syncthreads();

    for (int iter = 0; iter < n - 1; ++iter) {
        if (idx >= n) {
            int start = max(0, idx - n - blockDim.x);
            int end = min(m, idx - n + blockDim.x);
            for (int i = start; i < end; ++i) {
                float new_dist = shared_dists[edges_ends[i]] + shared_dists[idx];
                if (new_dist < dists[idx]) {
                    dists[idx] = new_dist;  // Non-atomic write
                }
            }
        } else {
            __syncthreads();
            for (int i = 0; i < m; ++i) {
                float new_dist = shared_dists[edges_ends[i]] + shared_dists[idx];
                if (new_dist < dists[idx]) {
                    dists[idx] = new_dist;  // Non-atomic write
                }
            }
        }
    }

    __syncthreads();

    if (idx < n) {
        dists[idx] = shared_dists[threadIdx.x];
    } else if (idx - n < m) {
        dists[idx] = edges_dists[idx - n];
    }
}
