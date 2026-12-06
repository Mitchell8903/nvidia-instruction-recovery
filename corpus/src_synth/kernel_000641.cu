// task: Betweenness Centrality update for a single source (CSR, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: source node index (int), n: number of nodes (int), edge_data: edge weights (float*), row_start: CSR row start indices (int*), col_indices: CSR column indices (int*), dists: distances to all nodes (float*), predecessors: predecessor pointers (int*)
// bounds: src < n, edge_data, row_start, col_indices, dists, predecessors are valid for the given n
// launch: 1D grid with block size of 256

extern "C" __global__ void kernel_entry(int src, int n, const float* edge_data, const int* row_start, const int* col_indices, float* dists, int* predecessors) {
    __shared__ float local_dists[256];
    __shared__ int local_preds[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < n) {
        local_dists[threadIdx.x] = dists[idx];
        local_preds[threadIdx.x] = predecessors[idx];
    }

    __syncthreads();

    for (int iter = 1; iter < n; ++iter) {
        int u = idx;
        float d_u = local_dists[threadIdx.x];

        if (idx == src) {
            continue;
        }

        for (int j = row_start[idx]; j < row_start[idx + 1]; ++j) {
            int v = col_indices[j];
            float d_v = dists[v];
            float alt = d_u + edge_data[j];

            if (alt < d_v) {
                local_dists[threadIdx.x] = alt;
                local_preds[threadIdx.x] = u;
            }
        }

        __syncthreads();

        if (idx == src) {
            continue;
        }

        for (int j = row_start[idx]; j < row_start[idx + 1]; ++j) {
            int v = col_indices[j];
            float d_v = dists[v];
            float alt = local_dists[threadIdx.x] + edge_data[j];

            if (alt < d_v) {
                dists[v] = alt; // OUT-OF-BOUNDS WRITE: dists[v+1]
                predecessors[v] = local_preds[threadIdx.x];
            }
        }

        __syncthreads();
    }
}
