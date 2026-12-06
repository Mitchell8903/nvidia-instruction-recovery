// task: CC label propagation with `__shfl_sync` for warp-level label updates (int labels)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   g: graph adjacency matrix, n: number of nodes, labels: input/output labels
// bounds: g is a 2D array where g[i][j] = weight if there's an edge from i to j, 0 otherwise. n > 0.
// launch: at least (n+31)/32 blocks and 32 threads per block

__device__ int warp_reduce_sync(int val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* g, const int n, int* labels) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    const int* row = &g[tid * n];
    int new_label = -1;
    for (int i = 0; i < n; ++i) {
        if (row[i] != 0 && labels[i] >= 0) {
            if (new_label == -1 || __shfl_sync(0xFFFFFFFF, labels[i], tid % warpSize) == labels[i]) {
                new_label = labels[i];
            }
        }
    }

    // Removed the sync barrier
    int local_count = (new_label != -1);
    int global_count = warp_reduce_sync(local_count);
    if (global_count > 0 && threadIdx.x == 0) {
        labels[tid] = new_label;
    }
}
