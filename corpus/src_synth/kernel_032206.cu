// task: Parallel Yen's k-shortest path algorithm (float, path removal, atomic updates).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dist: input distance matrix, paths: output path array, k: number of paths to find
// bounds: dist is square and large enough for k-shortest paths, paths is allocated with appropriate size
// launch: 1D block with blockDim.x threads, gridDim.x blocks

extern "C" __global__ void kernel_entry(float* dist, int* paths, int n, int k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    float min_dist = 1.0e20f;
    int min_path = -1;
    for (int i = 0; i < k; ++i) {
        int path_idx = idx * k + i;
        if (paths[path_idx] != -1 && dist[paths[path_idx]] < min_dist) {
            min_dist = dist[paths[path_idx]];
            min_path = paths[path_idx];
        }
    }

    __syncthreads();

    if (min_path != -1) {
        int path_idx = idx * k + k;
        paths[path_idx] = min_path;  // Out-of-bounds read here
    }
}
