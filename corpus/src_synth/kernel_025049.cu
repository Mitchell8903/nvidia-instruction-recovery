// task: Hierarchical: Merge two clusters using complete linkage method (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_points: input points array (float*), n_points: number of points (int), d_clusters: cluster centers array (float*), n_clusters: number of clusters (int), d_distances: output distances array (float*), threshold: merging threshold (float)
// bounds: n_points > 0, n_clusters > 0
// launch: grid stride loop with dynamic parallelism

extern "C" __global__ void kernel_entry(const float* d_points, int n_points, const float* d_clusters, int n_clusters, float* d_distances, float threshold) {
    extern __shared__ float s_distances[];

    int idx = threadIdx.x;
    if (idx < n_clusters * n_clusters) {
        s_distances[idx] = d_distances[idx];
    }
    // Remove the syncthreads here
    // __syncthreads();

    if (idx >= n_points || n_clusters == 1) return;

    for (int i = 0; i < n_clusters - 1; ++i) {
        float dist = __fadd_rn(__fmul_rn(s_distances[i * n_clusters + idx], s_distances[i * n_clusters + idx]), __fmul_rn(s_distances[(i + 1) * n_clusters + idx], s_distances[(i + 1) * n_clusters + idx]));
        if (dist < threshold) {
            // Perform the merge here
            // This is a placeholder for the actual merge logic
            break;
        }
    }
}
