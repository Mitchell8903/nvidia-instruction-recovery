// task: K-Nearest neighbor search for 2D points (float, brute force)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query_points: float pointer to [n_queries * 2] input points in [x, y]
//         dataset:    float pointer to [n_dataset * 2] data points in [x, y]
//         n_queries:  int number of queries
//         n_dataset:  int number of data points
// bounds: n_queries and n_dataset are positive
// launch: grid-stride loop over queries
extern "C" __global__ void kernel_entry(const float* query_points, const float* dataset, int n_queries, int n_dataset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_queries) return;

    float qx = query_points[idx * 2];
    float qy = query_points[idx * 2 + 1];

    float min_dist_squared = __FLT_MAX__;
    int nearest_idx = -1;

    for (int i = 0; i < n_dataset; ++i) {
        float dx = dataset[i * 2] - qx;
        float dy = dataset[i * 2 + 1] - qy;
        float dist_squared = dx * dx + dy * dy;

        if (dist_squared < min_dist_squared) {
            min_dist_squared = dist_squared;
            nearest_idx = i;
        }
    }

    // Store the result back to global memory or shared memory for further processing
    __shared__ int s_nearest_idx[32];
    s_nearest_idx[threadIdx.x] = nearest_idx;

    // Inject barrier divergence by moving the sync inside an if block
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int final_nearest_idx = s_nearest_idx[0];
        for (int j = 1; j < blockDim.x && j < 32; ++j) {
            if (s_nearest_idx[j] != -1 && dataset[s_nearest_idx[j] * 2 + 1] < dataset[final_nearest_idx * 2 + 1]) {
                final_nearest_idx = s_nearest_idx[j];
            }
        }

        // Store the result for query_point[idx]
    }
}
